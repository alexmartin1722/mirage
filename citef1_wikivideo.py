import os
import json
import argparse
import logging

import datasets
import evaluate

from mirage.metrics.citef1 import f1_score
from mirage.dedup import (
    deduplicate_claims_exact, deduplicate_claims_semantic,
    deduplicate_claim_dict_exact, deduplicate_claim_dict_semantic,
    create_text_scorer,
)
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
)

os.environ["DECORD_EOF_RETRY_MAX"] = "20480"

logger = logging.getLogger(__name__)

_DESCRIPTION = """\
Cite F1 Metric
"""

_KWARGS_DESCRIPTION = """
Cite F1 Metrics
"""

_CITATION = """\

"""

class CiteF1(evaluate.Metric):
    def _info(self):
        return evaluate.MetricInfo(
            description=_DESCRIPTION,
            citation=_CITATION,
            inputs_description=_KWARGS_DESCRIPTION,
            features=[
                datasets.Features(
                    {
                        "predictions": datasets.Value("string", id="sequence"),
                        "references": datasets.Value("string", id="sequence"),
                    }
                )
            ],
            codebase_urls=[""],
            reference_urls=[
                "",
                "",
            ],
        )

    def _compute(
        self,
        predictions,
        references,
        pred_claims_to_videos,
        pred_videos_to_sentences,
        ref_claims_to_videos,
        ref_videos_to_claims,
        eval_type: str = 'reference',
        text_scorer: str = "Qwen/Qwen2.5-7B-Instruct",
        video_scorer: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        api_config: dict = None,
        unli_config: dict = None,
        return_all_judgments: bool = False,
    ):

        score = f1_score(
            predicted_contexts=predictions,
            predicted_claims=pred_claims_to_videos,
            predicted_videos_to_sentences=pred_videos_to_sentences,
            reference_contexts=references,
            reference_claims=ref_claims_to_videos,
            reference_videos_to_claims=ref_videos_to_claims,
            eval_type=eval_type,
            text_scorer=text_scorer,
            video_scorer=video_scorer,
            api_config=api_config,
            unli_config=unli_config,
            return_all_judgments=return_all_judgments,
        )

        return score


def parse_args():
    parser = argparse.ArgumentParser(description="CiteF1 Metric - WikiVideo-specific Evaluation")
    add_common_args(parser, model_name_default="qwen_7b")
    parser.add_argument(
        '--prediction',
        type=str,
        required=True,
        help='Path to the prediction file'
    )
    parser.add_argument(
        '--reference',
        type=str,
        required=True,
        help='Path to the reference file'
    )
    parser.add_argument(
        '--video_dir',
        type=str,
        default=None,
        help='Path to the video directory (required for collection eval)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs',
    )
    parser.add_argument(
        '--cache_dir',
        type=str,
        default=None,
    )
    args = parse_args_with_config(parser)
    os.makedirs(args.output_dir, exist_ok=True)
    return args

def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.prediction) as f:
        prediction_data = json.load(f)
    with open(args.reference) as f:
        reference_data = json.load(f)

    text_verifier, video_verifier, api_config, unli_config = resolve_model_config(args)

    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    if args.video_dir is None and args.eval_type == 'collection':
        raise ValueError("--video_dir is required for collection evaluation")

    # mapping 1: reference claims to supporting videos
    ref_claims_to_videos = {}
    ref_videos_to_claims = {}
    for topic in reference_data:
        if not topic in ref_claims_to_videos:
            ref_claims_to_videos[topic] = {}
        if not topic in ref_videos_to_claims:
            ref_videos_to_claims[topic] = {}
        claim_to_supporting_videos = reference_data[topic]['claims_to_supporting_videos']

        for claim in claim_to_supporting_videos:
            supporting_videos = claim_to_supporting_videos[claim]['supporting_videos']
            if len(supporting_videos) > 0:
                path_to_videos = [os.path.join(args.video_dir or '', vid +'.mp4') for vid in supporting_videos]
                ref_claims_to_videos[topic][claim] = path_to_videos

                for vid in supporting_videos:
                    video_name = os.path.join(args.video_dir or '', vid +'.mp4')
                    if video_name not in ref_videos_to_claims[topic]:
                        ref_videos_to_claims[topic][video_name] = []
                    if claim not in ref_videos_to_claims[topic][video_name]:
                        ref_videos_to_claims[topic][video_name].append(claim)

    # mapping 2: videos cited in the prediction and the sentences that cite them
    # mapping 3: predicted claims and the videos that support them
    pred_videos_to_sentences = {}
    pred_claims_to_videos = {}
    dedup_report = {}
    for topic in prediction_data:
        if not topic in pred_videos_to_sentences:
            pred_videos_to_sentences[topic] = {}
        if not topic in pred_claims_to_videos:
            pred_claims_to_videos[topic] = {}

        claims = prediction_data[topic]['claims']
        citations = prediction_data[topic]['citations']
        sentences = prediction_data[topic]['sentences']

        all_claim_instances = []
        for i, sentence in enumerate(sentences):
            sentence_claims = claims[i]
            sentence_citations = citations[i]
            for citation in sentence_citations:
                if citation not in pred_videos_to_sentences[topic]:
                    pred_videos_to_sentences[topic][citation] = []
                pred_videos_to_sentences[topic][citation].append(sentence)
            for claim in sentence_claims:
                if isinstance(claim, dict):
                    claim = claim.get('claim', '')
                all_claim_instances.append(claim)
                if args.deduplicate_claims != 'none' and claim in pred_claims_to_videos[topic]:
                    continue
                if claim not in pred_claims_to_videos[topic]:
                    pred_claims_to_videos[topic][claim] = []
                for citation in sentence_citations:
                    if citation not in pred_claims_to_videos[topic][claim]:
                        pred_claims_to_videos[topic][claim].append(citation)

        before_semantic_keys = list(pred_claims_to_videos[topic].keys())
        if args.deduplicate_claims == 'semantic':
            if dedup_scorer is None:
                logger.warning(f"Semantic dedup requested for topic '{topic}' but dedup_scorer is None, skipping")
            else:
                pred_claims_to_videos[topic] = deduplicate_claim_dict_semantic(
                    pred_claims_to_videos[topic], dedup_scorer
                )

        if args.deduplicate_claims != 'none':
            dedup_report[topic] = build_dedup_report_entry(
                args.deduplicate_claims, all_claim_instances,
                pred_claims_to_videos[topic], before_semantic_keys,
            )

    # load the metric
    predictions_inputs = {
        "predictions": [],
        "references": [],
        "pred_claims_to_videos": [],
        "pred_videos_to_sentences": [],
        "ref_claims_to_videos": [],
        "ref_videos_to_claims": [],
        "topics": [],
    }
    for topic in prediction_data:
        instance_pred_videos_to_sentences = pred_videos_to_sentences[topic]
        instance_pred_claims_to_videos = pred_claims_to_videos[topic]
        instance_ref_claims_to_videos = ref_claims_to_videos[topic]
        instance_ref_videos_to_claims = ref_videos_to_claims[topic]
        prediction = prediction_data[topic]['prediction']
        reference = reference_data[topic]['article']
        predictions_inputs['predictions'].append(prediction)
        predictions_inputs['references'].append(reference)
        predictions_inputs['pred_claims_to_videos'].append(instance_pred_claims_to_videos)
        predictions_inputs['pred_videos_to_sentences'].append(instance_pred_videos_to_sentences)
        predictions_inputs['ref_claims_to_videos'].append(instance_ref_claims_to_videos)
        predictions_inputs['ref_videos_to_claims'].append(instance_ref_videos_to_claims)
        predictions_inputs['topics'].append(topic)

    citef1 = CiteF1()
    scores = citef1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        pred_claims_to_videos=predictions_inputs['pred_claims_to_videos'],
        pred_videos_to_sentences=predictions_inputs['pred_videos_to_sentences'],
        ref_claims_to_videos=predictions_inputs['ref_claims_to_videos'],
        ref_videos_to_claims=predictions_inputs['ref_videos_to_claims'],
        eval_type=args.eval_type,
        text_scorer=text_verifier,
        video_scorer=video_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    write_outputs(
        args.output_dir, args.prediction, args.eval_type, args.model_name,
        "cite_f1_scores", output_scores, claim_verdicts, dedup_report,
        extra_flags={"deduplicate_claims": args.deduplicate_claims},
    )


if __name__ == "__main__":
    main()
