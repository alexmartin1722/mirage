import os
import json
import argparse
import logging

from mirage.metrics.infof1 import f1_score
from mirage.prompts import CLAIM_VERIFICATION_TEXT_USER_PROMPT
from mirage.dedup import deduplicate_claims_exact, deduplicate_claims_semantic, create_text_scorer
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
)

from typing import List, Dict, Any, Tuple

import datasets
import evaluate

logger = logging.getLogger(__name__)

_DESCRIPTION = """\
Info F1 Metric - MAGMaR Evaluation
"""

_KWARGS_DESCRIPTION = """
Info F1 Metrics for MAGMaR
"""

_CITATION = """\

"""

class InfoF1(evaluate.Metric):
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
            reference_urls=["", ""],
        )

    def _compute(
        self,
        predictions,
        references,
        predicted_claims=None,
        reference_claims=None,
        relevant_videos: List[str] = None,
        eval_type: str = "reference",
        text_scorer: str = "Qwen/Qwen2.5-7B-Instruct",
        video_scorer: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        prompt: str = CLAIM_VERIFICATION_TEXT_USER_PROMPT,
        api_config: dict = None,
        unli_config: dict = None,
        return_all_judgments: bool = False,
    ):
        scores = f1_score(
            predicted_claims=predicted_claims,
            predicted_contexts=predictions,
            reference_claims=reference_claims,
            reference_contexts=references,
            relevant_videos=relevant_videos,
            eval_type=eval_type,
            text_scorer=text_scorer,
            video_scorer=video_scorer,
            user_prompt=prompt,
            api_config=api_config,
            unli_config=unli_config,
            return_all_judgments=return_all_judgments,
        )
        return scores


def parse_args():
    parser = argparse.ArgumentParser(description="InfoF1 Metric - MAGMaR Evaluation")
    add_common_args(parser, model_name_default="qwen_7b")
    parser.add_argument(
        '--prediction',
        type=str,
        required=True,
        help='Path to the prediction file (keyed by query_id)'
    )
    parser.add_argument(
        '--reference',
        type=str,
        required=True,
        help='Path to the MAGMaR reference file (built by build_magmar_reference.py)'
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
    return parse_args_with_config(parser)

def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.prediction) as f:
        prediction_json = json.load(f)
    with open(args.reference) as f:
        reference_json = json.load(f)

    relevant_videos = {}
    for qid in reference_json:
        relevant_videos[qid] = reference_json[qid]['videos']

    text_verifier, video_verifier, api_config, unli_config = resolve_model_config(args)

    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    infof1 = InfoF1()

    predictions_inputs = {
        "predictions": [],
        "references": [],
        "predicted_claims": [],
        "reference_claims": [],
        "relevant_videos": [],
        "topics": [],
    }
    dedup_report = {}

    for qid in prediction_json:
        if qid not in reference_json:
            logger.warning("Query ID '%s' not found in reference, skipping", qid)
            continue

        predictions_inputs['topics'].append(qid)
        reference_instance = reference_json[qid]

        if args.eval_type == 'collection':
            if args.video_dir is None:
                raise ValueError("--video_dir is required for collection evaluation")
            relevant_video_paths = []
            for video_id in relevant_videos[qid]:
                video_path = os.path.join(args.video_dir, f"{video_id}.mp4")
                if os.path.exists(video_path):
                    relevant_video_paths.append(video_path)
                else:
                    logger.warning("Video %s does not exist.", video_path)

        prediction = prediction_json[qid]['prediction']
        predicted_claims = []
        for sent_claims in prediction_json[qid]['claims']:
            for claim in sent_claims:
                if isinstance(claim, dict):
                    claim = claim.get('claim', '')
                predicted_claims.append(claim)
        original_claims = list(predicted_claims)

        if args.deduplicate_claims == 'exact':
            predicted_claims = deduplicate_claims_exact(predicted_claims)
        elif args.deduplicate_claims == 'semantic':
            if dedup_scorer is None:
                logger.warning("Semantic dedup requested for query '%s' but dedup_scorer is None, skipping", qid)
            else:
                predicted_claims = deduplicate_claims_semantic(predicted_claims, dedup_scorer)

        if args.deduplicate_claims != 'none':
            dedup_report[qid] = build_dedup_report_entry(
                args.deduplicate_claims, original_claims, predicted_claims,
            )

        reference = reference_instance['article']
        reference_claims = []
        claim_support = reference_instance['claims_to_supporting_videos']
        for claim in claim_support:
            if len(claim_support[claim]['supporting_videos']) > 0:
                reference_claims.append(claim)

        predictions_inputs['predictions'].append(prediction)
        predictions_inputs['references'].append(reference)
        predictions_inputs['predicted_claims'].append(predicted_claims)
        predictions_inputs['reference_claims'].append(reference_claims)
        if args.eval_type == 'collection':
            predictions_inputs['relevant_videos'].append(relevant_video_paths)

    scores = infof1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        predicted_claims=predictions_inputs['predicted_claims'],
        reference_claims=predictions_inputs['reference_claims'],
        relevant_videos=predictions_inputs.get('relevant_videos', None),
        text_scorer=text_verifier,
        video_scorer=video_verifier,
        eval_type=args.eval_type,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    write_outputs(
        args.output_dir, args.prediction, args.eval_type, args.model_name,
        "info_f1_scores", output_scores, claim_verdicts, dedup_report,
        extra_flags={"deduplicate_claims": args.deduplicate_claims},
    )


if __name__ == "__main__":
    main()
