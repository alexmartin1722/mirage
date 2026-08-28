import os
import json
import argparse
import logging

import datasets
import evaluate

from mirage.metrics.citef1 import f1_score
from mirage.dedup import create_text_scorer
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_claim_occurrences,
    resolve_claim_context_modes, claim_context_output_flags,
    verdict_output_flags, resolve_video_verification_policy,
    video_policy_output_flags,
    prepare_prediction_claim_views, decontextualize_claim_mapping_with_lineage,
    build_task_source_resolver, prepare_reference_source_mappings,
    new_decomposition_report, add_decomposition_report_entry,
    add_reference_decontextualization_report,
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
        citation_evidence_mode: str = "independent",
        precision_claim_context: str = "none",
        recall_claim_context: str = "none",
        collection_source_paths=None,
        video_verification_policy: str = "default",
    ):

        score = f1_score(
            predicted_contexts=predictions,
            predicted_claims=pred_claims_to_videos,
            predicted_videos_to_sentences=pred_videos_to_sentences,
            reference_contexts=references,
            reference_claims=ref_claims_to_videos,
            reference_videos_to_claims=ref_videos_to_claims,
            collection_source_paths=collection_source_paths,
            eval_type=eval_type,
            text_scorer=text_scorer,
            video_scorer=video_scorer,
            api_config=api_config,
            unli_config=unli_config,
            return_all_judgments=return_all_judgments,
            citation_evidence_mode=citation_evidence_mode,
            precision_claim_context=precision_claim_context,
            recall_claim_context=recall_claim_context,
            video_verification_policy=video_verification_policy,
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
    if args.eval_type == "collection" and args.citation_evidence_mode == "joint":
        parser.error("--citation_evidence_mode joint is not supported for collection evaluation")
    os.makedirs(args.output_dir, exist_ok=True)
    return args

def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.prediction) as f:
        prediction_data = json.load(f)
    with open(args.reference) as f:
        reference_data = json.load(f)

    precision_mode, recall_mode = resolve_claim_context_modes(args)

    if args.video_dir is None and args.eval_type == 'collection':
        raise ValueError("--video_dir is required for collection evaluation")

    missing_topics = [topic for topic in prediction_data if topic not in reference_data]
    if missing_topics:
        examples = ", ".join(repr(topic) for topic in missing_topics[:10])
        raise ValueError(
            f"{len(missing_topics)} prediction topic(s) do not exactly match the "
            f"WikiVideo reference keys: {examples}. Topic IDs are not rewritten."
        )

    source_resolver = build_task_source_resolver(
        reference_data,
        video_dir=args.video_dir if args.eval_type == "collection" else None,
        aliases=args.source_id_aliases,
    )
    collection_media_paths = (
        source_resolver.media_paths() if args.eval_type == "collection" else None
    )
    decomp_report = (
        new_decomposition_report()
        if getattr(args, "dump_decompositions", False) else None
    )

    # mapping 1: reference claims to supporting videos
    ref_claims_to_videos = {}
    ref_videos_to_claims = {}
    for topic in prediction_data:
        claim_to_sources, source_to_claims, collection_ids = (
            prepare_reference_source_mappings(
                reference_data[topic], source_resolver, instance_id=topic,
            )
        )
        if collection_media_paths is not None:
            for source in collection_ids:
                source_resolver.media_path(source)

        if args.max_claims is not None:
            retained_claims = list(claim_to_sources)[:args.max_claims]
            claim_to_sources = {
                claim: claim_to_sources[claim] for claim in retained_claims
            }
            source_to_claims = {}
            for claim, sources in claim_to_sources.items():
                for source in sources:
                    source_to_claims.setdefault(source, []).append(claim)

        ref_claims_to_videos[topic] = claim_to_sources
        ref_videos_to_claims[topic] = source_to_claims

        if recall_mode == "decontextualize":
            transformed_reference = decontextualize_claim_mapping_with_lineage(
                args,
                ref_claims_to_videos[topic],
                reference_data[topic]['article'],
                return_audit=decomp_report is not None,
                instance_id=topic,
            )
            if decomp_report is not None:
                transformed_mapping, _, reference_audit = transformed_reference
                add_reference_decontextualization_report(
                    decomp_report, topic, reference_audit,
                )
            else:
                transformed_mapping, _ = transformed_reference
            ref_claims_to_videos[topic] = transformed_mapping

    text_verifier, video_verifier, api_config, unli_config = resolve_model_config(args)
    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(
            text_verifier, api_config=api_config, unli_config=unli_config,
        )

    # mapping 2: videos cited in the prediction and the sentences that cite them
    # mapping 3: predicted claims and the videos that support them
    pred_videos_to_sentences = {}
    pred_claims_to_videos = {}
    dedup_report = {}
    for topic in prediction_data:
        if not topic in pred_videos_to_sentences:
            pred_videos_to_sentences[topic] = {}
        if not topic in pred_claims_to_videos:
            pred_claims_to_videos[topic] = []

        citations = prediction_data[topic]['citations']
        sentences = prediction_data[topic]['sentences']
        prepared_claims = prepare_prediction_claim_views(
            args,
            sentences,
            prediction_data[topic]['claims'],
            prediction_data[topic]['prediction'],
            precision_mode,
            return_audit=decomp_report is not None,
            instance_id=topic,
        )
        if decomp_report is not None:
            claims, _, decomp_entry = prepared_claims
            add_decomposition_report_entry(decomp_report, decomp_entry)
        else:
            claims, _ = prepared_claims

        normalized_citations = []
        for i, sentence in enumerate(sentences):
            sentence_citations = source_resolver.normalize_citations(citations[i])
            normalized_citations.append(sentence_citations)
            for citation in sentence_citations:
                if citation not in pred_videos_to_sentences[topic]:
                    pred_videos_to_sentences[topic][citation] = []
                pred_videos_to_sentences[topic][citation].append({
                    "occurrence_id": f"{topic}:s{i}",
                    "sentence_index": i,
                    "sentence": sentence,
                })

        occurrences, report = build_claim_occurrences(
            topic,
            claims,
            normalized_citations,
            deduplicate_claims=args.deduplicate_claims,
            dedup_scorer=dedup_scorer,
            sentences=sentences,
        )
        if args.max_claims is not None:
            occurrences = occurrences[:args.max_claims]
        pred_claims_to_videos[topic] = occurrences
        if report is not None:
            dedup_report[topic] = report

    # load the metric
    predictions_inputs = {
        "predictions": [],
        "references": [],
        "pred_claims_to_videos": [],
        "pred_videos_to_sentences": [],
        "ref_claims_to_videos": [],
        "ref_videos_to_claims": [],
        "collection_source_paths": [],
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
        if collection_media_paths is not None:
            predictions_inputs['collection_source_paths'].append(collection_media_paths)
        predictions_inputs['topics'].append(topic)

    citef1 = CiteF1()
    scores = citef1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        pred_claims_to_videos=predictions_inputs['pred_claims_to_videos'],
        pred_videos_to_sentences=predictions_inputs['pred_videos_to_sentences'],
        ref_claims_to_videos=predictions_inputs['ref_claims_to_videos'],
        ref_videos_to_claims=predictions_inputs['ref_videos_to_claims'],
        collection_source_paths=(
            predictions_inputs['collection_source_paths']
            if collection_media_paths is not None else None
        ),
        eval_type=args.eval_type,
        text_scorer=text_verifier,
        video_scorer=video_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
        citation_evidence_mode=args.citation_evidence_mode,
        precision_claim_context=precision_mode,
        recall_claim_context=recall_mode,
        video_verification_policy=resolve_video_verification_policy(args),
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    write_outputs(
        args.output_dir, args.prediction, args.eval_type, args.model_name,
        "cite_f1_scores", output_scores, claim_verdicts, dedup_report,
        extra_flags={
            "deduplicate_claims": args.deduplicate_claims,
            "citation_evidence_mode": args.citation_evidence_mode,
            "max_claims": args.max_claims,
            **claim_context_output_flags(args),
            **verdict_output_flags(args),
            **video_policy_output_flags(args),
        },
        decomp_report=decomp_report,
    )


if __name__ == "__main__":
    main()
