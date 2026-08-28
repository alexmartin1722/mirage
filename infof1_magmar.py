import os
import json
import argparse
import logging

from mirage.metrics.infof1 import f1_score
from mirage.prompts import CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
from mirage.dedup import deduplicate_claims_exact, deduplicate_claims_semantic, create_text_scorer
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
    resolve_claim_context_modes, resolve_verification_strategies,
    claim_context_output_flags, verification_strategy_output_flags,
    verdict_output_flags, resolve_video_verification_policy,
    video_policy_output_flags,
    claim_verification_prompts, build_claim_contexts,
    flatten_claims_with_sentences, align_claim_sentences,
    transform_claims_per_sentence, prepare_prediction_claim_views,
    build_task_source_resolver, prepare_reference_source_mappings,
)

from typing import List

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
        prompt: str = CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
        api_config: dict = None,
        unli_config: dict = None,
        return_all_judgments: bool = False,
        predicted_claim_contexts=None,
        reference_claim_contexts=None,
        precision_system_prompt=None,
        precision_user_prompt=None,
        recall_system_prompt=None,
        recall_user_prompt=None,
        precision_video_system_prompt=None,
        precision_video_user_prompt=None,
        precision_verification_strategy="full_text",
        recall_verification_strategy="full_text",
        window_size=100,
        predicted_sentences=None,
        reference_sentences=None,
        precision_evidence_claims=None,
        precision_evidence_sentences=None,
        recall_evidence_claims=None,
        recall_evidence_sentences=None,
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
            predicted_claim_contexts=predicted_claim_contexts,
            reference_claim_contexts=reference_claim_contexts,
            precision_system_prompt=precision_system_prompt,
            precision_user_prompt=precision_user_prompt,
            recall_system_prompt=recall_system_prompt,
            recall_user_prompt=recall_user_prompt,
            precision_video_system_prompt=precision_video_system_prompt,
            precision_video_user_prompt=precision_video_user_prompt,
            precision_verification_strategy=precision_verification_strategy,
            recall_verification_strategy=recall_verification_strategy,
            window_size=window_size,
            predicted_sentences=predicted_sentences,
            reference_sentences=reference_sentences,
            precision_evidence_claims=precision_evidence_claims,
            precision_evidence_sentences=precision_evidence_sentences,
            recall_evidence_claims=recall_evidence_claims,
            recall_evidence_sentences=recall_evidence_sentences,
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

    if args.video_dir is None and args.eval_type == "collection":
        raise ValueError("--video_dir is required for collection evaluation")

    missing_qids = [qid for qid in prediction_json if qid not in reference_json]
    if missing_qids:
        examples = ", ".join(repr(qid) for qid in missing_qids[:10])
        raise ValueError(
            f"{len(missing_qids)} prediction query ID(s) do not exactly match "
            f"the MAGMaR reference keys: {examples}. Query IDs are not rewritten."
        )

    source_resolver = build_task_source_resolver(
        reference_json,
        video_dir=args.video_dir if args.eval_type == "collection" else None,
        aliases=args.source_id_aliases,
    )
    relevant_videos = {}
    supported_reference_claims = {}
    for qid in prediction_json:
        claim_to_sources, _, collection_ids = prepare_reference_source_mappings(
            reference_json[qid], source_resolver, instance_id=qid,
        )
        supported_reference_claims[qid] = list(claim_to_sources)
        relevant_videos[qid] = collection_ids

    text_verifier, video_verifier, api_config, unli_config = resolve_model_config(args)
    precision_mode, recall_mode = resolve_claim_context_modes(args)
    precision_strategy, recall_strategy = resolve_verification_strategies(args)
    precision_text_system, precision_text_user, precision_video_system, precision_video_user = (
        claim_verification_prompts(
            precision_mode,
            resolve_video_verification_policy(args),
        )
    )
    recall_text_system, recall_text_user, _, _ = claim_verification_prompts(recall_mode)

    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    infof1 = InfoF1()

    predictions_inputs = {
        "predictions": [],
        "references": [],
        "predicted_claims": [],
        "reference_claims": [],
        "predicted_claim_contexts": [],
        "reference_claim_contexts": [],
        "predicted_sentences": [],
        "reference_sentences": [],
        "precision_evidence_claims": [],
        "precision_evidence_sentences": [],
        "recall_evidence_claims": [],
        "recall_evidence_sentences": [],
        "relevant_videos": [],
        "topics": [],
    }
    dedup_report = {}

    for qid in prediction_json:
        predictions_inputs['topics'].append(qid)
        reference_instance = reference_json[qid]

        if args.eval_type == 'collection':
            relevant_video_paths = [
                source_resolver.media_path(video_id)
                for video_id in relevant_videos[qid]
            ]

        prediction = prediction_json[qid]['prediction']
        sentences = prediction_json[qid].get('sentences', [])
        claims_per_sentence, recall_evidence_per_sentence = prepare_prediction_claim_views(
            args, sentences, prediction_json[qid]['claims'], prediction, precision_mode,
        )
        predicted_claims, predicted_claim_sentences = flatten_claims_with_sentences(
            sentences, claims_per_sentence,
            require_sentences=precision_mode == "sentence",
        )
        original_claims = list(predicted_claims)
        original_claim_sentences = list(predicted_claim_sentences)
        recall_evidence_claims, _ = flatten_claims_with_sentences(
            sentences, recall_evidence_per_sentence,
        )

        if args.deduplicate_claims == 'exact':
            predicted_claims = deduplicate_claims_exact(predicted_claims)
        elif args.deduplicate_claims == 'semantic':
            if dedup_scorer is None:
                logger.warning("Semantic dedup requested for query '%s' but dedup_scorer is None, skipping", qid)
            else:
                predicted_claims = deduplicate_claims_semantic(predicted_claims, dedup_scorer)

        predicted_claim_sentences = align_claim_sentences(
            predicted_claims, original_claims, original_claim_sentences,
        )
        if precision_mode == "decontextualize":
            if args.deduplicate_claims == 'exact':
                recall_evidence_claims = deduplicate_claims_exact(recall_evidence_claims)
            elif args.deduplicate_claims == 'semantic' and dedup_scorer is not None:
                recall_evidence_claims = deduplicate_claims_semantic(
                    recall_evidence_claims, dedup_scorer,
                )
        else:
            recall_evidence_claims = list(predicted_claims)
        recall_evidence_sentences = list(sentences)

        if args.deduplicate_claims != 'none':
            dedup_report[qid] = build_dedup_report_entry(
                args.deduplicate_claims, original_claims, predicted_claims,
            )

        reference = reference_instance['article']
        reference_claims = list(supported_reference_claims[qid])
        precision_evidence_claims = list(reference_claims)
        precision_evidence_sentences = list(reference_claims)
        if recall_mode == "decontextualize":
            transformed_reference = transform_claims_per_sentence(
                args,
                reference_claims,
                [[claim] for claim in reference_claims],
                reference,
                decontextualize=True,
                preserve_predecomposed=False,
            )
            reference_claims = [claim for group in transformed_reference for claim in group]

        predicted_context = build_claim_contexts(
            precision_mode, predicted_claims, prediction, predicted_claim_sentences,
        )
        reference_context = build_claim_contexts(
            recall_mode, reference_claims, reference, reference_claims,
        )

        predictions_inputs['predictions'].append(prediction)
        predictions_inputs['references'].append(reference)
        predictions_inputs['predicted_claims'].append(predicted_claims)
        predictions_inputs['reference_claims'].append(reference_claims)
        predictions_inputs['predicted_claim_contexts'].append(predicted_context)
        predictions_inputs['reference_claim_contexts'].append(reference_context)
        predictions_inputs['predicted_sentences'].append(sentences)
        predictions_inputs['reference_sentences'].append(reference_claims)
        predictions_inputs['precision_evidence_claims'].append(precision_evidence_claims)
        predictions_inputs['precision_evidence_sentences'].append(precision_evidence_sentences)
        predictions_inputs['recall_evidence_claims'].append(recall_evidence_claims)
        predictions_inputs['recall_evidence_sentences'].append(recall_evidence_sentences)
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
        predicted_claim_contexts=predictions_inputs['predicted_claim_contexts'],
        reference_claim_contexts=predictions_inputs['reference_claim_contexts'],
        precision_system_prompt=precision_text_system,
        precision_user_prompt=precision_text_user,
        recall_system_prompt=recall_text_system,
        recall_user_prompt=recall_text_user,
        precision_video_system_prompt=precision_video_system,
        precision_video_user_prompt=precision_video_user,
        precision_verification_strategy=precision_strategy,
        recall_verification_strategy=recall_strategy,
        window_size=args.window_size,
        predicted_sentences=predictions_inputs['predicted_sentences'],
        reference_sentences=predictions_inputs['reference_sentences'],
        precision_evidence_claims=predictions_inputs['precision_evidence_claims'],
        precision_evidence_sentences=predictions_inputs['precision_evidence_sentences'],
        recall_evidence_claims=predictions_inputs['recall_evidence_claims'],
        recall_evidence_sentences=predictions_inputs['recall_evidence_sentences'],
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    write_outputs(
        args.output_dir, args.prediction, args.eval_type, args.model_name,
        "info_f1_scores", output_scores, claim_verdicts, dedup_report,
        extra_flags={
            "deduplicate_claims": args.deduplicate_claims,
            **claim_context_output_flags(args),
            **verification_strategy_output_flags(args),
            **verdict_output_flags(args),
            **video_policy_output_flags(args),
        },
    )


if __name__ == "__main__":
    main()
