"""InfoF1 driver for RAGTIME (text RAG).

RAGTIME predictions and references use the generic MiRAGE format. This driver
adds convenience features for the RAGTIME workflow:
  - Batch mode: pass ``--preds_dir`` to evaluate all ``ragtime_pred_*.json``
    files in one run, with ``--resume`` to skip completed outputs.
  - Single mode: pass ``--prediction`` / ``--reference`` as usual.

Usage (single):
    python infof1_ragtime.py \
        --prediction data/ragtime/ragtime_pred_extractive-rag.json \
        --reference data/ragtime/ragtime_reference.json \
        --model_name api --api_base http://localhost:8000/v1

Usage (batch):
    python infof1_ragtime.py \
        --preds_dir data/ragtime/predictions \
        --reference data/ragtime/ragtime_reference.json \
        --model_name api --api_base http://localhost:8000/v1 --resume
"""

import os
import json
import glob
import argparse
import logging
import sys

from mirage.metrics.infof1 import _score_with_strategy, _warn_clue_context_ignored
from mirage.metrics.ragtime import (
    flatten_proxy_evidence,
    normalize_nugget_groups,
    nugget_source_ids,
    resolve_document_chunks,
    score_claims_text_collection,
    score_grouped_info_recall,
)
from mirage.models import create_scorer
from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_SYSTEM_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_USER_PROMPT,
)
from mirage.dedup import deduplicate_claims_exact, deduplicate_claims_semantic, create_text_scorer
from mirage.driver_common import (
    resolve_model_config, add_common_args, override_prompt, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
    resolve_claim_context_modes, resolve_verification_strategies,
    claim_context_output_flags, verification_strategy_output_flags,
    verdict_output_flags,
    claim_verification_prompts, build_claim_contexts,
    flatten_claims_with_sentences, align_claim_sentences,
    prepare_prediction_claim_views,
    new_decomposition_report, add_decomposition_report_entry,
    add_reference_decontextualization_report,
    decontextualize_reference_claim_groups,
    _build_output_filename,
)

import datasets
import evaluate

logger = logging.getLogger(__name__)


def _output_flags(args):
    flags = {
        "deduplicate_claims": args.deduplicate_claims,
        "decompose_claims": bool(args.decompose_claims),
        "precision_only": bool(args.precision_only),
        "max_claims": args.max_claims,
        **claim_context_output_flags(args),
        **verification_strategy_output_flags(args),
        **verdict_output_flags(args),
    }
    if args.eval_type == "collection":
        flags.update({
            "collection_document_scope": args.collection_document_scope,
            "document_chunk_chars": args.document_chunk_chars,
            "document_chunk_overlap_chars": args.document_chunk_overlap_chars,
            "missing_gold_document_policy": args.missing_gold_document_policy,
            "missing_cited_document_policy": args.missing_cited_document_policy,
        })
    return flags


class InfoF1(evaluate.Metric):
    def _info(self):
        return evaluate.MetricInfo(
            description="Info F1 Metric",
            citation="",
            inputs_description="Info F1 Metrics",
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
        eval_type="reference",
        text_scorer="Qwen/Qwen2.5-7B-Instruct",
        prompt=CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
        api_config=None,
        unli_config=None,
        return_all_judgments=False,
        predicted_claim_contexts=None,
        reference_claim_contexts=None,
        precision_system_prompt=None,
        precision_user_prompt=None,
        recall_system_prompt=None,
        recall_user_prompt=None,
        precision_verification_strategy="full_text",
        recall_verification_strategy="full_text",
        window_size=100,
        predicted_sentences=None,
        reference_sentences=None,
        precision_evidence_claims=None,
        precision_evidence_sentences=None,
        recall_evidence_claims=None,
        recall_evidence_sentences=None,
        reference_claim_groups=None,
        reference_hypothesis_claims=None,
        relevant_text_sources=None,
        precision_only=False,
    ):
        if reference_claim_groups is None:
            raise ValueError(
                "RAGTIME InfoF1 requires grouped Q+A nuggets; regenerate the "
                "reference with scripts/conversion/convert_ragtime*.py."
            )
        if eval_type not in {"reference", "collection"}:
            raise ValueError("eval_type must be 'reference' or 'collection'")
        if eval_type == "collection" and relevant_text_sources is None:
            raise ValueError("RAGTIME collection InfoF1 requires relevant_text_sources")

        p_sys = precision_system_prompt or CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
        p_usr = precision_user_prompt or prompt
        r_sys = (
            recall_system_prompt
            or RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
        )
        r_usr = (
            recall_user_prompt
            or RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
        )
        model = create_scorer(
            text_scorer, modality="text", api_config=api_config,
            unli_config=unli_config,
        )
        _warn_clue_context_ignored(model, predicted_claim_contexts, "precision")
        if not precision_only:
            _warn_clue_context_ignored(model, reference_claim_contexts, "recall")

        scores = []
        for index, topic_claims in enumerate(predicted_claims):
            groups = normalize_nugget_groups(reference_claim_groups[index])
            precision_context = (
                predicted_claim_contexts[index]
                if predicted_claim_contexts is not None else ""
            )
            recall_context = (
                reference_claim_contexts[index]
                if reference_claim_contexts is not None else ""
            )
            proxy_claims = (
                precision_evidence_claims[index]
                if precision_evidence_claims is not None
                else flatten_proxy_evidence(groups)
            )
            proxy_sentences = (
                precision_evidence_sentences[index]
                if precision_evidence_sentences is not None else proxy_claims
            )

            if eval_type == "reference":
                precision_result = _score_with_strategy(
                    strategy=precision_verification_strategy,
                    hypothesis_claims=topic_claims,
                    hypothesis_context=precision_context,
                    reference_context=references[index],
                    scorer=model,
                    system_prompt=p_sys,
                    user_prompt=p_usr,
                    return_all_judgments=return_all_judgments,
                    reference_claims=proxy_claims,
                    reference_sentences=proxy_sentences,
                    window_size=window_size,
                )
            else:
                precision_result = score_claims_text_collection(
                    hypothesis_claims=topic_claims,
                    source_documents=relevant_text_sources[index],
                    scorer=model,
                    system_prompt=p_sys,
                    user_prompt=p_usr,
                    hypothesis_context=precision_context,
                    return_all_judgments=return_all_judgments,
                )
            if return_all_judgments:
                precision, precision_judgments = precision_result
            else:
                precision, precision_judgments = precision_result, None

            recall = None
            recall_judgments = None
            if not precision_only:
                recall_result = score_grouped_info_recall(
                    groups=groups,
                    prediction_context=predictions[index],
                    scorer=model,
                    system_prompt=r_sys,
                    user_prompt=r_usr,
                    verification_strategy=recall_verification_strategy,
                    prediction_claims=(
                        recall_evidence_claims[index]
                        if recall_evidence_claims is not None else topic_claims
                    ),
                    prediction_sentences=(
                        recall_evidence_sentences[index]
                        if recall_evidence_sentences is not None
                        else (predicted_sentences[index] if predicted_sentences else None)
                    ),
                    claim_context=recall_context,
                    reference_hypothesis_claims=(
                        reference_hypothesis_claims[index]
                        if reference_hypothesis_claims is not None else None
                    ),
                    window_size=window_size,
                    return_all_judgments=return_all_judgments,
                )
                if return_all_judgments:
                    recall, recall_judgments = recall_result
                else:
                    recall = recall_result

            if recall is None:
                f1 = None
            elif precision + recall == 0:
                f1 = 0.0
            else:
                f1 = 2 * precision * recall / (precision + recall)
            entry = {"precision": precision, "recall": recall, "f1": f1}
            if return_all_judgments:
                entry["precision_judgments"] = precision_judgments
                entry["recall_judgments"] = recall_judgments
            scores.append(entry)
        return scores


def parse_args():
    parser = argparse.ArgumentParser(
        description="InfoF1 — RAGTIME text RAG evaluation. "
                    "Supports single-file and batch modes.",
    )
    add_common_args(parser, model_name_default="api")
    # Validate this group after config loading so ``preds_dir`` or
    # ``prediction`` supplied by a JSON config can satisfy it.
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument('--prediction', type=str,
                       help='Path to a single prediction JSON')
    group.add_argument('--preds_dir', type=str,
                       help='Directory of ragtime_pred_*.json files (batch mode)')
    parser.add_argument('--reference', type=str, required=True,
                        help='Path to the reference JSON')
    parser.add_argument(
        '--docs_lookup', type=str, default='data/ragtime/cited_docs.json',
        help='Compact JSON mapping RAGTIME document IDs to text (collection only)',
    )
    parser.add_argument('--document_chunk_chars', type=int, default=6000,
                        help='Maximum characters per complete-document chunk')
    parser.add_argument('--document_chunk_overlap_chars', type=int, default=500,
                        help='Character overlap between document chunks')
    parser.add_argument('--max_combined_chars', type=int, default=20000,
                        help='Shared RAGTIME joint-citation budget (used by CiteF1)')
    parser.add_argument(
        '--missing_document_policy', choices=['error', 'warn'], default=None,
        help='Deprecated fallback for both RAGTIME missing-document policies',
    )
    parser.add_argument(
        '--missing_gold_document_policy', choices=['error', 'warn'], default=None,
        help='How official gold collection documents missing from the lookup are handled',
    )
    parser.add_argument(
        '--missing_cited_document_policy', choices=['error', 'warn'], default=None,
        help='How retrieved/cited documents missing from the lookup are handled',
    )
    parser.add_argument(
        '--collection_document_scope', choices=['gold', 'retrieved'], default='gold',
        help='Collection Info evidence: official gold documents or run-retrieved documents',
    )
    parser.add_argument('--output_dir', type=str, default='outputs/ragtime')
    parser.add_argument('--resume', action='store_true',
                        help='Skip prediction files whose output already exists (batch mode)')
    args = parse_args_with_config(parser)
    if args.prediction and args.preds_dir:
        explicit_prediction = any(
            token == '--prediction' or token.startswith('--prediction=')
            for token in sys.argv[1:]
        )
        explicit_preds_dir = any(
            token == '--preds_dir' or token.startswith('--preds_dir=')
            for token in sys.argv[1:]
        )
        if explicit_prediction and not explicit_preds_dir:
            args.preds_dir = None
        elif explicit_preds_dir and not explicit_prediction:
            args.prediction = None
        else:
            parser.error('specify exactly one of --prediction or --preds_dir')
    if not args.prediction and not args.preds_dir:
        parser.error('one of --prediction or --preds_dir is required')
    if args.missing_gold_document_policy is None:
        args.missing_gold_document_policy = args.missing_document_policy or 'error'
    if args.missing_cited_document_policy is None:
        args.missing_cited_document_policy = args.missing_document_policy or 'warn'
    if args.document_chunk_chars <= 0:
        parser.error("--document_chunk_chars must be positive")
    if not 0 <= args.document_chunk_overlap_chars < args.document_chunk_chars:
        parser.error(
            "--document_chunk_overlap_chars must be non-negative and smaller "
            "than --document_chunk_chars"
        )
    if args.max_combined_chars <= 0:
        parser.error("--max_combined_chars must be positive")
    return args


def evaluate_single(prediction_json, reference_json, document_lookup, infof1, args,
                    text_verifier, api_config, unli_config, dedup_scorer):
    precision_mode, recall_mode = resolve_claim_context_modes(args)
    precision_strategy, recall_strategy = resolve_verification_strategies(args)
    precision_text_system, precision_text_user, _, _ = claim_verification_prompts(precision_mode)
    if recall_mode in ('none', 'decontextualize'):
        recall_text_system = RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
        recall_text_user = RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
    else:
        recall_text_system = RAGTIME_NUGGET_VERIFICATION_TEXT_SYSTEM_PROMPT
        recall_text_user = RAGTIME_NUGGET_VERIFICATION_TEXT_USER_PROMPT

    # A config may replace any of these four without editing mirage/prompts.py,
    # which is what lets a prompt sweep run through this driver unmodified.
    overrides = getattr(args, "prompt_overrides", None)
    precision_text_system = override_prompt(
        overrides, "precision_system", precision_text_system
    )
    precision_text_user = override_prompt(
        overrides, "precision_user", precision_text_user
    )
    recall_text_system = override_prompt(overrides, "recall_system", recall_text_system)
    recall_text_user = override_prompt(overrides, "recall_user", recall_text_user)
    predictions_inputs = {
        "predictions": [], "references": [],
        "predicted_claims": [], "reference_claims": [],
        "predicted_claim_contexts": [], "reference_claim_contexts": [],
        "predicted_sentences": [], "reference_sentences": [], "topics": [],
        "precision_evidence_claims": [], "precision_evidence_sentences": [],
        "recall_evidence_claims": [], "recall_evidence_sentences": [],
        "reference_claim_groups": [], "reference_hypothesis_claims": [],
        "relevant_text_sources": [],
    }
    dedup_report = {}
    decomp_report = new_decomposition_report() if getattr(args, "dump_decompositions", False) else None

    for instance in prediction_json:
        if instance not in reference_json:
            logger.warning("Instance '%s' not in reference, skipping", instance)
            continue

        predictions_inputs['topics'].append(instance)
        ref = reference_json[instance]

        prediction = prediction_json[instance]['prediction']
        sentences = prediction_json[instance].get('sentences', [])
        prepared_claims = prepare_prediction_claim_views(
            args,
            sentences,
            prediction_json[instance].get('claims', []),
            prediction,
            precision_mode,
            return_audit=decomp_report is not None,
            instance_id=instance,
        )
        if decomp_report is not None:
            claims_per_sentence, recall_evidence_per_sentence, decomp_entry = prepared_claims
            add_decomposition_report_entry(decomp_report, decomp_entry)
        else:
            claims_per_sentence, recall_evidence_per_sentence = prepared_claims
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
        elif args.deduplicate_claims == 'semantic' and dedup_scorer:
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
            dedup_report[instance] = build_dedup_report_entry(
                args.deduplicate_claims, original_claims, predicted_claims,
            )

        if getattr(args, 'max_claims', None) is not None:
            predicted_claims = predicted_claims[:args.max_claims]
            predicted_claim_sentences = predicted_claim_sentences[:args.max_claims]
            recall_evidence_claims = recall_evidence_claims[:args.max_claims]

        try:
            reference_groups = normalize_nugget_groups(ref.get('claims', {}))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"RAGTIME reference topic {instance!r} is not a canonical grouped "
                "Q+A reference. Regenerate it with convert_ragtime.py or "
                f"convert_ragtime_batch.py: {error}"
            ) from error
        reference_claims = flatten_proxy_evidence(reference_groups)
        precision_evidence_claims = list(reference_claims)
        precision_evidence_sentences = list(reference_claims)
        reference_hypothesis_claims = None
        if recall_mode == "decontextualize":
            transformed_reference = decontextualize_reference_claim_groups(
                args,
                reference_claims,
                ref["article"],
                return_audit=decomp_report is not None,
                instance_id=instance,
            )
            if decomp_report is not None:
                reference_hypothesis_claims, reference_audit = transformed_reference
                add_reference_decontextualization_report(
                    decomp_report, instance, reference_audit,
                )
            else:
                reference_hypothesis_claims = transformed_reference

        predicted_context = build_claim_contexts(
            precision_mode, predicted_claims, prediction, predicted_claim_sentences,
        )
        reference_context = build_claim_contexts(
            recall_mode, reference_claims, ref['article'], reference_claims,
        )

        relevant_text_sources = {}
        if args.eval_type == 'collection':
            if args.collection_document_scope == 'gold':
                collection_source_ids = nugget_source_ids(reference_groups)
            else:
                collection_source_ids = prediction_json[instance].get('documents', [])
                if not collection_source_ids:
                    raise ValueError(
                        f"RAGTIME prediction topic {instance!r} has no run-level "
                        "'documents'. Regenerate it with the current converter or "
                        "use --collection_document_scope gold."
                    )
            relevant_text_sources, missing_sources = resolve_document_chunks(
                collection_source_ids,
                document_lookup,
                chunk_chars=args.document_chunk_chars,
                overlap_chars=args.document_chunk_overlap_chars,
            )
            if missing_sources:
                sample = ', '.join(missing_sources[:5])
                message = (
                    f"RAGTIME topic {instance!r} is missing text for "
                    f"{len(missing_sources)}/{len(collection_source_ids)} collection "
                    f"document(s); examples: {sample}"
                )
                missing_policy = (
                    args.missing_gold_document_policy
                    if args.collection_document_scope == 'gold'
                    else args.missing_cited_document_policy
                )
                if missing_policy == 'error':
                    raise ValueError(
                        message + ". Build a complete compact lookup with "
                        "scripts/conversion/build_ragtime_docs_lookup.py."
                    )
                logger.warning(message)

        predictions_inputs['predictions'].append(prediction)
        predictions_inputs['references'].append(ref['article'])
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
        predictions_inputs['reference_claim_groups'].append(reference_groups)
        predictions_inputs['reference_hypothesis_claims'].append(
            reference_hypothesis_claims
        )
        predictions_inputs['relevant_text_sources'].append(relevant_text_sources)

    if not predictions_inputs['topics']:
        logger.warning("No matching topics found")
        return {}, None, {}, decomp_report

    scores = infof1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        predicted_claims=predictions_inputs['predicted_claims'],
        reference_claims=predictions_inputs['reference_claims'],
        eval_type=args.eval_type,
        text_scorer=text_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
        predicted_claim_contexts=predictions_inputs['predicted_claim_contexts'],
        reference_claim_contexts=predictions_inputs['reference_claim_contexts'],
        precision_system_prompt=precision_text_system,
        precision_user_prompt=precision_text_user,
        recall_system_prompt=recall_text_system,
        recall_user_prompt=recall_text_user,
        precision_verification_strategy=precision_strategy,
        recall_verification_strategy=recall_strategy,
        window_size=args.window_size,
        predicted_sentences=predictions_inputs['predicted_sentences'],
        reference_sentences=predictions_inputs['reference_sentences'],
        precision_evidence_claims=predictions_inputs['precision_evidence_claims'],
        precision_evidence_sentences=predictions_inputs['precision_evidence_sentences'],
        recall_evidence_claims=predictions_inputs['recall_evidence_claims'],
        recall_evidence_sentences=predictions_inputs['recall_evidence_sentences'],
        reference_claim_groups=predictions_inputs['reference_claim_groups'],
        reference_hypothesis_claims=predictions_inputs[
            'reference_hypothesis_claims'
        ],
        relevant_text_sources=predictions_inputs['relevant_text_sources'],
        precision_only=args.precision_only,
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    return output_scores, claim_verdicts, dedup_report, decomp_report


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.reference) as f:
        reference_json = json.load(f)

    document_lookup = {}
    if args.eval_type == 'collection':
        logger.info("Loading RAGTIME document text lookup from %s", args.docs_lookup)
        with open(args.docs_lookup) as f:
            document_lookup = json.load(f)
        if not isinstance(document_lookup, dict):
            raise ValueError("--docs_lookup must contain a JSON object mapping IDs to text")
        logger.info("Loaded %d RAGTIME document texts", len(document_lookup))

    text_verifier, _, api_config, unli_config = resolve_model_config(args)

    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    infof1 = InfoF1()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.prediction:
        pred_files = [args.prediction]
    else:
        pred_files = sorted(glob.glob(os.path.join(args.preds_dir, "ragtime_pred_*.json")))
        logger.info("Found %d prediction files in %s", len(pred_files), args.preds_dir)

    for pred_path in pred_files:
        run_name = os.path.basename(pred_path).replace("ragtime_pred_", "").replace(".json", "")
        if args.resume and args.preds_dir:
            out_path = os.path.join(
                args.output_dir,
                _build_output_filename(
                    pred_path, args.eval_type, args.model_name,
                    "info_f1_scores", _output_flags(args),
                ),
            )
            if os.path.exists(out_path):
                logger.info("Skipping %s (output exists)", run_name)
                continue

        logger.info("=== Evaluating: %s ===", run_name)

        with open(pred_path) as f:
            prediction_json = json.load(f)

        output_scores, claim_verdicts, dedup_report, decomp_report = evaluate_single(
            prediction_json, reference_json, document_lookup, infof1, args,
            text_verifier, api_config, unli_config, dedup_scorer,
        )

        write_outputs(
            args.output_dir, pred_path, args.eval_type, args.model_name,
            "info_f1_scores", output_scores, claim_verdicts, dedup_report,
            extra_flags=_output_flags(args),
            decomp_report=decomp_report,
        )


if __name__ == "__main__":
    main()
