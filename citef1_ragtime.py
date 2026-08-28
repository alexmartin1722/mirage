"""CiteF1 driver for RAGTIME text reports.

Reference Cite Precision verifies each predicted subclaim against Q+A nugget
proxies attested by that subclaim's cited sources.  Collection Cite Precision
verifies it against the complete text of those cited documents, split into
bounded, overlapping chunks.  Cite Recall is the same in both settings: each
grouped reference nugget must be present in a prediction sentence that cites a
source attesting that particular accepted answer.  Every sentence/source
occurrence is judged independently; separate report sentences are never
concatenated as evidence.
"""

import argparse
import glob
import json
import logging
import os
import sys
from typing import Any, Dict, List, Mapping, Union

import datasets
import evaluate

from mirage.dedup import create_text_scorer
from mirage.driver_common import (
    _build_output_filename,
    add_common_args,
    build_claim_contexts,
    build_claim_occurrences,
    claim_context_output_flags,
    verdict_output_flags,
    claim_verification_prompts,
    extract_scores_and_verdicts,
    override_prompt,
    parse_args_with_config,
    prepare_prediction_claim_views,
    resolve_claim_context_modes,
    resolve_model_config,
    new_decomposition_report,
    add_decomposition_report_entry,
    add_reference_decontextualization_report,
    decontextualize_reference_claim_groups,
    write_outputs,
)
from mirage.metrics.citef1 import (
    _citation_prompts_for_context_mode,
    _occurrence_contexts,
    _score_reference_precision,
    _warn_clue_context_ignored,
)
from mirage.metrics.ragtime import (
    flatten_proxy_evidence,
    normalize_nugget_groups,
    resolve_document_chunks,
    score_claims_joint_text_collection,
    score_claims_text_collection,
    score_grouped_cite_recall,
    source_proxy_evidence,
)
from mirage.models import create_scorer
from mirage.prompts import (
    CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CITATION_VERIFICATION_TEXT_USER_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_SYSTEM_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_USER_PROMPT,
)


logger = logging.getLogger(__name__)
ClaimContext = Union[str, List[str]]


def _output_flags(args: argparse.Namespace) -> Dict[str, Any]:
    flags = {
        "deduplicate_claims": args.deduplicate_claims,
        "decompose_claims": bool(args.decompose_claims),
        "precision_only": bool(args.precision_only),
        "max_claims": args.max_claims,
        "citation_evidence_mode": args.citation_evidence_mode,
        **claim_context_output_flags(args),
        **verdict_output_flags(args),
    }
    if args.eval_type == "collection":
        flags.update({
            "document_chunk_chars": args.document_chunk_chars,
            "document_chunk_overlap_chars": args.document_chunk_overlap_chars,
            "missing_cited_document_policy": args.missing_cited_document_policy,
        })
        if args.citation_evidence_mode == "joint":
            flags["max_combined_chars"] = args.max_combined_chars
    return flags


def _context_at(contexts: ClaimContext, index: int) -> str:
    return contexts[index] if isinstance(contexts, list) else contexts


def _collection_precision_judgment(
    occurrence: Mapping[str, Any],
    mode: str,
    available_sources: List[str],
    unavailable_sources: List[str],
    detail: Mapping[str, Any] | None,
) -> Dict[str, Any]:
    evaluated_source_set = set()
    if detail:
        if mode == "joint":
            for window in detail.get("evaluated_windows", []):
                evaluated_source_set.update(
                    item["source_id"] for item in window.get("evidence", [])
                )
        else:
            evaluated_source_set.update(
                item["source_id"]
                for item in detail.get("evaluated_evidence", [])
            )
    evaluated_sources = [
        source for source in available_sources if source in evaluated_source_set
    ]
    skipped_sources = [
        source for source in available_sources if source not in evaluated_source_set
    ]
    judgment = {
        "claim_id": occurrence["claim_id"],
        "claim": occurrence["claim"],
        "supported": bool(detail and detail.get("supported")),
        "citation_evidence_mode": mode,
        "citations": list(occurrence["citations"]),
        "evaluated_sources": evaluated_sources,
        "skipped_sources": skipped_sources,
        "unavailable_sources": unavailable_sources,
        "collection_judgment": detail,
    }
    for key in ("sentence_index", "claim_index"):
        if key in occurrence:
            judgment[key] = occurrence[key]
    return judgment


def _score_collection_precision(
    occurrences: List[Dict[str, Any]],
    hypothesis_context: ClaimContext,
    source_documents: Mapping[str, List[str]],
    scorer,
    system_prompt: str,
    user_prompt: str,
    citation_evidence_mode: str,
    max_combined_chars: int,
) -> tuple[float, List[Dict[str, Any]]]:
    """Score each occurrence against only its own cited document text."""
    judgments = []
    for index, occurrence in enumerate(occurrences):
        available_sources = [
            source for source in occurrence["citations"]
            if source_documents.get(source)
        ]
        unavailable_sources = [
            source for source in occurrence["citations"]
            if not source_documents.get(source)
        ]
        occurrence_documents = {
            source: source_documents[source] for source in available_sources
        }

        detail = None
        if occurrence_documents:
            score_function = (
                score_claims_joint_text_collection
                if citation_evidence_mode == "joint"
                else score_claims_text_collection
            )
            score_kwargs = {}
            if citation_evidence_mode == "joint":
                score_kwargs["max_context_chars"] = max_combined_chars
            _, details = score_function(
                hypothesis_claims=[occurrence["claim"]],
                source_documents=occurrence_documents,
                scorer=scorer,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                hypothesis_context=_context_at(hypothesis_context, index),
                return_all_judgments=True,
                **score_kwargs,
            )
            detail = details[0]

        judgments.append(_collection_precision_judgment(
            occurrence,
            citation_evidence_mode,
            available_sources,
            unavailable_sources,
            detail,
        ))

    precision = (
        sum(1.0 for judgment in judgments if judgment["supported"])
        / len(judgments)
        if judgments else 0.0
    )
    return precision, judgments


class CiteF1(evaluate.Metric):
    """RAGTIME-specific binary CiteF1 metric wrapper."""

    def _info(self):
        return evaluate.MetricInfo(
            description="RAGTIME Cite F1 Metric",
            citation="",
            inputs_description="RAGTIME Cite F1 inputs",
            features=[datasets.Features({
                "predictions": datasets.Value("string", id="sequence"),
                "references": datasets.Value("string", id="sequence"),
            })],
            codebase_urls=[""],
            reference_urls=[""],
        )

    def _compute(
        self,
        predictions,
        references,
        pred_claims_to_videos,
        pred_videos_to_sentences,
        reference_claim_groups,
        reference_hypothesis_claims=None,
        collection_text_sources=None,
        eval_type="reference",
        text_scorer="Qwen/Qwen2.5-7B-Instruct",
        api_config=None,
        unli_config=None,
        return_all_judgments=False,
        citation_evidence_mode="independent",
        precision_claim_context="none",
        recall_claim_context="none",
        predicted_claim_contexts=None,
        reference_claim_contexts=None,
        precision_system_prompt=CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT,
        precision_user_prompt=CITATION_VERIFICATION_TEXT_USER_PROMPT,
        recall_system_prompt=RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
        recall_user_prompt=RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
        max_combined_chars=20000,
        precision_only=False,
    ):
        if eval_type not in {"reference", "collection"}:
            raise ValueError("eval_type must be 'reference' or 'collection'")
        if citation_evidence_mode not in {"independent", "joint"}:
            raise ValueError("citation_evidence_mode must be 'independent' or 'joint'")
        if len(reference_claim_groups) != len(predictions):
            raise ValueError("reference_claim_groups must align with predictions")
        if eval_type == "collection" and collection_text_sources is None:
            raise ValueError("RAGTIME collection CiteF1 requires collection_text_sources")

        model = create_scorer(
            text_scorer,
            modality="text",
            api_config=api_config,
            unli_config=unli_config,
        )
        _warn_clue_context_ignored(model, precision_claim_context, "precision")
        if not precision_only:
            _warn_clue_context_ignored(model, recall_claim_context, "recall")

        scores = []
        for index, occurrences in enumerate(pred_claims_to_videos):
            groups = normalize_nugget_groups(reference_claim_groups[index])
            precision_context = (
                predicted_claim_contexts[index]
                if predicted_claim_contexts is not None else ""
            )
            recall_context = (
                reference_claim_contexts[index]
                if reference_claim_contexts is not None else ""
            )

            if eval_type == "reference":
                precision, precision_judgments = _score_reference_precision(
                    occurrences=occurrences,
                    hypothesis_context=precision_context,
                    reference_sources_to_claims=source_proxy_evidence(groups),
                    scorer=model,
                    system_prompt=precision_system_prompt,
                    user_prompt=precision_user_prompt,
                    citation_evidence_mode=citation_evidence_mode,
                )
            else:
                precision, precision_judgments = _score_collection_precision(
                    occurrences=occurrences,
                    hypothesis_context=precision_context,
                    source_documents=collection_text_sources[index],
                    scorer=model,
                    system_prompt=precision_system_prompt,
                    user_prompt=precision_user_prompt,
                    citation_evidence_mode=citation_evidence_mode,
                    max_combined_chars=max_combined_chars,
                )

            recall = None
            recall_judgments = None
            if not precision_only:
                recall_result = score_grouped_cite_recall(
                    groups=groups,
                    predicted_source_sentences=pred_videos_to_sentences[index],
                    scorer=model,
                    system_prompt=recall_system_prompt,
                    user_prompt=recall_user_prompt,
                    claim_context=recall_context,
                    reference_hypothesis_claims=(
                        reference_hypothesis_claims[index]
                        if reference_hypothesis_claims is not None else None
                    ),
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
        description="CiteF1 — RAGTIME text RAG citation evaluation. "
                    "Supports single-file and batch modes.",
    )
    add_common_args(parser, model_name_default="api")
    # Validate this group after config loading so ``preds_dir`` or
    # ``prediction`` supplied by a JSON config can satisfy it.
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument("--prediction", type=str,
                       help="Path to a single prediction JSON")
    group.add_argument("--preds_dir", type=str,
                       help="Directory of ragtime_pred_*.json files (batch mode)")
    parser.add_argument("--reference", type=str, required=True,
                        help="Path to the grouped RAGTIME reference JSON")
    parser.add_argument(
        "--docs_lookup", type=str, default="data/ragtime/cited_docs.json",
        help="Compact JSON mapping RAGTIME document IDs to text (collection only)",
    )
    parser.add_argument("--document_chunk_chars", type=int, default=6000,
                        help="Maximum characters per complete-document chunk")
    parser.add_argument("--document_chunk_overlap_chars", type=int, default=500,
                        help="Character overlap between document chunks")
    parser.add_argument(
        "--max_combined_chars", "--joint_context_chars",
        dest="max_combined_chars", type=int, default=20000,
        help="Maximum characters per separated joint collection context",
    )
    parser.add_argument(
        "--missing_document_policy", choices=["error", "warn"], default=None,
        help="Deprecated fallback for both RAGTIME missing-document policies",
    )
    parser.add_argument(
        "--missing_gold_document_policy", choices=["error", "warn"], default=None,
        help="Accepted for shared RAGTIME configs; used by InfoF1 gold collection",
    )
    parser.add_argument(
        "--missing_cited_document_policy", choices=["error", "warn"], default=None,
        help="How cited documents absent from the collection lookup are handled",
    )
    parser.add_argument(
        "--collection_document_scope", choices=["gold", "retrieved"], default="gold",
        help="Accepted for shared RAGTIME configs; Cite Precision always uses cited documents",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/ragtime")
    parser.add_argument("--resume", action="store_true",
                        help="Skip prediction files whose output already exists")
    args = parse_args_with_config(parser)
    if args.prediction and args.preds_dir:
        explicit_prediction = any(
            token == "--prediction" or token.startswith("--prediction=")
            for token in sys.argv[1:]
        )
        explicit_preds_dir = any(
            token == "--preds_dir" or token.startswith("--preds_dir=")
            for token in sys.argv[1:]
        )
        if explicit_prediction and not explicit_preds_dir:
            args.preds_dir = None
        elif explicit_preds_dir and not explicit_prediction:
            args.prediction = None
        else:
            parser.error("specify exactly one of --prediction or --preds_dir")
    if not args.prediction and not args.preds_dir:
        parser.error("one of --prediction or --preds_dir is required")
    if args.missing_gold_document_policy is None:
        args.missing_gold_document_policy = args.missing_document_policy or "error"
    if args.missing_cited_document_policy is None:
        args.missing_cited_document_policy = args.missing_document_policy or "warn"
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


def _normalize_prediction_citations(raw_citations) -> List[str]:
    normalized = []
    for citation in raw_citations or []:
        if isinstance(citation, Mapping):
            source = citation.get("doc_id", citation.get("source_id", ""))
        else:
            source = citation
        source = str(source).strip() if source is not None else ""
        if source and source != "no-reference-doc" and source not in normalized:
            normalized.append(source)
    return normalized


def evaluate_single(
    prediction_json,
    reference_json,
    document_lookup,
    citef1,
    args,
    text_verifier,
    api_config,
    unli_config,
    dedup_scorer,
):
    precision_mode, recall_mode = resolve_claim_context_modes(args)
    precision_system, precision_user = _citation_prompts_for_context_mode(
        precision_mode,
        CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT,
        CITATION_VERIFICATION_TEXT_USER_PROMPT,
    )
    if args.eval_type == "collection":
        precision_system, precision_user, _, _ = claim_verification_prompts(
            precision_mode
        )
    if recall_mode in {"none", "decontextualize"}:
        recall_system = RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
        recall_user = RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
    else:
        recall_system = RAGTIME_NUGGET_VERIFICATION_TEXT_SYSTEM_PROMPT
        recall_user = RAGTIME_NUGGET_VERIFICATION_TEXT_USER_PROMPT

    # A config may replace any of these four without editing mirage/prompts.py,
    # which is what lets a prompt sweep run through this driver unmodified.
    overrides = getattr(args, "prompt_overrides", None)
    precision_system = override_prompt(overrides, "precision_system", precision_system)
    precision_user = override_prompt(overrides, "precision_user", precision_user)
    recall_system = override_prompt(overrides, "recall_system", recall_system)
    recall_user = override_prompt(overrides, "recall_user", recall_user)

    inputs = {
        "predictions": [],
        "references": [],
        "pred_claims_to_videos": [],
        "pred_videos_to_sentences": [],
        "reference_claim_groups": [],
        "reference_hypothesis_claims": [],
        "collection_text_sources": [],
        "predicted_claim_contexts": [],
        "reference_claim_contexts": [],
        "topics": [],
    }
    dedup_report = {}
    decomp_report = new_decomposition_report() if getattr(args, "dump_decompositions", False) else None

    for topic, prediction_instance in prediction_json.items():
        if topic not in reference_json:
            logger.warning("Instance %r not in reference, skipping", topic)
            continue
        reference_instance = reference_json[topic]
        try:
            groups = normalize_nugget_groups(reference_instance.get("claims", {}))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"RAGTIME reference topic {topic!r} is not a canonical grouped "
                "Q+A reference. Regenerate it with convert_ragtime.py or "
                f"convert_ragtime_batch.py: {error}"
            ) from error

        prediction = prediction_instance["prediction"]
        sentences = prediction_instance.get("sentences", [])
        prepared_claims = prepare_prediction_claim_views(
            args,
            sentences,
            prediction_instance.get("claims", []),
            prediction,
            precision_mode,
            return_audit=decomp_report is not None,
            instance_id=topic,
        )
        if decomp_report is not None:
            claims, _, decomp_entry = prepared_claims
            add_decomposition_report_entry(decomp_report, decomp_entry)
        else:
            claims, _ = prepared_claims

        raw_citations = prediction_instance.get("citations", [])
        normalized_citations = []
        source_sentences: Dict[str, List[Dict[str, Any]]] = {}
        for sentence_index, sentence in enumerate(sentences):
            sentence_citations = _normalize_prediction_citations(
                raw_citations[sentence_index]
                if sentence_index < len(raw_citations) else []
            )
            normalized_citations.append(sentence_citations)
            for source in sentence_citations:
                source_sentences.setdefault(source, []).append({
                    "occurrence_id": f"{topic}:s{sentence_index}",
                    "sentence_index": sentence_index,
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
        if report is not None:
            dedup_report[topic] = report

        precision_context = _occurrence_contexts(
            occurrences, prediction, precision_mode,
        )
        proxy_claims = flatten_proxy_evidence(groups)
        reference_hypothesis_claims = None
        if recall_mode == "decontextualize":
            transformed_reference = decontextualize_reference_claim_groups(
                args,
                proxy_claims,
                reference_instance["article"],
                return_audit=decomp_report is not None,
                instance_id=topic,
            )
            if decomp_report is not None:
                reference_hypothesis_claims, reference_audit = transformed_reference
                add_reference_decontextualization_report(
                    decomp_report, topic, reference_audit,
                )
            else:
                reference_hypothesis_claims = transformed_reference
        recall_context = build_claim_contexts(
            recall_mode,
            proxy_claims,
            reference_instance["article"],
            proxy_claims,
        )

        collection_sources = {}
        if args.eval_type == "collection":
            cited_sources = []
            for occurrence in occurrences:
                for source in occurrence["citations"]:
                    if source not in cited_sources:
                        cited_sources.append(source)
            collection_sources, missing_sources = resolve_document_chunks(
                cited_sources,
                document_lookup,
                chunk_chars=args.document_chunk_chars,
                overlap_chars=args.document_chunk_overlap_chars,
            )
            if missing_sources:
                sample = ", ".join(missing_sources[:5])
                message = (
                    f"RAGTIME topic {topic!r} is missing text for "
                    f"{len(missing_sources)}/{len(cited_sources)} cited document(s); "
                    f"examples: {sample}"
                )
                if args.missing_cited_document_policy == "error":
                    raise ValueError(
                        message + ". Build a complete compact lookup with "
                        "scripts/conversion/build_ragtime_docs_lookup.py."
                    )
                logger.warning(message + "; unavailable citations score unsupported")

        inputs["topics"].append(topic)
        inputs["predictions"].append(prediction)
        inputs["references"].append(reference_instance["article"])
        inputs["pred_claims_to_videos"].append(occurrences)
        inputs["pred_videos_to_sentences"].append(source_sentences)
        inputs["reference_claim_groups"].append(groups)
        inputs["reference_hypothesis_claims"].append(reference_hypothesis_claims)
        inputs["collection_text_sources"].append(collection_sources)
        inputs["predicted_claim_contexts"].append(precision_context)
        inputs["reference_claim_contexts"].append(recall_context)

    if not inputs["topics"]:
        logger.warning("No matching topics found")
        return {}, None, {}, decomp_report

    scores = citef1.compute(
        predictions=inputs["predictions"],
        references=inputs["references"],
        pred_claims_to_videos=inputs["pred_claims_to_videos"],
        pred_videos_to_sentences=inputs["pred_videos_to_sentences"],
        reference_claim_groups=inputs["reference_claim_groups"],
        reference_hypothesis_claims=inputs["reference_hypothesis_claims"],
        collection_text_sources=inputs["collection_text_sources"],
        eval_type=args.eval_type,
        text_scorer=text_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
        citation_evidence_mode=args.citation_evidence_mode,
        precision_claim_context=precision_mode,
        recall_claim_context=recall_mode,
        predicted_claim_contexts=inputs["predicted_claim_contexts"],
        reference_claim_contexts=inputs["reference_claim_contexts"],
        precision_system_prompt=precision_system,
        precision_user_prompt=precision_user,
        recall_system_prompt=recall_system,
        recall_user_prompt=recall_user,
        max_combined_chars=args.max_combined_chars,
        precision_only=args.precision_only,
    )
    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, inputs["topics"], args.dump_claim_verdicts,
    )
    return output_scores, claim_verdicts, dedup_report, decomp_report


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.reference) as file:
        reference_json = json.load(file)

    document_lookup = {}
    if args.eval_type == "collection":
        logger.info("Loading RAGTIME document text lookup from %s", args.docs_lookup)
        with open(args.docs_lookup) as file:
            document_lookup = json.load(file)
        if not isinstance(document_lookup, dict):
            raise ValueError("--docs_lookup must contain a JSON object mapping IDs to text")
        logger.info("Loaded %d RAGTIME document texts", len(document_lookup))

    text_verifier, _, api_config, unli_config = resolve_model_config(args)
    dedup_scorer = None
    if args.deduplicate_claims == "semantic":
        dedup_scorer = create_text_scorer(
            text_verifier, api_config=api_config, unli_config=unli_config,
        )

    citef1 = CiteF1()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.prediction:
        prediction_files = [args.prediction]
    else:
        prediction_files = sorted(glob.glob(
            os.path.join(args.preds_dir, "ragtime_pred_*.json")
        ))
        logger.info("Found %d prediction files in %s", len(prediction_files), args.preds_dir)

    for prediction_path in prediction_files:
        run_name = (
            os.path.basename(prediction_path)
            .replace("ragtime_pred_", "")
            .replace(".json", "")
        )
        if args.resume and args.preds_dir:
            output_path = os.path.join(
                args.output_dir,
                _build_output_filename(
                    prediction_path,
                    args.eval_type,
                    args.model_name,
                    "cite_f1_scores",
                    _output_flags(args),
                ),
            )
            if os.path.exists(output_path):
                logger.info("Skipping %s (output exists)", run_name)
                continue

        logger.info("=== Evaluating: %s ===", run_name)
        with open(prediction_path) as file:
            prediction_json = json.load(file)
        output_scores, claim_verdicts, dedup_report, decomp_report = evaluate_single(
            prediction_json,
            reference_json,
            document_lookup,
            citef1,
            args,
            text_verifier,
            api_config,
            unli_config,
            dedup_scorer,
        )
        write_outputs(
            args.output_dir,
            prediction_path,
            args.eval_type,
            args.model_name,
            "cite_f1_scores",
            output_scores,
            claim_verdicts,
            dedup_report,
            extra_flags=_output_flags(args),
            decomp_report=decomp_report,
        )


if __name__ == "__main__":
    main()
