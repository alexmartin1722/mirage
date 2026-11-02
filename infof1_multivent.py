"""InfoF1 driver for the microvent reference format.

Same metric as ``infof1.py`` but reads the microvent ``reference.json`` schema
(``{"version", "topics": [...]}`` with per-claim ``evidence``) instead of the
wikivideo / MAGMaR topic-keyed schema. See ``mirage/microvent.py`` for the
reference normalization (notably: the reference context is the gold claim texts
joined, since microvent has no separate prose article for 14/23 topics).

Reference mode needs no video files. Collection mode scores predicted claims
against the topic's chunks via the VLM/API scorer, so it needs extracted
``.mp4`` files; the companion bash script untars the shards into ``$TMPDIR`` and
passes that directory as ``--video_dir``. The reference is chunk-keyed, so each
chunk_id resolves directly to ``{chunk_id}.mp4`` (no catalog lookup).
"""

import os
import json
import random
import argparse
import logging

from mirage.metrics.infof1 import f1_score
from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
)
from mirage.dedup import deduplicate_claims_exact, deduplicate_claims_semantic, create_text_scorer
from multivent import (
    load_reference, resolve_chunk_paths,
    load_query_to_topic, load_query_to_persona, resolve_reference_entry,
    parse_prediction_entry,
)
from mirage.driver_common import (
    resolve_model_config, add_common_args, add_modality_args,
    apply_query_shard,
    parse_args_with_config, COLLECTION_MODALITIES,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
    filter_claims_by_modality, validate_scorer_modality,
    get_modality_config, resolve_claim_context_modes,
    resolve_verification_contexts, claim_context_output_flags,
    verification_context_output_flags, verdict_output_flags,
    claim_verification_prompts, resolve_video_verification_policy,
    video_policy_output_flags,
    build_claim_contexts, flatten_claims_with_sentences,
    align_claim_sentences, prepare_prediction_claim_views,
    decontextualize_claim_mapping_with_lineage,
    new_decomposition_report, add_decomposition_report_entry,
    add_reference_decontextualization_report,
)

import datasets
import evaluate

logger = logging.getLogger(__name__)

_DESCRIPTION = """Info F1 Metric (microvent reference format)"""
_KWARGS_DESCRIPTION = """Info F1 Metrics"""
_CITATION = """"""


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
        relevant_videos=None,
        eval_type: str = "reference",
        text_scorer: str = "Qwen/Qwen2.5-7B-Instruct",
        video_scorer: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        prompt: str = CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
        api_config: dict = None,
        unli_config: dict = None,
        return_all_judgments: bool = False,
        precision_only: bool = False,
        predicted_claim_contexts=None,
        reference_claim_contexts=None,
        precision_system_prompt=None,
        precision_user_prompt=None,
        recall_system_prompt=None,
        recall_user_prompt=None,
        precision_video_system_prompt=None,
        precision_video_user_prompt=None,
        precision_verification_context="full_text",
        recall_verification_context="full_text",
        window_size=100,
        predicted_sentences=None,
        reference_sentences=None,
        cached_recall_verdicts=None,
        precision_evidence_claims=None,
        precision_evidence_sentences=None,
        recall_evidence_claims=None,
        recall_evidence_sentences=None,
    ):
        return f1_score(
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
            precision_only=precision_only,
            predicted_claim_contexts=predicted_claim_contexts,
            reference_claim_contexts=reference_claim_contexts,
            precision_system_prompt=precision_system_prompt,
            precision_user_prompt=precision_user_prompt,
            recall_system_prompt=recall_system_prompt,
            recall_user_prompt=recall_user_prompt,
            precision_video_system_prompt=precision_video_system_prompt,
            precision_video_user_prompt=precision_video_user_prompt,
            precision_verification_context=precision_verification_context,
            recall_verification_context=recall_verification_context,
            window_size=window_size,
            predicted_sentences=predicted_sentences,
            reference_sentences=reference_sentences,
            cached_recall_verdicts=cached_recall_verdicts,
            precision_evidence_claims=precision_evidence_claims,
            precision_evidence_sentences=precision_evidence_sentences,
            recall_evidence_claims=recall_evidence_claims,
            recall_evidence_sentences=recall_evidence_sentences,
        )


def parse_args():
    parser = argparse.ArgumentParser(description="InfoF1 Metric (microvent)")
    add_common_args(parser, model_name_default="api")
    parser.add_argument("--prediction", type=str, required=True, help="Path to the prediction file")
    parser.add_argument("--reference", type=str, required=True, help="Path to the microvent reference.json")
    parser.add_argument("--queries", type=str, required=True,
                        help="Path to queries.jsonl (maps prediction query_id -> reference topic_id)")
    parser.add_argument("--video_dir", type=str, default=None,
                        help="Directory of extracted {chunk_id}.mp4 files (collection eval only)")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--recall-cache", nargs="*", default=None, metavar="VERDICT_JSON",
                        help="Verdict JSON files from prior scopes whose recall judgments can be "
                             "reused (claims with cached verdicts skip the LLM call)")
    add_modality_args(parser)
    return parse_args_with_config(parser)


def load_recall_cache(verdict_paths):
    """Load recall verdicts from prior scope verdict JSONs into a cache.

    Returns ``{topic_id: {claim_text: bool}}`` merged across all files.
    """
    cache = {}
    for path in verdict_paths:
        with open(path) as f:
            verdicts = json.load(f)
        for topic_id, entry in verdicts.items():
            judgments = entry.get("recall_judgments", [])
            topic_cache = cache.setdefault(topic_id, {})
            for j in judgments:
                if j.get("supported") is not None:
                    topic_cache[j["claim"]] = bool(j["supported"])
    return cache


def _run_scoring(args, prediction_json, reference, query_to_topic,
                  collection_modality=None, modality_config=None,
                  recall_cache=None, query_to_persona=None):
    # Persona-granularity references are keyed by persona_id; derive the map
    # here so callers that predate it keep working.
    if query_to_persona is None:
        query_to_persona = load_query_to_persona(args.queries)
    effective_args = args
    if collection_modality is not None:
        import copy
        effective_args = copy.copy(args)
        effective_args.collection_modality = collection_modality

    text_verifier, video_verifier, api_config, unli_config = resolve_model_config(effective_args)
    validate_scorer_modality(video_verifier, effective_args.modality, effective_args.eval_type,
                             modality_config=modality_config)

    prec_mode, rec_mode = resolve_claim_context_modes(effective_args)
    prec_vstrat, rec_vstrat = resolve_verification_contexts(effective_args)
    if prec_mode == "decontextualize" and not effective_args.decompose_claims:
        logger.warning("--precision_claim_context=decontextualize implies --decompose_claims; enabling.")

    prec_text_sys, prec_text_usr, prec_vid_sys, prec_vid_usr = claim_verification_prompts(
        prec_mode,
        resolve_video_verification_policy(effective_args),
    )
    rec_text_sys, rec_text_usr, _, _ = claim_verification_prompts(rec_mode)

    dedup_scorer = None
    if effective_args.deduplicate_claims == "semantic":
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    predictions_inputs = {
        "predictions": [], "references": [],
        "predicted_claims": [], "reference_claims": [],
        "relevant_videos": [], "topics": [],
        "predicted_claim_contexts": [], "reference_claim_contexts": [],
        "predicted_sentences": [], "reference_sentences": [],
        "precision_evidence_claims": [], "precision_evidence_sentences": [],
        "recall_evidence_claims": [], "recall_evidence_sentences": [],
    }
    dedup_report = {}
    decomp_report = (
        new_decomposition_report()
        if getattr(effective_args, "dump_decompositions", False) else None
    )
    effective_claims_to_modalities = {}
    for query_id in prediction_json:
        topic_id = query_to_topic.get(query_id)
        if topic_id is None:
            logger.warning("query %s not in queries.jsonl; skipping.", query_id)
            continue
        ref_topic = resolve_reference_entry(
            reference, query_id, topic_id, query_to_persona.get(query_id))
        if ref_topic is None:
            logger.warning("topic %s (query %s) not in reference; skipping.", topic_id, query_id)
            continue

        prediction, sentences, raw_claims_per_sentence, _, predecomposed = parse_prediction_entry(
            prediction_json[query_id]
        )
        prepared_claims = prepare_prediction_claim_views(
            effective_args,
            sentences,
            raw_claims_per_sentence,
            prediction,
            prec_mode,
            return_audit=decomp_report is not None,
            instance_id=query_id,
            predecomposed_indices=predecomposed,
        )
        if decomp_report is not None:
            claims_per_sentence, recall_evidence_per_sentence, decomp_entry = prepared_claims
            add_decomposition_report_entry(decomp_report, decomp_entry)
        else:
            claims_per_sentence, recall_evidence_per_sentence = prepared_claims

        predicted_claims, predicted_claim_sentences = flatten_claims_with_sentences(
            sentences, claims_per_sentence,
            require_sentences=prec_mode == "sentence",
        )
        original_claims = list(predicted_claims)
        original_claim_sentences = list(predicted_claim_sentences)
        recall_evidence_claims, _ = flatten_claims_with_sentences(
            sentences, recall_evidence_per_sentence,
        )

        if effective_args.deduplicate_claims == "exact":
            predicted_claims = deduplicate_claims_exact(predicted_claims)
        elif effective_args.deduplicate_claims == "semantic":
            if dedup_scorer is None:
                logger.warning("Semantic dedup requested for query '%s' but dedup_scorer is None, skipping", query_id)
            else:
                predicted_claims = deduplicate_claims_semantic(predicted_claims, dedup_scorer)

        predicted_claim_sentences = align_claim_sentences(
            predicted_claims, original_claims, original_claim_sentences,
        )
        if prec_mode == "decontextualize":
            if effective_args.deduplicate_claims == "exact":
                recall_evidence_claims = deduplicate_claims_exact(recall_evidence_claims)
            elif effective_args.deduplicate_claims == "semantic" and dedup_scorer is not None:
                recall_evidence_claims = deduplicate_claims_semantic(
                    recall_evidence_claims, dedup_scorer,
                )
        else:
            recall_evidence_claims = list(predicted_claims)
        recall_evidence_sentences = list(sentences)

        if effective_args.deduplicate_claims != "none":
            kept_set = set(predicted_claims)
            per_sentence = []
            for si, sent_claims in enumerate(claims_per_sentence):
                kept = [c for c in sent_claims if c in kept_set]
                removed = [c for c in sent_claims if c not in kept_set]
                per_sentence.append({
                    "sentence": sentences[si],
                    "original_claims": sent_claims,
                    "claims_kept": kept,
                    "claims_removed": removed,
                })
            report = build_dedup_report_entry(
                effective_args.deduplicate_claims, original_claims, predicted_claims,
            )
            report["per_sentence"] = per_sentence
            dedup_report[query_id] = report

        if effective_args.max_claims is not None:
            predicted_claims = predicted_claims[:effective_args.max_claims]
            predicted_claim_sentences = predicted_claim_sentences[:effective_args.max_claims]
            recall_evidence_claims = recall_evidence_claims[:effective_args.max_claims]

        cap = getattr(effective_args, "max_precision_claims", None)
        if cap is not None and len(predicted_claims) > cap:
            # Sample rather than take the first N: the head of a report is not a
            # fair draw of its claims. Seeded by query id so the same claims are
            # scored by every metric and judge, and so a rerun reproduces.
            order = random.Random(f"mirage-precision-sample:{query_id}").sample(
                range(len(predicted_claims)), cap)
            order.sort()
            predicted_claims = [predicted_claims[i] for i in order]
            predicted_claim_sentences = [predicted_claim_sentences[i] for i in order]
            # recall_evidence_claims deliberately untouched: recall must stay
            # measured against the whole report.

        ref_claims = filter_claims_by_modality(
            ref_topic["reference_claims"],
            ref_topic["claims_to_modalities"],
            effective_args.modality,
            exclusive=effective_args.modality_exclusive,
            modality_config=modality_config,
        )
        if not ref_claims:
            logger.warning("Query %s (topic %s): no reference claims match "
                           "modality=%s exclusive=%s, skipping",
                           query_id, topic_id, effective_args.modality, effective_args.modality_exclusive)
            continue

        if effective_args.max_claims is not None:
            ref_claims = ref_claims[:effective_args.max_claims]

        precision_evidence_claims = list(ref_claims)
        precision_evidence_sentences = list(ref_claims)

        topic_claim_modalities = {
            claim: list(ref_topic["claims_to_modalities"].get(claim, []))
            for claim in ref_claims
        }
        if rec_mode == "decontextualize" and getattr(effective_args, "decontextualize_reference", True):
            transformed_reference = decontextualize_claim_mapping_with_lineage(
                effective_args,
                topic_claim_modalities,
                ref_topic["structured_context"],
                return_audit=decomp_report is not None,
                instance_id=query_id,
            )
            if decomp_report is not None:
                (
                    topic_claim_modalities,
                    _,
                    reference_decontextualization,
                ) = transformed_reference
                add_reference_decontextualization_report(
                    decomp_report,
                    query_id,
                    reference_decontextualization,
                )
            else:
                topic_claim_modalities, _ = transformed_reference
            ref_claims = list(topic_claim_modalities)

        prec_ctx = build_claim_contexts(
            prec_mode, predicted_claims, prediction, predicted_claim_sentences,
        )
        rec_ctx = build_claim_contexts(
            rec_mode, ref_claims, ref_topic["structured_context"], ref_claims,
        )

        predictions_inputs["topics"].append(query_id)
        predictions_inputs["predictions"].append(prediction)
        predictions_inputs["references"].append(ref_topic["structured_context"])
        predictions_inputs["predicted_claims"].append(predicted_claims)
        predictions_inputs["reference_claims"].append(ref_claims)
        predictions_inputs["predicted_claim_contexts"].append(prec_ctx)
        predictions_inputs["reference_claim_contexts"].append(rec_ctx)
        predictions_inputs["predicted_sentences"].append(sentences)
        predictions_inputs["reference_sentences"].append(ref_claims)
        predictions_inputs["precision_evidence_claims"].append(precision_evidence_claims)
        predictions_inputs["precision_evidence_sentences"].append(precision_evidence_sentences)
        predictions_inputs["recall_evidence_claims"].append(recall_evidence_claims)
        predictions_inputs["recall_evidence_sentences"].append(recall_evidence_sentences)
        effective_claims_to_modalities[query_id] = topic_claim_modalities

        if effective_args.eval_type == "collection":
            predictions_inputs["relevant_videos"].append(
                resolve_chunk_paths(ref_topic["chunks"], effective_args.video_dir)
            )

    need_modality_breakdown = effective_args.modality == "all"
    need_verdicts = effective_args.dump_claim_verdicts or need_modality_breakdown

    per_topic_cache = None
    if recall_cache:
        per_topic_cache = [recall_cache.get(tid) for tid in predictions_inputs["topics"]]
        n_cached = sum(1 for c in per_topic_cache if c)
        logger.info("recall cache: %d/%d topics have cached verdicts", n_cached, len(per_topic_cache))

    infof1 = InfoF1()
    scores = infof1.compute(
        predictions=predictions_inputs["predictions"],
        references=predictions_inputs["references"],
        predicted_claims=predictions_inputs["predicted_claims"],
        reference_claims=predictions_inputs["reference_claims"],
        relevant_videos=predictions_inputs["relevant_videos"] if effective_args.eval_type == "collection" else None,
        text_scorer=text_verifier,
        video_scorer=video_verifier,
        eval_type=effective_args.eval_type,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=need_verdicts,
        precision_only=getattr(effective_args, 'precision_only', False),
        predicted_claim_contexts=predictions_inputs["predicted_claim_contexts"],
        reference_claim_contexts=predictions_inputs["reference_claim_contexts"],
        precision_system_prompt=prec_text_sys,
        precision_user_prompt=prec_text_usr,
        recall_system_prompt=rec_text_sys,
        recall_user_prompt=rec_text_usr,
        precision_video_system_prompt=prec_vid_sys,
        precision_video_user_prompt=prec_vid_usr,
        precision_verification_context=prec_vstrat,
        recall_verification_context=rec_vstrat,
        window_size=effective_args.window_size,
        predicted_sentences=predictions_inputs["predicted_sentences"],
        reference_sentences=predictions_inputs["reference_sentences"],
        cached_recall_verdicts=per_topic_cache,
        precision_evidence_claims=predictions_inputs["precision_evidence_claims"],
        precision_evidence_sentences=predictions_inputs["precision_evidence_sentences"],
        recall_evidence_claims=predictions_inputs["recall_evidence_claims"],
        recall_evidence_sentences=predictions_inputs["recall_evidence_sentences"],
    )

    per_modality_data = None
    if need_modality_breakdown:
        per_modality_data = effective_claims_to_modalities

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs["topics"], effective_args.dump_claim_verdicts,
        per_modality_data=per_modality_data, modality_config=modality_config,
    )
    return output_scores, claim_verdicts, dedup_report, decomp_report


def _merge_recall_from_ref(scores, ref_scores_path):
    with open(ref_scores_path) as f:
        ref_scores = json.load(f)
    for qid, entry in scores.items():
        ref_entry = ref_scores.get(qid, {})
        if "per_collection_modality" in entry:
            for mod, mod_entry in entry["per_collection_modality"].items():
                recall = ref_entry.get("recall", 0.0)
                mod_entry["recall"] = recall
                p = mod_entry.get("precision", 0.0)
                mod_entry["f1"] = 2 * p * recall / (p + recall) if (p + recall) else 0.0
        else:
            recall = ref_entry.get("recall", 0.0)
            entry["recall"] = recall
            p = entry.get("precision", 0.0)
            entry["f1"] = 2 * p * recall / (p + recall) if (p + recall) else 0.0
    return scores


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    mc = get_modality_config(args)

    with open(args.prediction) as f:
        prediction_json = json.load(f)
    prediction_json = apply_query_shard(prediction_json, getattr(args, "query_shard", None))
    reference = load_reference(args.reference)
    query_to_topic = load_query_to_topic(args.queries)
    query_to_persona = load_query_to_persona(args.queries)

    if args.eval_type == "collection" and not args.video_dir:
        raise SystemExit("--video_dir is required for collection eval (extracted .mp4 dir)")

    os.makedirs(args.output_dir, exist_ok=True)

    recall_cache = None
    if args.recall_cache:
        existing = [p for p in args.recall_cache if os.path.exists(p)]
        if existing:
            recall_cache = load_recall_cache(existing)
            total_claims = sum(len(v) for v in recall_cache.values())
            logger.info("loaded recall cache: %d topics, %d claim verdicts from %d files",
                        len(recall_cache), total_claims, len(existing))

    claim_ctx_flags = {
        **claim_context_output_flags(args),
        **verification_context_output_flags(args),
        **verdict_output_flags(args),
        **video_policy_output_flags(args),
    }

    if getattr(args, "collection_modality", None) == "all":
        merged_scores = {}
        merged_verdicts = {}
        merged_dedup = {}
        merged_decomp = None
        for mod in COLLECTION_MODALITIES:
            logger.info("=== collection_modality: %s ===", mod)
            scores, verdicts, dedup, decomp = _run_scoring(
                args, prediction_json, reference, query_to_topic,
                collection_modality=mod, modality_config=mc,
                recall_cache=recall_cache, query_to_persona=query_to_persona,
            )
            for topic, entry in scores.items():
                if topic not in merged_scores:
                    merged_scores[topic] = {"per_collection_modality": {}}
                merged_scores[topic]["per_collection_modality"][mod] = entry
            if verdicts:
                for topic, v in verdicts.items():
                    merged_verdicts.setdefault(topic, {})[mod] = v
            if dedup and not merged_dedup:
                merged_dedup = dedup
            if decomp is not None and merged_decomp is None:
                merged_decomp = decomp

        if args.precision_only and args.ref_scores:
            _merge_recall_from_ref(merged_scores, args.ref_scores)

        write_outputs(
            args.output_dir, args.prediction, args.eval_type, args.model_name,
            "info_f1_scores", merged_scores,
            merged_verdicts if merged_verdicts else None,
            merged_dedup,
            extra_flags={
                "modality": getattr(args, "modality", None),
                "collection_modality": "all",
                "deduplicate_claims": args.deduplicate_claims,
                "max_claims": getattr(args, "max_claims", None),
                "max_precision_claims": getattr(args, "max_precision_claims", None),
                **claim_ctx_flags,
            },
            decomp_report=merged_decomp,
        )
    else:
        scores, verdicts, dedup, decomp = _run_scoring(
            args, prediction_json, reference, query_to_topic,
            modality_config=mc, recall_cache=recall_cache,
            query_to_persona=query_to_persona,
        )

        if args.precision_only and args.ref_scores:
            _merge_recall_from_ref(scores, args.ref_scores)

        write_outputs(
            args.output_dir, args.prediction, args.eval_type, args.model_name,
            "info_f1_scores", scores, verdicts, dedup,
            extra_flags={
                "modality": getattr(args, "modality", None),
                "collection_modality": getattr(args, "collection_modality", None),
                "deduplicate_claims": args.deduplicate_claims,
                "max_claims": getattr(args, "max_claims", None),
                "max_precision_claims": getattr(args, "max_precision_claims", None),
                **claim_ctx_flags,
            },
            decomp_report=decomp,
        )

if __name__ == "__main__":
    main()
