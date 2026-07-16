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
import argparse
import logging

from mirage.metrics.infof1 import f1_score
from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_USER_PROMPT,
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT,
)
from mirage.dedup import deduplicate_claims_exact, deduplicate_claims_semantic, create_text_scorer
from mirage.decomposition import decompose_claims_per_sentence
from microvent import (
    load_reference, resolve_chunk_paths,
    load_query_to_topic, parse_prediction_entry,
)
from mirage.driver_common import (
    resolve_model_config, add_common_args, add_modality_args,
    parse_args_with_config, COLLECTION_MODALITIES,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
    filter_claims_by_modality, validate_scorer_modality,
    get_modality_config,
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
        prompt: str = CLAIM_VERIFICATION_TEXT_USER_PROMPT,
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
        precision_verification_strategy="full_text",
        recall_verification_strategy="full_text",
        window_size=100,
        predicted_sentences=None,
        reference_sentences=None,
        cached_recall_verdicts=None,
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
            precision_verification_strategy=precision_verification_strategy,
            recall_verification_strategy=recall_verification_strategy,
            window_size=window_size,
            predicted_sentences=predicted_sentences,
            reference_sentences=reference_sentences,
            cached_recall_verdicts=cached_recall_verdicts,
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


def _resolve_claim_context_modes(args):
    base = args.claim_context
    prec = args.precision_claim_context or base
    rec = args.recall_claim_context or base
    return prec, rec


def _resolve_verification_strategies(args):
    base = args.verification_strategy
    prec = args.precision_verification_strategy or base
    rec = args.recall_verification_strategy or base
    return prec, rec


def _prompts_for_mode(mode):
    if mode in ("none", "decontextualize"):
        return (
            CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
            CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
            CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT,
            CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT,
        )
    return (
        CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_TEXT_USER_PROMPT,
        CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
    )


def _build_claim_to_sentence(sentences, claims_per_sentence):
    mapping = {}
    for si, sent_claims in enumerate(claims_per_sentence):
        for c in sent_claims:
            if c not in mapping:
                mapping[c] = sentences[si]
    return mapping


def _build_claim_context(mode, claims, full_text, claim_to_sentence=None):
    if mode in ("none", "decontextualize"):
        return ""
    if mode == "sentence":
        return [claim_to_sentence.get(c, "") for c in claims]
    return full_text


def _run_scoring(args, prediction_json, reference, query_to_topic,
                  collection_modality=None, modality_config=None,
                  recall_cache=None):
    effective_args = args
    if collection_modality is not None:
        import copy
        effective_args = copy.copy(args)
        effective_args.collection_modality = collection_modality

    text_verifier, video_verifier, api_config, unli_config = resolve_model_config(effective_args)
    validate_scorer_modality(video_verifier, effective_args.modality, effective_args.eval_type,
                             modality_config=modality_config)

    prec_mode, rec_mode = _resolve_claim_context_modes(effective_args)
    prec_vstrat, rec_vstrat = _resolve_verification_strategies(effective_args)
    need_decomp = effective_args.decompose_claims
    if prec_mode == "decontextualize" and not need_decomp:
        logger.warning("--precision_claim_context=decontextualize implies --decompose_claims; enabling.")
        need_decomp = True

    prec_text_sys, prec_text_usr, prec_vid_sys, prec_vid_usr = _prompts_for_mode(prec_mode)
    rec_text_sys, rec_text_usr, _, _ = _prompts_for_mode(rec_mode)

    dedup_scorer = None
    if effective_args.deduplicate_claims == "semantic":
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    predictions_inputs = {
        "predictions": [], "references": [],
        "predicted_claims": [], "reference_claims": [],
        "relevant_videos": [], "topics": [],
        "predicted_claim_contexts": [], "reference_claim_contexts": [],
        "predicted_sentences": [], "reference_sentences": [],
    }
    dedup_report = {}
    decomp_report = {}

    for query_id in prediction_json:
        topic_id = query_to_topic.get(query_id)
        if topic_id is None:
            logger.warning("query %s not in queries.jsonl; skipping.", query_id)
            continue
        ref_topic = reference.get(topic_id) or reference.get(query_id)
        if ref_topic is None:
            logger.warning("topic %s (query %s) not in reference; skipping.", topic_id, query_id)
            continue

        prediction, sentences, claims_per_sentence, _, pre_decomp = parse_prediction_entry(prediction_json[query_id])

        if need_decomp:
            decontextualize = prec_mode == "decontextualize"
            result = decompose_claims_per_sentence(
                sentences, claims_per_sentence,
                api_base=effective_args.api_base,
                api_model=effective_args.api_model,
                max_tokens=effective_args.decomp_max_tokens,
                concurrency=effective_args.decomp_concurrency,
                pre_decomposed_indices=pre_decomp,
                decontextualize=decontextualize,
                prediction_text=prediction,
            )
            if decontextualize:
                claims_per_sentence, decontext_data = result
                for si, sent in enumerate(prediction_json[query_id]):
                    sent["claims"] = decontext_data[si]
            else:
                claims_per_sentence = result
                for si, sent in enumerate(prediction_json[query_id]):
                    sent["claims"] = claims_per_sentence[si]

        predicted_claims = [c for sent_claims in claims_per_sentence for c in sent_claims]
        original_claims = list(predicted_claims)

        if effective_args.deduplicate_claims == "exact":
            predicted_claims = deduplicate_claims_exact(predicted_claims)
        elif effective_args.deduplicate_claims == "semantic":
            if dedup_scorer is None:
                logger.warning("Semantic dedup requested for query '%s' but dedup_scorer is None, skipping", query_id)
            else:
                predicted_claims = deduplicate_claims_semantic(predicted_claims, dedup_scorer)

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

        pred_c2s = _build_claim_to_sentence(sentences, claims_per_sentence) if prec_mode == "sentence" else None
        ref_c2s = {c: c for c in ref_claims} if rec_mode == "sentence" else None
        prec_ctx = _build_claim_context(prec_mode, predicted_claims, prediction, claim_to_sentence=pred_c2s)
        rec_ctx = _build_claim_context(rec_mode, ref_claims, ref_topic["structured_context"], claim_to_sentence=ref_c2s)

        predictions_inputs["topics"].append(query_id)
        predictions_inputs["predictions"].append(prediction)
        predictions_inputs["references"].append(ref_topic["structured_context"])
        predictions_inputs["predicted_claims"].append(predicted_claims)
        predictions_inputs["reference_claims"].append(ref_claims)
        predictions_inputs["predicted_claim_contexts"].append(prec_ctx)
        predictions_inputs["reference_claim_contexts"].append(rec_ctx)
        predictions_inputs["predicted_sentences"].append(sentences)
        predictions_inputs["reference_sentences"].append(ref_claims)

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
        precision_verification_strategy=prec_vstrat,
        recall_verification_strategy=rec_vstrat,
        window_size=effective_args.window_size,
        predicted_sentences=predictions_inputs["predicted_sentences"],
        reference_sentences=predictions_inputs["reference_sentences"],
        cached_recall_verdicts=per_topic_cache,
    )

    per_modality_data = None
    if need_modality_breakdown:
        per_modality_data = {}
        for query_id in predictions_inputs["topics"]:
            topic_id = query_to_topic.get(query_id)
            ref_key = topic_id if topic_id in reference else query_id
            if ref_key in reference:
                per_modality_data[query_id] = reference[ref_key]["claims_to_modalities"]

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs["topics"], effective_args.dump_claim_verdicts,
        per_modality_data=per_modality_data, modality_config=modality_config,
    )
    return output_scores, claim_verdicts, dedup_report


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

    prec_mode, rec_mode = _resolve_claim_context_modes(args)

    with open(args.prediction) as f:
        prediction_json = json.load(f)
    reference = load_reference(args.reference)
    query_to_topic = load_query_to_topic(args.queries)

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

    prec_vstrat, rec_vstrat = _resolve_verification_strategies(args)

    claim_ctx_flags = {}
    if prec_mode == rec_mode and prec_mode != "full":
        claim_ctx_flags["claim_context"] = prec_mode
    else:
        if prec_mode != "full":
            claim_ctx_flags["precision_claim_context"] = prec_mode
        if rec_mode != "full":
            claim_ctx_flags["recall_claim_context"] = rec_mode

    if prec_vstrat == rec_vstrat and prec_vstrat != "full_text":
        claim_ctx_flags["verification_strategy"] = prec_vstrat
    else:
        if prec_vstrat != "full_text":
            claim_ctx_flags["precision_verification_strategy"] = prec_vstrat
        if rec_vstrat != "full_text":
            claim_ctx_flags["recall_verification_strategy"] = rec_vstrat
    if args.window_size != 100 and (prec_vstrat != "full_text" or rec_vstrat != "full_text"):
        claim_ctx_flags["window_size"] = args.window_size

    if getattr(args, "collection_modality", None) == "all":
        merged_scores = {}
        merged_verdicts = {}
        merged_dedup = {}
        for mod in COLLECTION_MODALITIES:
            logger.info("=== collection_modality: %s ===", mod)
            scores, verdicts, dedup = _run_scoring(
                args, prediction_json, reference, query_to_topic,
                collection_modality=mod, modality_config=mc,
                recall_cache=recall_cache,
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
                **claim_ctx_flags,
            },
        )
    else:
        scores, verdicts, dedup = _run_scoring(args, prediction_json, reference, query_to_topic,
                                                modality_config=mc, recall_cache=recall_cache)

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
                **claim_ctx_flags,
            },
        )

    need_decomp = args.decompose_claims or prec_mode == "decontextualize"
    if need_decomp:
        with open(args.prediction, "w") as f:
            json.dump(prediction_json, f, indent=2, ensure_ascii=False)
        logger.info("wrote decomposed claims back to %s", args.prediction)


if __name__ == "__main__":
    main()
