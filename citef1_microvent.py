"""CiteF1 driver for the microvent reference format.

Same metric as ``citef1.py`` but reads the microvent ``reference.json`` schema.
See ``mirage/microvent.py`` for the reference normalization.

Video identifier scheme by eval type (used consistently on the reference and
prediction sides so they match):

- ``reference`` mode needs no video files -- identifiers are bare ``chunk_id``
  strings, exactly as they appear in reference evidence and prediction citations.
- ``collection`` mode scores claims against real videos -- identifiers are the
  extracted ``{chunk_id}.mp4`` paths under ``--video_dir`` (the bash wrapper
  untars the shards into ``$TMPDIR``).
"""

import os
import json
import argparse
from typing import Callable, Dict, List
import logging

import datasets
import evaluate

from mirage.metrics.citef1 import f1_score
from mirage.dedup import (
    deduplicate_claim_dict_exact, deduplicate_claim_dict_semantic,
    create_text_scorer,
)
from mirage.decomposition import decompose_claims_per_sentence
from microvent import (
    load_reference, resolve_chunk_paths,
    load_query_to_topic, parse_prediction_entry,
)
from mirage.driver_common import (
    resolve_model_config, add_common_args, add_modality_args,
    parse_args_with_config, COLLECTION_MODALITIES,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
    filter_claims_to_chunks_by_modality, validate_scorer_modality,
    get_modality_config,
)

os.environ["DECORD_EOF_RETRY_MAX"] = "20480"
logger = logging.getLogger(__name__)

_DESCRIPTION = """Cite F1 Metric (microvent reference format)"""
_KWARGS_DESCRIPTION = """Cite F1 Metrics"""
_CITATION = """"""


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
            reference_urls=["", ""],
        )

    def _compute(
        self,
        predictions,
        references,
        pred_claims_to_videos,
        pred_videos_to_sentences,
        ref_claims_to_videos,
        ref_videos_to_claims,
        eval_type: str = "reference",
        text_scorer: str = "Qwen/Qwen2.5-7B-Instruct",
        video_scorer: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        api_config: dict = None,
        unli_config: dict = None,
        return_all_judgments: bool = False,
        precision_only: bool = False,
        cached_recall_verdicts=None,
    ):
        return f1_score(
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
            precision_only=precision_only,
            cached_recall_verdicts=cached_recall_verdicts,
        )


def normalize_to_chunk_id(citation: str) -> str:
    name = citation
    if name.startswith("file://"):
        name = name[len("file://"):]
    name = os.path.basename(name)
    if name.endswith(".mp4"):
        name = name[:-len(".mp4")]
    return name


def make_resolver(eval_type: str, video_dir: str) -> Callable[[str], List[str]]:
    if eval_type == "collection":
        return lambda cid: resolve_chunk_paths([cid], video_dir, warn=False)
    return lambda cid: [cid]


def build_reference_mappings(reference: dict, resolve: Callable[[str], List[str]]):
    ref_claims_to_videos: Dict[str, Dict[str, List[str]]] = {}
    ref_videos_to_claims: Dict[str, Dict[str, List[str]]] = {}
    for topic_id, ref_topic in reference.items():
        c2v: Dict[str, List[str]] = {}
        v2c: Dict[str, List[str]] = {}
        for claim, chunk_ids in ref_topic["claims_to_chunks"].items():
            identifiers: List[str] = []
            for chunk_id in chunk_ids:
                for ident in resolve(chunk_id):
                    if ident not in identifiers:
                        identifiers.append(ident)
                    v2c.setdefault(ident, [])
                    if claim not in v2c[ident]:
                        v2c[ident].append(claim)
            if identifiers:
                c2v[claim] = identifiers
        ref_claims_to_videos[topic_id] = c2v
        ref_videos_to_claims[topic_id] = v2c
    return ref_claims_to_videos, ref_videos_to_claims


def build_prediction_mappings(
    prediction_json: dict,
    resolve: Callable[[str], List[str]],
    deduplicate_claims: str = "none",
    dedup_scorer=None,
    decompose_claims: bool = False,
    decomp_api_base: str = "http://localhost:8000/v1",
    decomp_api_model: str = None,
    decomp_concurrency: int = 32,
):
    pred_videos_to_sentences: Dict[str, Dict[str, List[str]]] = {}
    pred_claims_to_videos: Dict[str, Dict[str, List[str]]] = {}
    dedup_report: Dict[str, dict] = {}

    for query_id in prediction_json:
        v2s: Dict[str, List[str]] = {}
        c2v: Dict[str, List[str]] = {}

        _, sentences, claims_per_sentence, citations_per_sentence, pre_decomp = parse_prediction_entry(
            prediction_json[query_id]
        )

        if decompose_claims:
            claims_per_sentence = decompose_claims_per_sentence(
                sentences, claims_per_sentence,
                api_base=decomp_api_base,
                api_model=decomp_api_model,
                concurrency=decomp_concurrency,
                pre_decomposed_indices=pre_decomp,
            )
            for si, sent in enumerate(prediction_json[query_id]):
                sent["claims"] = claims_per_sentence[si]

        all_claim_instances: List[str] = []
        for i, sentence in enumerate(sentences):
            sentence_claims = claims_per_sentence[i]
            sentence_citations = citations_per_sentence[i]

            resolved_cites: List[str] = []
            for cite in sentence_citations:
                for ident in resolve(normalize_to_chunk_id(cite)):
                    if ident not in resolved_cites:
                        resolved_cites.append(ident)

            for ident in resolved_cites:
                v2s.setdefault(ident, []).append(sentence)

            for claim in sentence_claims:
                all_claim_instances.append(claim)
                if deduplicate_claims != "none" and claim in c2v:
                    continue
                bucket = c2v.setdefault(claim, [])
                for ident in resolved_cites:
                    if ident not in bucket:
                        bucket.append(ident)

        before_semantic_keys = list(c2v.keys())
        if deduplicate_claims == "semantic":
            if dedup_scorer is None:
                logger.warning("Semantic dedup requested for query '%s' but dedup_scorer is None, skipping", query_id)
            else:
                c2v = deduplicate_claim_dict_semantic(c2v, dedup_scorer)

        if deduplicate_claims != "none":
            report = build_dedup_report_entry(
                deduplicate_claims, all_claim_instances,
                c2v, before_semantic_keys,
            )
            kept_set = set(c2v.keys())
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
            report["per_sentence"] = per_sentence
            dedup_report[query_id] = report

        pred_videos_to_sentences[query_id] = v2s
        pred_claims_to_videos[query_id] = c2v

    return pred_claims_to_videos, pred_videos_to_sentences, dedup_report


def parse_args():
    parser = argparse.ArgumentParser(description="CiteF1 Metric (microvent)")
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
    args = parse_args_with_config(parser)
    os.makedirs(args.output_dir, exist_ok=True)
    return args


def load_recall_cache(verdict_paths):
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
                  recall_cache=None):
    effective_args = args
    if collection_modality is not None:
        import copy
        effective_args = copy.copy(args)
        effective_args.collection_modality = collection_modality

    text_verifier, video_verifier, api_config, unli_config = resolve_model_config(effective_args)
    validate_scorer_modality(video_verifier, effective_args.modality, effective_args.eval_type,
                             modality_config=modality_config)

    dedup_scorer = None
    if effective_args.deduplicate_claims == "semantic":
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    resolve = make_resolver(effective_args.eval_type, effective_args.video_dir)
    ref_claims_to_videos, ref_videos_to_claims = build_reference_mappings(reference, resolve)
    pred_claims_to_videos, pred_videos_to_sentences, dedup_report = build_prediction_mappings(
        prediction_json, resolve,
        deduplicate_claims=effective_args.deduplicate_claims,
        dedup_scorer=dedup_scorer,
        decompose_claims=effective_args.decompose_claims,
        decomp_api_base=effective_args.api_base,
        decomp_api_model=effective_args.api_model,
        decomp_concurrency=effective_args.decomp_concurrency,
    )

    predictions_inputs = {
        "predictions": [], "references": [],
        "pred_claims_to_videos": [], "pred_videos_to_sentences": [],
        "ref_claims_to_videos": [], "ref_videos_to_claims": [],
        "topics": [],
    }
    for query_id in prediction_json:
        topic_id = query_to_topic.get(query_id)
        if topic_id is None:
            logger.warning("query %s not in queries.jsonl; skipping.", query_id)
            continue
        ref_key = topic_id if topic_id in reference else query_id
        if ref_key not in reference:
            logger.warning("topic %s (query %s) not in reference; skipping.", topic_id, query_id)
            continue
        prediction, _, _, _, _ = parse_prediction_entry(prediction_json[query_id])

        topic_c2v = ref_claims_to_videos[ref_key]
        topic_v2c = ref_videos_to_claims[ref_key]
        if effective_args.modality != "all":
            topic_c2v = filter_claims_to_chunks_by_modality(
                topic_c2v, reference[ref_key]["claims_to_modalities"],
                effective_args.modality, exclusive=effective_args.modality_exclusive,
                modality_config=modality_config,
            )
            if not topic_c2v:
                logger.warning("Query %s (topic %s): no reference claims match "
                               "modality=%s exclusive=%s, skipping",
                               query_id, topic_id, effective_args.modality, effective_args.modality_exclusive)
                continue
            topic_v2c = {}
            for claim, vids in topic_c2v.items():
                for vid in vids:
                    topic_v2c.setdefault(vid, [])
                    if claim not in topic_v2c[vid]:
                        topic_v2c[vid].append(claim)

        if effective_args.max_claims is not None:
            pred_c2v = pred_claims_to_videos[query_id]
            pred_keys = list(pred_c2v.keys())[:effective_args.max_claims]
            pred_claims_to_videos[query_id] = {k: pred_c2v[k] for k in pred_keys}

            ref_keys = list(topic_c2v.keys())[:effective_args.max_claims]
            topic_c2v = {k: topic_c2v[k] for k in ref_keys}
            topic_v2c = {}
            for claim, vids in topic_c2v.items():
                for vid in vids:
                    topic_v2c.setdefault(vid, [])
                    if claim not in topic_v2c[vid]:
                        topic_v2c[vid].append(claim)

        predictions_inputs["topics"].append(query_id)
        predictions_inputs["predictions"].append(prediction)
        predictions_inputs["references"].append(reference[ref_key]["structured_context"])
        predictions_inputs["pred_claims_to_videos"].append(pred_claims_to_videos[query_id])
        predictions_inputs["pred_videos_to_sentences"].append(pred_videos_to_sentences[query_id])
        predictions_inputs["ref_claims_to_videos"].append(topic_c2v)
        predictions_inputs["ref_videos_to_claims"].append(topic_v2c)

    need_modality_breakdown = effective_args.modality == "all"
    need_verdicts = effective_args.dump_claim_verdicts or need_modality_breakdown

    per_topic_cache = None
    if recall_cache:
        per_topic_cache = [recall_cache.get(tid) for tid in predictions_inputs["topics"]]
        n_cached = sum(1 for c in per_topic_cache if c)
        logger.info("recall cache: %d/%d topics have cached verdicts", n_cached, len(per_topic_cache))

    citef1 = CiteF1()
    scores = citef1.compute(
        predictions=predictions_inputs["predictions"],
        references=predictions_inputs["references"],
        pred_claims_to_videos=predictions_inputs["pred_claims_to_videos"],
        pred_videos_to_sentences=predictions_inputs["pred_videos_to_sentences"],
        ref_claims_to_videos=predictions_inputs["ref_claims_to_videos"],
        ref_videos_to_claims=predictions_inputs["ref_videos_to_claims"],
        eval_type=effective_args.eval_type,
        text_scorer=text_verifier,
        video_scorer=video_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=need_verdicts,
        precision_only=getattr(effective_args, 'precision_only', False),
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
            "cite_f1_scores", merged_scores,
            merged_verdicts if merged_verdicts else None,
            merged_dedup,
            extra_flags={
                "modality": getattr(args, "modality", None),
                "collection_modality": "all",
                "deduplicate_claims": args.deduplicate_claims,
                "max_claims": getattr(args, "max_claims", None),
            },
        )
    else:
        scores, verdicts, dedup = _run_scoring(args, prediction_json, reference, query_to_topic,
                                                modality_config=mc, recall_cache=recall_cache)

        if args.precision_only and args.ref_scores:
            _merge_recall_from_ref(scores, args.ref_scores)

        write_outputs(
            args.output_dir, args.prediction, args.eval_type, args.model_name,
            "cite_f1_scores", scores, verdicts, dedup,
            extra_flags={
                "modality": getattr(args, "modality", None),
                "collection_modality": getattr(args, "collection_modality", None),
                "deduplicate_claims": args.deduplicate_claims,
                "max_claims": getattr(args, "max_claims", None),
            },
        )


if __name__ == "__main__":
    main()
