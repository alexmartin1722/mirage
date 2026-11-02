"""CiteF1 driver for the microvent reference format.

Same metric as ``citef1.py`` but reads the microvent ``reference.json`` schema.
See ``mirage/microvent.py`` for the reference normalization.

Reference evidence and prediction citations always use canonical bare
``chunk_id`` strings. Collection mode separately maps each available ID to the
extracted ``{chunk_id}.mp4`` path under ``--video_dir``. Keeping identity and
media location separate means a missing file remains an unavailable citation
instead of disappearing from the prediction or reference mappings.
"""

import os
import json
import random
import argparse
from typing import Callable, Dict, List
import logging

import datasets
import evaluate

from mirage.metrics.citef1 import f1_score
from mirage.dedup import create_text_scorer
from multivent import (
    load_reference, resolve_chunk_paths,
    load_query_to_topic, load_query_to_persona, resolve_reference_key,
    parse_prediction_entry,
)
from mirage.driver_common import (
    resolve_model_config, add_common_args, add_modality_args,
    apply_query_shard,
    parse_args_with_config, COLLECTION_MODALITIES,
    extract_scores_and_verdicts, write_outputs,
    filter_claims_to_chunks_by_modality, validate_scorer_modality,
    get_modality_config, build_claim_occurrences,
    resolve_claim_context_modes, claim_context_output_flags,
    verdict_output_flags, resolve_video_verification_policy,
    video_policy_output_flags,
    decontextualize_claim_mapping_with_lineage,
    prepare_prediction_claim_views,
    new_decomposition_report, add_decomposition_report_entry,
    add_reference_decontextualization_report,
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
        citation_evidence_mode: str = "independent",
        precision_claim_context: str = "none",
        recall_claim_context: str = "none",
        collection_source_paths=None,
        video_verification_policy: str = "default",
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
            citation_evidence_mode=citation_evidence_mode,
            precision_claim_context=precision_claim_context,
            recall_claim_context=recall_claim_context,
            collection_source_paths=collection_source_paths,
            video_verification_policy=video_verification_policy,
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
    """Return canonical citation IDs independently of local media availability.

    The arguments remain for compatibility with existing callers. Collection
    paths are resolved separately by :func:`build_collection_source_paths`.
    """
    return lambda cid: [normalize_to_chunk_id(cid)]


def build_collection_source_paths(
    occurrences: List[dict], video_dir: str,
) -> Dict[str, str]:
    """Map cited canonical chunk IDs to the local files that actually exist."""
    source_paths: Dict[str, str] = {}
    for occurrence in occurrences:
        for chunk_id in occurrence.get("citations", []):
            if chunk_id in source_paths:
                continue
            paths = resolve_chunk_paths([chunk_id], video_dir, warn=False)
            if paths:
                source_paths[chunk_id] = paths[0]
    return source_paths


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
    decomp_max_tokens: int = 1024,
    decomp_temperature: float = 0.0,
    decomposition_cache: str = None,
    allow_uncached_decompositions: bool = False,
    decontextualize_claims: bool = False,
    dump_decompositions: bool = False,
):
    pred_videos_to_sentences: Dict[str, Dict[str, List[dict]]] = {}
    pred_claims_to_videos: Dict[str, List[dict]] = {}
    dedup_report: Dict[str, dict] = {}
    decomp_report = new_decomposition_report() if dump_decompositions else None

    # The cache fields must ride along: without them this driver decomposes
    # live and CiteF1 would score different claims than InfoF1, which is the
    # exact confound the frozen artifact exists to remove.
    decomp_args = argparse.Namespace(
        decompose_claims=decompose_claims,
        api_base=decomp_api_base,
        api_model=decomp_api_model,
        decomp_concurrency=decomp_concurrency,
        decomp_max_tokens=decomp_max_tokens,
        temperature=decomp_temperature,
        decomposition_cache=decomposition_cache,
        allow_uncached_decompositions=allow_uncached_decompositions,
    )

    for query_id in prediction_json:
        v2s: Dict[str, List[dict]] = {}
        prediction, sentences, claims_per_sentence, citations_per_sentence, pre_decomp = parse_prediction_entry(
            prediction_json[query_id]
        )

        prepared_claims = prepare_prediction_claim_views(
            decomp_args,
            sentences,
            claims_per_sentence,
            prediction,
            "decontextualize" if decontextualize_claims else "none",
            return_audit=decomp_report is not None,
            instance_id=query_id,
            predecomposed_indices=pre_decomp,
        )
        if decomp_report is not None:
            claims_per_sentence, _, decomp_entry = prepared_claims
            add_decomposition_report_entry(decomp_report, decomp_entry)
        else:
            claims_per_sentence, _ = prepared_claims

        resolved_citations_per_sentence: List[List[str]] = []
        for i, sentence in enumerate(sentences):
            sentence_citations = citations_per_sentence[i]

            resolved_cites: List[str] = []
            for cite in sentence_citations:
                for ident in resolve(normalize_to_chunk_id(cite)):
                    if ident not in resolved_cites:
                        resolved_cites.append(ident)
            resolved_citations_per_sentence.append(resolved_cites)

            for ident in resolved_cites:
                v2s.setdefault(ident, []).append({
                    "occurrence_id": f"{query_id}:s{i}",
                    "sentence_index": i,
                    "sentence": sentence,
                })

        occurrences, report = build_claim_occurrences(
            query_id,
            claims_per_sentence,
            resolved_citations_per_sentence,
            deduplicate_claims=deduplicate_claims,
            dedup_scorer=dedup_scorer,
            sentences=sentences,
        )

        if report is not None:
            kept_ids = {occurrence["claim_id"] for occurrence in occurrences}
            per_sentence = []
            for si, sent_claims in enumerate(claims_per_sentence):
                kept = []
                removed = []
                for ci, claim in enumerate(sent_claims):
                    claim_text = claim.get("claim", "") if isinstance(claim, dict) else str(claim)
                    occurrence_id = f"{query_id}:s{si}:c{ci}"
                    (kept if occurrence_id in kept_ids else removed).append(claim_text)
                per_sentence.append({
                    "sentence": sentences[si],
                    "original_claims": sent_claims,
                    "claims_kept": kept,
                    "claims_removed": removed,
                })
            report["per_sentence"] = per_sentence
            dedup_report[query_id] = report

        pred_videos_to_sentences[query_id] = v2s
        pred_claims_to_videos[query_id] = occurrences

    if dump_decompositions:
        return (
            pred_claims_to_videos,
            pred_videos_to_sentences,
            dedup_report,
            decomp_report,
        )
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
    if args.eval_type == "collection" and args.citation_evidence_mode == "joint":
        parser.error("--citation_evidence_mode joint is not supported for collection evaluation")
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
    precision_mode, recall_mode = resolve_claim_context_modes(effective_args)
    validate_scorer_modality(video_verifier, effective_args.modality, effective_args.eval_type,
                             modality_config=modality_config)

    dedup_scorer = None
    if effective_args.deduplicate_claims == "semantic":
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    resolve = make_resolver(effective_args.eval_type, effective_args.video_dir)
    ref_claims_to_videos, ref_videos_to_claims = build_reference_mappings(reference, resolve)
    prediction_mapping_result = build_prediction_mappings(
        prediction_json, resolve,
        deduplicate_claims=effective_args.deduplicate_claims,
        dedup_scorer=dedup_scorer,
        decompose_claims=effective_args.decompose_claims,
        decomp_api_base=effective_args.api_base,
        decomp_api_model=effective_args.api_model,
        decomp_concurrency=effective_args.decomp_concurrency,
        decomp_max_tokens=effective_args.decomp_max_tokens,
        decomp_temperature=effective_args.temperature,
        decomposition_cache=getattr(effective_args, "decomposition_cache", None),
        allow_uncached_decompositions=getattr(
            effective_args, "allow_uncached_decompositions", False
        ),
        decontextualize_claims=precision_mode == "decontextualize",
        dump_decompositions=getattr(effective_args, "dump_decompositions", False),
    )
    if getattr(effective_args, "dump_decompositions", False):
        (
            pred_claims_to_videos,
            pred_videos_to_sentences,
            dedup_report,
            decomp_report,
        ) = prediction_mapping_result
    else:
        pred_claims_to_videos, pred_videos_to_sentences, dedup_report = prediction_mapping_result
        decomp_report = None

    predictions_inputs = {
        "predictions": [], "references": [],
        "pred_claims_to_videos": [], "pred_videos_to_sentences": [],
        "ref_claims_to_videos": [], "ref_videos_to_claims": [],
        "collection_source_paths": [],
        "topics": [],
    }
    effective_claims_to_modalities = {}
    for query_id in prediction_json:
        topic_id = query_to_topic.get(query_id)
        if topic_id is None:
            logger.warning("query %s not in queries.jsonl; skipping.", query_id)
            continue
        ref_key = resolve_reference_key(
            reference, query_id, topic_id, query_to_persona.get(query_id))
        if ref_key is None:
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

        cap = getattr(effective_args, "max_precision_claims", None)
        if cap is not None:
            pred_c2v = pred_claims_to_videos[query_id]
            if len(pred_c2v) > cap:
                order = random.Random(
                    f"mirage-precision-sample:{query_id}").sample(range(len(pred_c2v)), cap)
                order.sort()
                pred_claims_to_videos[query_id] = [pred_c2v[i] for i in order]
            # The reference side is left whole: only cited-claim precision is sampled.

        if effective_args.max_claims is not None:
            pred_c2v = pred_claims_to_videos[query_id]
            pred_claims_to_videos[query_id] = pred_c2v[:effective_args.max_claims]

            ref_keys = list(topic_c2v.keys())[:effective_args.max_claims]
            topic_c2v = {k: topic_c2v[k] for k in ref_keys}
            topic_v2c = {}
            for claim, vids in topic_c2v.items():
                for vid in vids:
                    topic_v2c.setdefault(vid, [])
                    if claim not in topic_v2c[vid]:
                        topic_v2c[vid].append(claim)

        topic_claim_modalities = {
            claim: list(reference[ref_key]["claims_to_modalities"].get(claim, []))
            for claim in topic_c2v
        }
        if recall_mode == "decontextualize" and getattr(effective_args, "decontextualize_reference", True):
            # Recall uses transformed reference claims, while precision keeps
            # the original source->claim evidence proxy. Direction-specific
            # context settings must not change the opposite direction's input.
            transformed_reference = decontextualize_claim_mapping_with_lineage(
                effective_args,
                topic_c2v,
                reference[ref_key]["structured_context"],
                return_audit=decomp_report is not None,
                instance_id=query_id,
            )
            if decomp_report is not None:
                topic_c2v, lineage, reference_decontextualization = transformed_reference
                add_reference_decontextualization_report(
                    decomp_report,
                    query_id,
                    reference_decontextualization,
                )
            else:
                topic_c2v, lineage = transformed_reference
            transformed_modalities = {}
            for transformed_claim, original_claims in lineage.items():
                modalities = transformed_modalities.setdefault(transformed_claim, [])
                for original_claim in original_claims:
                    for modality in topic_claim_modalities.get(original_claim, []):
                        if modality not in modalities:
                            modalities.append(modality)
            topic_claim_modalities = transformed_modalities

        predictions_inputs["topics"].append(query_id)
        predictions_inputs["predictions"].append(prediction)
        predictions_inputs["references"].append(reference[ref_key]["structured_context"])
        predictions_inputs["pred_claims_to_videos"].append(pred_claims_to_videos[query_id])
        predictions_inputs["pred_videos_to_sentences"].append(pred_videos_to_sentences[query_id])
        predictions_inputs["ref_claims_to_videos"].append(topic_c2v)
        predictions_inputs["ref_videos_to_claims"].append(topic_v2c)
        if effective_args.eval_type == "collection":
            predictions_inputs["collection_source_paths"].append(
                build_collection_source_paths(
                    pred_claims_to_videos[query_id], effective_args.video_dir,
                )
            )
        effective_claims_to_modalities[query_id] = topic_claim_modalities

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
        citation_evidence_mode=effective_args.citation_evidence_mode,
        precision_claim_context=precision_mode,
        recall_claim_context=recall_mode,
        video_verification_policy=resolve_video_verification_policy(effective_args),
        collection_source_paths=(
            predictions_inputs["collection_source_paths"]
            if effective_args.eval_type == "collection" else None
        ),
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
        merged_decomp = None
        for mod in COLLECTION_MODALITIES:
            logger.info("=== collection_modality: %s ===", mod)
            scores, verdicts, dedup, decomp = _run_scoring(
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
            if decomp is not None and merged_decomp is None:
                merged_decomp = decomp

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
                "citation_evidence_mode": args.citation_evidence_mode,
                "max_claims": getattr(args, "max_claims", None),
                "max_precision_claims": getattr(args, "max_precision_claims", None),
                **claim_context_output_flags(args),
                **verdict_output_flags(args),
                **video_policy_output_flags(args),
            },
            decomp_report=merged_decomp,
        )
    else:
        scores, verdicts, dedup, decomp = _run_scoring(
            args, prediction_json, reference, query_to_topic,
            modality_config=mc, recall_cache=recall_cache,
        )

        if args.precision_only and args.ref_scores:
            _merge_recall_from_ref(scores, args.ref_scores)

        write_outputs(
            args.output_dir, args.prediction, args.eval_type, args.model_name,
            "cite_f1_scores", scores, verdicts, dedup,
            extra_flags={
                "modality": getattr(args, "modality", None),
                "collection_modality": getattr(args, "collection_modality", None),
                "deduplicate_claims": args.deduplicate_claims,
                "citation_evidence_mode": args.citation_evidence_mode,
                "max_claims": getattr(args, "max_claims", None),
                "max_precision_claims": getattr(args, "max_precision_claims", None),
                **claim_context_output_flags(args),
                **verdict_output_flags(args),
                **video_policy_output_flags(args),
            },
            decomp_report=decomp,
        )


if __name__ == "__main__":
    main()
