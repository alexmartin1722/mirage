"""CiteF1 driver for RAGTIME (text RAG).

Evaluates citation quality: are predicted claims supported by the documents
they cite? For each claim, the cited document texts are concatenated and used
as the verification context.

Requires ``--docs_lookup`` pointing to a JSON mapping document IDs to their
full text (e.g., ``data/ragtime/cited_docs.json``).

Supports batch mode (``--preds_dir``) and single-file mode (``--prediction``).

Usage (single):
    python citef1_ragtime.py \
        --prediction data/ragtime/ragtime_pred_extractive-rag.json \
        --reference data/ragtime/ragtime_reference.json \
        --docs_lookup data/ragtime/cited_docs.json \
        --model_name api --api_base http://localhost:8000/v1

Usage (batch):
    python citef1_ragtime.py \
        --preds_dir data/ragtime/predictions \
        --reference data/ragtime/ragtime_reference.json \
        --docs_lookup data/ragtime/cited_docs.json \
        --model_name api --api_base http://localhost:8000/v1 --resume
"""

import os
import json
import glob
import argparse
import logging

import datasets
import evaluate

from mirage.metrics.citef1 import f1_score
from mirage.dedup import (
    deduplicate_claim_dict_exact, deduplicate_claim_dict_semantic,
    create_text_scorer,
)
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
)

logger = logging.getLogger(__name__)

MAX_DOC_CHARS = 6000
MAX_COMBINED_CHARS = 20000


class CiteF1(evaluate.Metric):
    def _info(self):
        return evaluate.MetricInfo(
            description="Cite F1 Metric",
            citation="",
            inputs_description="Cite F1 Metrics",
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
        eval_type='reference',
        text_scorer="Qwen/Qwen2.5-7B-Instruct",
        api_config=None,
        unli_config=None,
        return_all_judgments=False,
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
            video_scorer=text_scorer,
            api_config=api_config,
            unli_config=unli_config,
            return_all_judgments=return_all_judgments,
        )


def _load_ref_claims(ref_instance):
    raw = ref_instance.get('claims', {})
    claims_to_sources = {}
    sources_to_claims = {}

    if isinstance(raw, list):
        for claim in raw:
            claims_to_sources[claim] = []
        return claims_to_sources, sources_to_claims

    for claim, meta in raw.items():
        if isinstance(meta, dict):
            sources = meta.get('sources', meta.get('supporting_videos', []))
        elif isinstance(meta, list):
            sources = meta
        else:
            sources = []
        claims_to_sources[claim] = sources
        for src in sources:
            if src not in sources_to_claims:
                sources_to_claims[src] = []
            if claim not in sources_to_claims[src]:
                sources_to_claims[src].append(claim)

    return claims_to_sources, sources_to_claims


def parse_args():
    parser = argparse.ArgumentParser(
        description="CiteF1 — RAGTIME text RAG citation evaluation. "
                    "Supports single-file and batch modes.",
    )
    add_common_args(parser, model_name_default="api")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prediction', type=str,
                       help='Path to a single prediction JSON')
    group.add_argument('--preds_dir', type=str,
                       help='Directory of ragtime_pred_*.json files (batch mode)')
    parser.add_argument('--reference', type=str, required=True,
                        help='Path to the reference JSON')
    parser.add_argument('--docs_lookup', type=str, default='data/ragtime/cited_docs.json',
                        help='JSON mapping document IDs to their full text')
    parser.add_argument('--output_dir', type=str, default='outputs/ragtime')
    parser.add_argument('--resume', action='store_true',
                        help='Skip prediction files whose output already exists (batch mode)')
    return parse_args_with_config(parser)


def evaluate_single(prediction_json, reference_json, doc_texts, citef1, args,
                    text_verifier, api_config, unli_config, dedup_scorer):
    ref_claims_to_sources = {}
    ref_sources_to_claims = {}
    for instance in reference_json:
        c2s, s2c = _load_ref_claims(reference_json[instance])
        ref_claims_to_sources[instance] = c2s
        ref_sources_to_claims[instance] = s2c

    pred_sources_to_sentences = {}
    pred_claims_to_sources = {}
    dedup_report = {}

    for instance in prediction_json:
        if instance not in reference_json:
            logger.warning("Instance '%s' not in reference, skipping", instance)
            continue

        pred_sources_to_sentences[instance] = {}
        pred_claims_to_sources[instance] = {}

        claims = prediction_json[instance].get('claims', [])
        citations = prediction_json[instance].get('citations', [])
        sentences = prediction_json[instance].get('sentences', [])

        all_claim_instances = []
        for i, sentence in enumerate(sentences):
            sent_claims = claims[i] if i < len(claims) else []
            sent_citations = citations[i] if i < len(citations) else []

            valid_citations = []
            for c in sent_citations:
                if isinstance(c, dict):
                    did = c.get('doc_id', '')
                else:
                    did = str(c)
                if did and did != 'no-reference-doc' and did in doc_texts:
                    valid_citations.append(did)

            for citation in valid_citations:
                if citation not in pred_sources_to_sentences[instance]:
                    pred_sources_to_sentences[instance][citation] = []
                pred_sources_to_sentences[instance][citation].append(sentence)

            for claim in sent_claims:
                if isinstance(claim, dict):
                    claim = claim.get('claim', '')
                all_claim_instances.append(claim)
                if claim not in pred_claims_to_sources[instance]:
                    pred_claims_to_sources[instance][claim] = []
                for citation in valid_citations:
                    if citation not in pred_claims_to_sources[instance][claim]:
                        pred_claims_to_sources[instance][claim].append(citation)

        if args.deduplicate_claims == 'semantic' and dedup_scorer:
            pred_claims_to_sources[instance] = deduplicate_claim_dict_semantic(
                pred_claims_to_sources[instance], dedup_scorer
            )
        if args.deduplicate_claims != 'none':
            dedup_report[instance] = build_dedup_report_entry(
                args.deduplicate_claims, all_claim_instances,
                pred_claims_to_sources[instance],
            )

    predictions_inputs = {
        "predictions": [], "references": [],
        "pred_claims_to_videos": [], "pred_videos_to_sentences": [],
        "ref_claims_to_videos": [], "ref_videos_to_claims": [],
        "topics": [],
    }
    for instance in prediction_json:
        if instance not in reference_json:
            continue
        predictions_inputs['predictions'].append(prediction_json[instance]['prediction'])
        predictions_inputs['references'].append(reference_json[instance]['article'])
        predictions_inputs['pred_claims_to_videos'].append(pred_claims_to_sources[instance])
        predictions_inputs['pred_videos_to_sentences'].append(pred_sources_to_sentences[instance])
        predictions_inputs['ref_claims_to_videos'].append(ref_claims_to_sources[instance])
        predictions_inputs['ref_videos_to_claims'].append(ref_sources_to_claims[instance])
        predictions_inputs['topics'].append(instance)

    if not predictions_inputs['topics']:
        logger.warning("No matching topics found")
        return {}, None, {}

    scores = citef1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        pred_claims_to_videos=predictions_inputs['pred_claims_to_videos'],
        pred_videos_to_sentences=predictions_inputs['pred_videos_to_sentences'],
        ref_claims_to_videos=predictions_inputs['ref_claims_to_videos'],
        ref_videos_to_claims=predictions_inputs['ref_videos_to_claims'],
        eval_type="reference",
        text_scorer=text_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    return output_scores, claim_verdicts, dedup_report


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.reference) as f:
        reference_json = json.load(f)

    logger.info("Loading document texts from %s", args.docs_lookup)
    with open(args.docs_lookup) as f:
        doc_texts = json.load(f)
    logger.info("Loaded %d document texts", len(doc_texts))

    text_verifier, _, api_config, unli_config = resolve_model_config(args)

    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    citef1 = CiteF1()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.prediction:
        pred_files = [args.prediction]
    else:
        pred_files = sorted(glob.glob(os.path.join(args.preds_dir, "ragtime_pred_*.json")))
        logger.info("Found %d prediction files in %s", len(pred_files), args.preds_dir)

    for pred_path in pred_files:
        run_name = os.path.basename(pred_path).replace("ragtime_pred_", "").replace(".json", "")
        out_tag = f"ragtime_citef1_{run_name}"

        if args.resume and args.preds_dir:
            out_path = os.path.join(args.output_dir, f"{out_tag}.json")
            if os.path.exists(out_path):
                logger.info("Skipping %s (output exists)", run_name)
                continue

        logger.info("=== Evaluating: %s ===", run_name)

        with open(pred_path) as f:
            prediction_json = json.load(f)

        output_scores, claim_verdicts, dedup_report = evaluate_single(
            prediction_json, reference_json, doc_texts, citef1, args,
            text_verifier, api_config, unli_config, dedup_scorer,
        )

        write_outputs(
            args.output_dir, pred_path, "reference", args.model_name,
            "cite_f1_scores", output_scores, claim_verdicts, dedup_report,
            extra_flags={"deduplicate_claims": args.deduplicate_claims},
        )


if __name__ == "__main__":
    main()
