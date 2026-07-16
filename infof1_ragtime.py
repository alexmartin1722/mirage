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

from mirage.metrics.infof1 import f1_score
from mirage.prompts import CLAIM_VERIFICATION_TEXT_USER_PROMPT
from mirage.dedup import deduplicate_claims_exact, deduplicate_claims_semantic, create_text_scorer
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
)

import datasets
import evaluate

logger = logging.getLogger(__name__)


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
        prompt=CLAIM_VERIFICATION_TEXT_USER_PROMPT,
        api_config=None,
        unli_config=None,
        return_all_judgments=False,
    ):
        return f1_score(
            predicted_claims=predicted_claims,
            predicted_contexts=predictions,
            reference_claims=reference_claims,
            reference_contexts=references,
            eval_type=eval_type,
            text_scorer=text_scorer,
            video_scorer=text_scorer,
            user_prompt=prompt,
            api_config=api_config,
            unli_config=unli_config,
            return_all_judgments=return_all_judgments,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="InfoF1 — RAGTIME text RAG evaluation. "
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
    parser.add_argument('--output_dir', type=str, default='outputs/ragtime')
    parser.add_argument('--resume', action='store_true',
                        help='Skip prediction files whose output already exists (batch mode)')
    return parse_args_with_config(parser)


def _flatten_claims(claims_per_sentence):
    flat = []
    for sent_claims in claims_per_sentence:
        for c in sent_claims:
            if isinstance(c, dict):
                c = c.get('claim', '')
            flat.append(c)
    return flat


def evaluate_single(prediction_json, reference_json, infof1, args,
                    text_verifier, api_config, unli_config, dedup_scorer):
    predictions_inputs = {
        "predictions": [], "references": [],
        "predicted_claims": [], "reference_claims": [], "topics": [],
    }
    dedup_report = {}

    for instance in prediction_json:
        if instance not in reference_json:
            logger.warning("Instance '%s' not in reference, skipping", instance)
            continue

        predictions_inputs['topics'].append(instance)
        ref = reference_json[instance]

        prediction = prediction_json[instance]['prediction']
        predicted_claims = _flatten_claims(prediction_json[instance].get('claims', []))
        original_claims = list(predicted_claims)

        if args.deduplicate_claims == 'exact':
            predicted_claims = deduplicate_claims_exact(predicted_claims)
        elif args.deduplicate_claims == 'semantic' and dedup_scorer:
            predicted_claims = deduplicate_claims_semantic(predicted_claims, dedup_scorer)

        if args.deduplicate_claims != 'none':
            dedup_report[instance] = build_dedup_report_entry(
                args.deduplicate_claims, original_claims, predicted_claims,
            )

        if getattr(args, 'max_claims', None) is not None:
            predicted_claims = predicted_claims[:args.max_claims]

        reference_claims = ref.get('claims', [])
        if isinstance(reference_claims, dict):
            reference_claims = list(reference_claims.keys())

        predictions_inputs['predictions'].append(prediction)
        predictions_inputs['references'].append(ref['article'])
        predictions_inputs['predicted_claims'].append(predicted_claims)
        predictions_inputs['reference_claims'].append(reference_claims)

    if not predictions_inputs['topics']:
        logger.warning("No matching topics found")
        return {}, None, {}

    scores = infof1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        predicted_claims=predictions_inputs['predicted_claims'],
        reference_claims=predictions_inputs['reference_claims'],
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
        out_tag = f"ragtime_infof1_{run_name}"

        if args.resume and args.preds_dir:
            out_path = os.path.join(args.output_dir, f"{out_tag}.json")
            if os.path.exists(out_path):
                logger.info("Skipping %s (output exists)", run_name)
                continue

        logger.info("=== Evaluating: %s ===", run_name)

        with open(pred_path) as f:
            prediction_json = json.load(f)

        output_scores, claim_verdicts, dedup_report = evaluate_single(
            prediction_json, reference_json, infof1, args,
            text_verifier, api_config, unli_config, dedup_scorer,
        )

        write_outputs(
            args.output_dir, pred_path, "reference", args.model_name,
            "info_f1_scores", output_scores, claim_verdicts, dedup_report,
            extra_flags={"deduplicate_claims": args.deduplicate_claims},
        )


if __name__ == "__main__":
    main()
