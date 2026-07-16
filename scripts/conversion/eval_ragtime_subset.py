"""Run InfoF1 (precision + recall) on all RAGTime runs.

CiteF1 is not applicable because RAGTIME nuggets lack source-level provenance
(all doc IDs are "no-reference-doc"). Instead we compute full InfoF1:

  - InfoF1 recall  ↔ nugget_mentioned / nugget_coverage (information coverage)
  - InfoF1 precision ↔ sentence_support (claim accuracy / groundedness)

Uses a vLLM server.

Usage:
    python scripts/eval_ragtime_subset.py --resume
"""

import json
import os
import sys
import glob
import argparse
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mirage.models import create_scorer
from mirage.scoring_functions import score_claims_reference
from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_TEXT_USER_PROMPT,
)

logger = logging.getLogger(__name__)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Compute InfoF1 (precision + recall) for RAGTime runs")
    parser.add_argument("--preds_dir", type=str, default="data/ragtime/predictions")
    parser.add_argument("--reference", type=str, default="data/ragtime/ragtime_reference.json")
    parser.add_argument("--output_dir", type=str, default="outputs/ragtime")
    parser.add_argument("--scorer", type=str, default="api",
                        choices=["api", "clue_api"],
                        help="Scorer type: 'api' for vLLM, 'clue_api' for CLUE server")
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_model", type=str, default=None)
    parser.add_argument("--api_key", type=str, default="dummy")
    parser.add_argument("--resume", action="store_true",
                        help="Skip runs that already have output files")
    args = parser.parse_args()

    with open(args.reference) as f:
        reference = json.load(f)

    if args.scorer == "clue_api":
        scorer = create_scorer("CLUE_API", api_config={"api_base": args.api_base})
    else:
        api_config = {
            "api_base": args.api_base,
            "api_model": args.api_model,
            "api_key": args.api_key,
            "temperature": 0.0,
            "max_tokens": 10,
            "enable_thinking": False,
            "fps": 1.0,
        }
        scorer = create_scorer("API", api_config=api_config)

    pred_files = sorted(glob.glob(os.path.join(args.preds_dir, "ragtime_pred_*.json")))
    logger.info("Found %d prediction files", len(pred_files))
    os.makedirs(args.output_dir, exist_ok=True)

    for pred_path in pred_files:
        run_name = os.path.basename(pred_path).replace("ragtime_pred_", "").replace(".json", "")
        scorer_tag = "clue" if args.scorer == "clue_api" else "qwen35"
        out_path = os.path.join(args.output_dir, f"ragtime_infof1_{scorer_tag}_{run_name}.json")

        if args.resume and os.path.exists(out_path):
            logger.info("Skipping %s (output exists)", run_name)
            continue

        logger.info("=== Processing run: %s ===", run_name)

        with open(pred_path) as f:
            prediction = json.load(f)

        results = {}
        for topic_id in sorted(prediction.keys(), key=lambda x: int(x)):
            if topic_id not in reference:
                continue

            ref = reference[topic_id]
            pred = prediction[topic_id]

            ref_claims = list(ref.get('claims', {}).keys()) if isinstance(ref.get('claims'), dict) else ref.get('claims', [])
            ref_text = ref.get("article", "")
            pred_text = pred["prediction"]

            pred_claims = []
            for sent_claims in pred.get("claims", []):
                for c in sent_claims:
                    if isinstance(c, dict):
                        c = c.get('claim', '')
                    pred_claims.append(c)

            # Recall: are reference claims covered by the prediction?
            recall = score_claims_reference(
                ref_claims, ref_text, pred_text,
                scorer,
                CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
                CLAIM_VERIFICATION_TEXT_USER_PROMPT,
                return_all_judgments=False,
            )

            # Precision: are predicted claims supported by the reference text?
            precision = score_claims_reference(
                pred_claims, pred_text, ref_text,
                scorer,
                CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
                CLAIM_VERIFICATION_TEXT_USER_PROMPT,
                return_all_judgments=False,
            )

            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

            results[topic_id] = {
                "infof1_precision": precision,
                "infof1_recall": recall,
                "infof1_f1": f1,
            }
            logger.info("  topic %s: P=%.3f  R=%.3f  F1=%.3f",
                        topic_id, precision, recall, f1)

        n = len(results)
        avg_p = sum(r["infof1_precision"] for r in results.values()) / n if n else 0
        avg_r = sum(r["infof1_recall"] for r in results.values()) / n if n else 0
        avg_f1 = sum(r["infof1_f1"] for r in results.values()) / n if n else 0
        results["_macro_avg"] = {
            "infof1_precision": round(avg_p, 4),
            "infof1_recall": round(avg_r, 4),
            "infof1_f1": round(avg_f1, 4),
        }
        logger.info("  MACRO AVG: P=%.4f  R=%.4f  F1=%.4f", avg_p, avg_r, avg_f1)

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("  Wrote %s", out_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
