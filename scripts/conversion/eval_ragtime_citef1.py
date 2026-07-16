"""Compute CiteF1 precision for RAGTime runs.

CiteF1 precision: for each predicted claim, verify it against the text of
the documents it cites. A claim is "supported" if ANY cited document's text
supports it. This measures citation grounding — does the cited source
actually back up the claim?

Expected correlation: CiteF1 precision ↔ sentence_support_opt/pes

Usage:
    python scripts/eval_ragtime_citef1.py \
        --scorer api --api_base http://localhost:8000/v1 --resume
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

MAX_DOC_CHARS = 6000
MAX_COMBINED_CHARS = 20000


def load_cited_docs(path):
    with open(path) as f:
        return json.load(f)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Compute CiteF1 precision for RAGTime runs")
    parser.add_argument("--preds_dir", type=str, default="data/ragtime/predictions")
    parser.add_argument("--docs_lookup", type=str, default="data/ragtime/cited_docs.json")
    parser.add_argument("--output_dir", type=str, default="outputs/ragtime")
    parser.add_argument("--scorer", type=str, default="api",
                        choices=["api", "clue_api"])
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--api_key", type=str, default="dummy")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    logger.info("Loading cited documents lookup...")
    doc_texts = load_cited_docs(args.docs_lookup)
    logger.info("Loaded %d document texts", len(doc_texts))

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
        out_path = os.path.join(args.output_dir, f"ragtime_citef1_{scorer_tag}_{run_name}.json")

        if args.resume and os.path.exists(out_path):
            logger.info("Skipping %s (output exists)", run_name)
            continue

        logger.info("=== Processing run: %s ===", run_name)

        with open(pred_path) as f:
            prediction = json.load(f)

        results = {}
        for topic_id in sorted(prediction.keys(), key=lambda x: int(x)):
            pred = prediction[topic_id]
            pred_text = pred["prediction"][:8000]
            pred_claims_per_sent = pred.get("claims", [])
            pred_cites_per_sent = pred.get("citations", [])

            all_claims = []
            all_cited_texts = []

            for sent_idx, sent_claims in enumerate(pred_claims_per_sent):
                sent_cites = pred_cites_per_sent[sent_idx] if sent_idx < len(pred_cites_per_sent) else []

                cite_doc_ids = []
                for c in sent_cites:
                    if isinstance(c, dict):
                        did = c.get("doc_id", "")
                    else:
                        did = str(c)
                    if did and did != "no-reference-doc" and did in doc_texts:
                        cite_doc_ids.append(did)

                if not cite_doc_ids:
                    for claim in sent_claims:
                        if isinstance(claim, dict):
                            claim = claim.get("claim", "")
                        all_claims.append(claim)
                        all_cited_texts.append(None)
                    continue

                combined_doc_text = ""
                for did in cite_doc_ids:
                    dt = doc_texts[did][:MAX_DOC_CHARS]
                    combined_doc_text += f"\n\n--- Document {did} ---\n{dt}"
                combined_doc_text = combined_doc_text[:MAX_COMBINED_CHARS]

                for claim in sent_claims:
                    if isinstance(claim, dict):
                        claim = claim.get("claim", "")
                    all_claims.append(claim)
                    all_cited_texts.append(combined_doc_text)

            if not all_claims:
                results[topic_id] = {"citef1_precision": 0.0, "n_claims": 0, "n_with_citations": 0}
                logger.info("  topic %s: no claims", topic_id)
                continue

            n_with_cites = sum(1 for t in all_cited_texts if t is not None)
            supported = 0
            total = len(all_claims)

            claims_with_docs = [(i, all_claims[i], all_cited_texts[i])
                                for i in range(total) if all_cited_texts[i] is not None]

            if claims_with_docs:
                batch_claims = [c for _, c, _ in claims_with_docs]
                batch_docs = [d for _, _, d in claims_with_docs]

                for claim_text, doc_text in zip(batch_claims, batch_docs):
                    try:
                        s = score_claims_reference(
                            [claim_text], claim_text, doc_text,
                            scorer,
                            CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
                            CLAIM_VERIFICATION_TEXT_USER_PROMPT,
                            return_all_judgments=False,
                        )
                        supported += s
                    except Exception as e:
                        logger.warning("  Scoring error (treating as unsupported): %s", str(e)[:120])

            precision = supported / total if total > 0 else 0.0

            results[topic_id] = {
                "citef1_precision": precision,
                "n_claims": total,
                "n_with_citations": n_with_cites,
            }
            logger.info("  topic %s: P=%.3f  (%d/%d claims with citations)",
                        topic_id, precision, n_with_cites, total)

        n = len(results)
        avg_p = sum(r["citef1_precision"] for r in results.values()) / n if n else 0
        results["_macro_avg"] = {"citef1_precision": round(avg_p, 4)}
        logger.info("  MACRO AVG: P=%.4f", avg_p)

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("  Wrote %s", out_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
