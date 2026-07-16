"""Compute CiteF1 recall for RAGTime runs.

CiteF1 recall: for each reference nugget, find the prediction sentences
that cite the nugget's supporting documents, then check if those sentences
cover the nugget content.

This measures: did the system cite the RIGHT sources for the information
it should have covered?

Usage:
    python scripts/eval_ragtime_citef1_recall.py \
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


def load_nuggets(nuggets_dir, topic_ids):
    """Load nuggets with doc-level provenance.

    Returns {topic_id: [(nugget_text, set_of_doc_ids), ...]}
    """
    nuggets = {}
    for tid in topic_ids:
        fpath = os.path.join(nuggets_dir, f"nuggets_{tid}.json")
        if not os.path.exists(fpath):
            continue
        with open(fpath) as f:
            data = json.load(f)

        topic_nuggets = []
        for nugget_q, value in data.items():
            if not isinstance(value, list) or len(value) < 2:
                continue
            if not isinstance(value[1], dict):
                continue
            for answer_text, doc_ids in value[1].items():
                nugget_text = f"{nugget_q} {answer_text}"
                topic_nuggets.append((nugget_text, set(doc_ids)))

        nuggets[tid] = topic_nuggets
    return nuggets


def build_doc_to_sentences(prediction_topic):
    """Build mapping: doc_id -> list of sentence texts that cite it."""
    doc_to_sents = {}
    sentences = prediction_topic.get("sentences", [])
    citations = prediction_topic.get("citations", [])

    for i, sent_cites in enumerate(citations):
        if i >= len(sentences):
            break
        sent_text = sentences[i]
        for c in sent_cites:
            if isinstance(c, dict):
                did = c.get("doc_id", "")
            else:
                did = str(c)
            if did and did != "no-reference-doc":
                if did not in doc_to_sents:
                    doc_to_sents[did] = []
                if sent_text not in doc_to_sents[did]:
                    doc_to_sents[did].append(sent_text)
    return doc_to_sents


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Compute CiteF1 recall for RAGTime runs")
    parser.add_argument("--preds_dir", type=str, default="data/ragtime/predictions")
    parser.add_argument("--nuggets_dir", type=str,
                        help="Directory containing nugget JSON files (required)")
    parser.add_argument("--output_dir", type=str, default="outputs/ragtime")
    parser.add_argument("--scorer", type=str, default="api",
                        choices=["api", "clue_api"])
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--api_key", type=str, default="dummy")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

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

    topic_ids = set()
    for pred_path in pred_files:
        with open(pred_path) as f:
            data = json.load(f)
        topic_ids.update(data.keys())
    topic_ids = sorted(topic_ids, key=int)

    logger.info("Loading nuggets for %d topics...", len(topic_ids))
    nuggets = load_nuggets(args.nuggets_dir, topic_ids)
    logger.info("Loaded nuggets for %d topics", len(nuggets))

    os.makedirs(args.output_dir, exist_ok=True)

    for pred_path in pred_files:
        run_name = os.path.basename(pred_path).replace("ragtime_pred_", "").replace(".json", "")
        scorer_tag = "clue" if args.scorer == "clue_api" else "qwen35"
        out_path = os.path.join(args.output_dir, f"ragtime_citef1r_{scorer_tag}_{run_name}.json")

        if args.resume and os.path.exists(out_path):
            logger.info("Skipping %s (output exists)", run_name)
            continue

        logger.info("=== Processing run: %s ===", run_name)

        with open(pred_path) as f:
            prediction = json.load(f)

        results = {}
        for topic_id in sorted(prediction.keys(), key=lambda x: int(x)):
            if topic_id not in nuggets:
                continue

            pred = prediction[topic_id]
            doc_to_sents = build_doc_to_sentences(pred)
            topic_nuggets = nuggets[topic_id]

            if not topic_nuggets:
                results[topic_id] = {"citef1_recall": 0.0, "n_nuggets": 0}
                continue

            supported = 0
            total = len(topic_nuggets)

            for nugget_text, nugget_doc_ids in topic_nuggets:
                relevant_sents = []
                for did in nugget_doc_ids:
                    for s in doc_to_sents.get(did, []):
                        if s not in relevant_sents:
                            relevant_sents.append(s)

                if not relevant_sents:
                    continue

                context = " ".join(relevant_sents)[:20000]

                try:
                    s = score_claims_reference(
                        [nugget_text], nugget_text, context,
                        scorer,
                        CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
                        CLAIM_VERIFICATION_TEXT_USER_PROMPT,
                        return_all_judgments=False,
                    )
                    supported += s
                except Exception as e:
                    logger.warning("  Scoring error: %s", str(e)[:120])

            recall = supported / total if total > 0 else 0.0
            results[topic_id] = {
                "citef1_recall": recall,
                "n_nuggets": total,
            }
            logger.info("  topic %s: R=%.3f  (%d nuggets)", topic_id, recall, total)

        n = len(results)
        avg_r = sum(r["citef1_recall"] for r in results.values()) / n if n else 0
        results["_macro_avg"] = {"citef1_recall": round(avg_r, 4)}
        logger.info("  MACRO AVG: R=%.4f", avg_r)

        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("  Wrote %s", out_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
