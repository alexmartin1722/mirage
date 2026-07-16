"""Batch-convert all scored RAGTime runs to MiRAGE format.

Reads:
  - Nuggets directory: per-topic JSON files with reference nuggets
  - Runs directory: JSONL files (one per system run)
  - Scores directory: .scores.tsv files (to identify which runs have human evals)

Produces:
  - One reference JSON (shared across all runs)
  - One prediction JSON per run

Only includes odd-numbered topics (the ones with human annotations).

Usage:
    python scripts/conversion/convert_ragtime_batch.py \
        --nuggets_dir /path/to/nuggets \
        --runs_dir /path/to/ragtime-runs \
        --scores_dir /path/to/human-scores \
        --output_dir data/ragtime
"""

import json
import os
import argparse
import glob
import logging

logger = logging.getLogger(__name__)

EVALUATED_TOPICS = None


def get_evaluated_topics(nuggets_dir):
    """Return the set of odd-numbered topic IDs that have nugget annotations."""
    global EVALUATED_TOPICS
    if EVALUATED_TOPICS is not None:
        return EVALUATED_TOPICS
    EVALUATED_TOPICS = set()
    for fpath in glob.glob(os.path.join(nuggets_dir, "nuggets_*.json")):
        tid = os.path.basename(fpath).replace("nuggets_", "").replace(".json", "")
        if int(tid) % 2 == 1:
            EVALUATED_TOPICS.add(tid)
    return EVALUATED_TOPICS


def get_scored_runs(scores_dir):
    """Return the set of run names that have human score files."""
    runs = set()
    for fpath in glob.glob(os.path.join(scores_dir, "*.scores.tsv")):
        name = os.path.basename(fpath).replace(".scores.tsv", "")
        runs.add(name)
    return runs


def load_nuggets(nuggets_dir):
    """Load nuggets for evaluated (odd) topics -> {topic_id: {claim: {"sources": [doc_ids]}}}."""
    evaluated = get_evaluated_topics(nuggets_dir)
    nuggets = {}
    for fpath in sorted(glob.glob(os.path.join(nuggets_dir, "nuggets_*.json"))):
        topic_id = os.path.basename(fpath).replace("nuggets_", "").replace(".json", "")
        if topic_id not in evaluated:
            continue
        with open(fpath) as f:
            data = json.load(f)

        claims = {}
        for question, value in data.items():
            all_docs = set()
            if isinstance(value, list) and len(value) >= 2 and isinstance(value[1], dict):
                for answer_variant, doc_ids in value[1].items():
                    if isinstance(doc_ids, list):
                        all_docs.update(d for d in doc_ids if d != "no-reference-doc")
            claims[question] = {"sources": sorted(all_docs)}
        nuggets[topic_id] = claims
    return nuggets


def build_reference(nuggets):
    """Build MiRAGE reference JSON from nuggets."""
    reference = {}
    for topic_id, claims in nuggets.items():
        article_parts = list(claims.keys())
        reference[topic_id] = {
            "article": " ".join(article_parts),
            "claims": claims,
            "topic_id": topic_id,
        }
    return reference


def load_and_convert_run(run_path, evaluated_topics):
    """Load a run JSONL and convert to MiRAGE prediction format.

    Only includes topics in evaluated_topics.
    """
    prediction = {}
    with open(run_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            topic_id = entry["metadata"]["topic_id"]
            if topic_id not in evaluated_topics:
                continue

            responses = entry.get("responses", [])
            sentences = [r["text"] for r in responses]
            full_text = " ".join(sentences)
            claims = [[r["text"]] for r in responses]

            raw_citations = []
            for r in responses:
                cites = r.get("citations", [])
                if isinstance(cites, dict):
                    raw_citations.append(list(cites.keys()))
                elif isinstance(cites, list):
                    raw_citations.append(cites)
                else:
                    raw_citations.append([])

            prediction[topic_id] = {
                "prediction": full_text,
                "sentences": sentences,
                "claims": claims,
                "citations": raw_citations,
            }
    return prediction


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Batch-convert RAGTime runs to MiRAGE format")
    parser.add_argument("--nuggets_dir", type=str, required=True)
    parser.add_argument("--runs_dir", type=str, required=True)
    parser.add_argument("--scores_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="data/ragtime")
    args = parser.parse_args()

    evaluated_topics = get_evaluated_topics(args.nuggets_dir)
    logger.info("Found %d evaluated (odd) topics", len(evaluated_topics))

    nuggets = load_nuggets(args.nuggets_dir)
    logger.info("Loaded nuggets for %d topics", len(nuggets))

    scored_runs = get_scored_runs(args.scores_dir)
    logger.info("Found %d runs with human scores", len(scored_runs))

    available_runs = set(os.listdir(args.runs_dir))
    convertible = scored_runs & available_runs
    logger.info("Runs with both scores and run files: %d", len(convertible))

    reference = build_reference(nuggets)
    os.makedirs(args.output_dir, exist_ok=True)

    ref_path = os.path.join(args.output_dir, "ragtime_reference.json")
    with open(ref_path, "w") as f:
        json.dump(reference, f, indent=2)
    logger.info("Wrote reference to %s (%d topics)", ref_path, len(reference))

    preds_dir = os.path.join(args.output_dir, "predictions")
    os.makedirs(preds_dir, exist_ok=True)

    for run_name in sorted(convertible):
        run_path = os.path.join(args.runs_dir, run_name)
        prediction = load_and_convert_run(run_path, evaluated_topics)
        matched = set(prediction.keys()) & set(reference.keys())

        pred_path = os.path.join(preds_dir, f"ragtime_pred_{run_name}.json")
        with open(pred_path, "w") as f:
            json.dump(prediction, f, indent=2)
        logger.info("  %s: %d topics -> %s", run_name, len(matched), pred_path)

    logger.info("Done. Converted %d runs.", len(convertible))


if __name__ == "__main__":
    main()
