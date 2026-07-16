"""Convert RAGTime data to the MiRAGE generic evaluation format.

Reads:
  - Nuggets directory: per-topic JSON files with reference claims (questions)
    and their answer variants with supporting document IDs
  - Run file: JSONL with system responses (sentences + citations per topic)
  - Topics file: JSONL with topic metadata (title, background, etc.)

Produces:
  - A reference JSON compatible with infof1.py / citef1.py
  - A prediction JSON compatible with infof1.py / citef1.py

The nugget questions become the reference claims. Each sentence in the run
becomes a predicted claim. Citations (document IDs) are treated as sources.

Usage:
    python scripts/convert_ragtime.py \
        --nuggets_dir /path/to/nuggets/ \
        --run /path/to/run_file \
        --topics /path/to/topics.jsonl \
        --output_dir data/ragtime
"""

import json
import os
import argparse
import glob
import logging

logger = logging.getLogger(__name__)


def load_topics(topics_path):
    """Load topic JSONL → {topic_id: topic_dict}."""
    topics = {}
    with open(topics_path) as f:
        for line in f:
            line = line.strip()
            if line:
                t = json.loads(line)
                topics[t["topic_id"]] = t
    return topics


def load_nuggets(nuggets_dir):
    """Load all nugget files → {topic_id: {claim: {"sources": [doc_ids]}}}."""
    nuggets = {}
    for fpath in sorted(glob.glob(os.path.join(nuggets_dir, "nuggets_*.json"))):
        topic_id = os.path.basename(fpath).replace("nuggets_", "").replace(".json", "")
        with open(fpath) as f:
            data = json.load(f)

        claims = {}
        for question, value in data.items():
            all_docs = set()
            if isinstance(value, list) and len(value) >= 2 and isinstance(value[1], dict):
                for answer_variant, doc_ids in value[1].items():
                    if isinstance(doc_ids, list):
                        all_docs.update(doc_ids)
            claims[question] = {"sources": sorted(all_docs)}
        nuggets[topic_id] = claims
    return nuggets


def load_run(run_path):
    """Load a run JSONL → {topic_id: {"responses": [...], "references": [...]}}."""
    entries = {}
    with open(run_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            topic_id = entry["metadata"]["topic_id"]
            entries[topic_id] = entry
    return entries


def build_reference(nuggets, topics):
    """Build MiRAGE reference JSON from nuggets and topics."""
    reference = {}
    for topic_id, claims in nuggets.items():
        topic = topics.get(topic_id, {})
        article_parts = []
        for question in claims:
            answers = []
            # We don't have the actual nugget answer text in the claims dict,
            # so we use the question itself as the reference claim.
            article_parts.append(question)

        reference[topic_id] = {
            "article": " ".join(article_parts),
            "claims": claims,
            "title": topic.get("title", ""),
            "topic_id": topic_id,
        }
    return reference


def build_prediction(run_entries):
    """Build MiRAGE prediction JSON from a run file."""
    prediction = {}
    for topic_id, entry in run_entries.items():
        responses = entry.get("responses", [])
        sentences = [r["text"] for r in responses]
        full_text = " ".join(sentences)
        claims = [[r["text"]] for r in responses]
        citations = [r.get("citations", []) for r in responses]

        prediction[topic_id] = {
            "prediction": full_text,
            "sentences": sentences,
            "claims": claims,
            "citations": citations,
        }
    return prediction


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Convert RAGTime data to MiRAGE format")
    parser.add_argument("--nuggets_dir", type=str, required=True,
                        help="Directory containing nugget JSON files")
    parser.add_argument("--run", type=str, required=True,
                        help="Path to a run file (JSONL)")
    parser.add_argument("--topics", type=str, required=True,
                        help="Path to topics JSONL")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for reference and prediction JSONs")
    args = parser.parse_args()

    topics = load_topics(args.topics)
    logger.info("Loaded %d topics", len(topics))

    nuggets = load_nuggets(args.nuggets_dir)
    logger.info("Loaded nuggets for %d topics", len(nuggets))

    run_entries = load_run(args.run)
    run_name = os.path.basename(args.run)
    logger.info("Loaded run '%s' with %d topic entries", run_name, len(run_entries))

    reference = build_reference(nuggets, topics)
    prediction = build_prediction(run_entries)

    matched = set(prediction.keys()) & set(reference.keys())
    pred_only = set(prediction.keys()) - set(reference.keys())
    ref_only = set(reference.keys()) - set(prediction.keys())
    logger.info("Matched topics: %d, prediction-only: %d, reference-only: %d",
                len(matched), len(pred_only), len(ref_only))
    if pred_only:
        logger.warning("Topics in prediction but not reference: %s", sorted(pred_only))

    os.makedirs(args.output_dir, exist_ok=True)

    ref_path = os.path.join(args.output_dir, "ragtime_reference.json")
    with open(ref_path, "w") as f:
        json.dump(reference, f, indent=2)
    logger.info("Wrote reference to %s (%d topics)", ref_path, len(reference))

    pred_path = os.path.join(args.output_dir, f"ragtime_pred_{run_name}.json")
    with open(pred_path, "w") as f:
        json.dump(prediction, f, indent=2)
    logger.info("Wrote prediction to %s (%d topics)", pred_path, len(prediction))

    for tid in sorted(matched, key=lambda x: int(x)):
        n_ref = len(reference[tid]["claims"])
        n_pred = len(prediction[tid]["sentences"])
        print(f"  topic {tid}: {reference[tid]['title'][:50]:50s}  "
              f"ref_claims={n_ref:3d}  pred_sentences={n_pred:3d}")


if __name__ == "__main__":
    main()
