"""Convert RAGTime data to the MiRAGE generic evaluation format.

Reads:
  - Nuggets directory: per-topic JSON files with grouped question/answer
    nuggets and answer-specific supporting document IDs
  - Run file: JSONL with system responses (sentences + citations per topic)
  - Topics file: JSONL with topic metadata (title, background, etc.)

Produces:
  - A reference JSON compatible with infof1.py / citef1.py
  - A prediction JSON compatible with infof1.py / citef1.py

Each top-level nugget remains one grouped reference item.  Its accepted answer
variants and the document IDs supporting each particular answer are retained;
flattening answer variants would change the official RAGTIME denominator.
Each sentence in the run becomes a predicted claim. Citations (document IDs)
are treated as sources, and the run-level ``references`` list is retained as
the system-retrieved document set for optional faithfulness analysis.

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

NO_REFERENCE_DOC = "no-reference-doc"


def _ordered_unique_strings(values):
    result = []
    for value in values if isinstance(values, list) else []:
        value = str(value)
        if value and value != NO_REFERENCE_DOC and value not in result:
            result.append(value)
    return result


def parse_nugget(question, value):
    """Convert one official RAGTIME nugget without losing group semantics."""
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"Malformed nugget for {question!r}: expected [operator, answers]")
    operator, raw_answers = value[0], value[1]
    if not isinstance(operator, str) or operator.upper() not in {"OR", "AND"}:
        raise ValueError(f"Malformed nugget for {question!r}: invalid operator {operator!r}")
    if not isinstance(raw_answers, dict) or not raw_answers:
        raise ValueError(f"Malformed nugget for {question!r}: answers must be a non-empty object")

    answers = []
    unattributed_sources = []
    for answer, source_ids in raw_answers.items():
        sources = _ordered_unique_strings(source_ids)
        if not str(answer).strip():
            logger.warning(
                "Nugget %r has a blank answer key; excluding it from scoring "
                "and retaining its %d document(s) as unattributed gold "
                "collection sources",
                question, len(sources),
            )
            for source in sources:
                if source not in unattributed_sources:
                    unattributed_sources.append(source)
            continue
        answers.append({
            "answer": str(answer).strip(),
            "sources": sources,
        })
    if not answers:
        raise ValueError(
            f"Malformed nugget for {question!r}: no non-empty accepted answers"
        )
    nugget = {"operator": operator.upper(), "answers": answers}
    if unattributed_sources:
        nugget["unattributed_sources"] = unattributed_sources
    return nugget


def format_nugget_proxy(question, nugget):
    """Render a grouped nugget as a textual reference proxy for precision."""
    answer_lines = "\n".join(
        f"- {answer['answer']}" for answer in nugget["answers"]
    )
    return (
        f"Question: {question}\n"
        f"Accepted answers ({nugget['operator']}):\n{answer_lines}"
    )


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


def load_nuggets(nuggets_dir, topic_selection="all"):
    """Load grouped nuggets, optionally selecting odd/even topic IDs."""
    nuggets = {}
    for fpath in sorted(glob.glob(os.path.join(nuggets_dir, "nuggets_*.json"))):
        topic_id = os.path.basename(fpath).replace("nuggets_", "").replace(".json", "")
        if topic_selection != "all" and int(topic_id) % 2 != (1 if topic_selection == "odd" else 0):
            continue
        with open(fpath) as f:
            data = json.load(f)

        claims = {}
        for question, value in data.items():
            claims[question] = parse_nugget(question, value)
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
        article_parts = [
            format_nugget_proxy(question, nugget)
            for question, nugget in claims.items()
        ]

        reference[topic_id] = {
            "article": "\n\n".join(article_parts),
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
        citations = []
        for response in responses:
            raw = response.get("citations", [])
            citations.append(list(raw.keys()) if isinstance(raw, dict) else raw)

        prediction[topic_id] = {
            "prediction": full_text,
            "sentences": sentences,
            "claims": claims,
            "citations": citations,
            "documents": _ordered_unique_strings(entry.get("references", [])),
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
    parser.add_argument(
        "--topic_selection", choices=["all", "odd", "even"], default="all",
        help="Select a topic parity explicitly (the official judged 2025 subset uses odd)",
    )
    args = parser.parse_args()

    topics = load_topics(args.topics)
    logger.info("Loaded %d topics", len(topics))

    nuggets = load_nuggets(args.nuggets_dir, args.topic_selection)
    logger.info("Loaded nuggets for %d topics", len(nuggets))

    run_entries = load_run(args.run)
    run_name = os.path.splitext(os.path.basename(args.run))[0]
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
