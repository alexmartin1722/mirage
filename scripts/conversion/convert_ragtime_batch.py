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

NO_REFERENCE_DOC = "no-reference-doc"


def get_evaluated_topics(nuggets_dir, topic_selection="odd"):
    """Return annotated topic IDs selected by an explicit parity policy."""
    evaluated_topics = set()
    for fpath in glob.glob(os.path.join(nuggets_dir, "nuggets_*.json")):
        tid = os.path.basename(fpath).replace("nuggets_", "").replace(".json", "")
        if topic_selection == "all":
            evaluated_topics.add(tid)
        elif int(tid) % 2 == (1 if topic_selection == "odd" else 0):
            evaluated_topics.add(tid)
    return evaluated_topics


def get_scored_runs(scores_dir):
    """Return the set of run names that have human score files."""
    runs = set()
    for fpath in glob.glob(os.path.join(scores_dir, "*.scores.tsv")):
        name = os.path.basename(fpath).replace(".scores.tsv", "")
        runs.add(name)
    return runs


def _ordered_unique_sources(values):
    result = []
    for value in values if isinstance(values, list) else []:
        value = str(value)
        if value and value != NO_REFERENCE_DOC and value not in result:
            result.append(value)
    return result


def _parse_nugget(question, value):
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(f"Malformed nugget for {question!r}: expected [operator, answers]")
    operator, raw_answers = value[0], value[1]
    if not isinstance(operator, str) or operator.upper() not in {"OR", "AND"}:
        raise ValueError(f"Malformed nugget for {question!r}: invalid operator {operator!r}")
    if not isinstance(raw_answers, dict) or not raw_answers:
        raise ValueError(f"Malformed nugget for {question!r}: answers must be a non-empty object")
    answers = []
    unattributed_sources = []
    for answer, doc_ids in raw_answers.items():
        sources = _ordered_unique_sources(doc_ids)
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
        answers.append({"answer": str(answer).strip(), "sources": sources})
    if not answers:
        raise ValueError(
            f"Malformed nugget for {question!r}: no non-empty accepted answers"
        )
    nugget = {
        "operator": operator.upper(),
        "answers": answers,
    }
    if unattributed_sources:
        nugget["unattributed_sources"] = unattributed_sources
    return nugget


def _format_nugget_proxy(question, nugget):
    answers = "\n".join(f"- {item['answer']}" for item in nugget["answers"])
    return f"Question: {question}\nAccepted answers ({nugget['operator']}):\n{answers}"


def load_nuggets(nuggets_dir, evaluated):
    """Load official grouped nuggets without flattening answer variants."""
    nuggets = {}
    for fpath in sorted(glob.glob(os.path.join(nuggets_dir, "nuggets_*.json"))):
        topic_id = os.path.basename(fpath).replace("nuggets_", "").replace(".json", "")
        if topic_id not in evaluated:
            continue
        with open(fpath) as f:
            data = json.load(f)

        claims = {
            question: _parse_nugget(question, value)
            for question, value in data.items()
        }
        nuggets[topic_id] = claims
    return nuggets


def build_reference(nuggets):
    """Build MiRAGE reference JSON from nuggets."""
    reference = {}
    for topic_id, claims in nuggets.items():
        article_parts = [
            _format_nugget_proxy(question, nugget)
            for question, nugget in claims.items()
        ]
        reference[topic_id] = {
            "article": "\n\n".join(article_parts),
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
                "documents": _ordered_unique_sources(entry.get("references", [])),
            }
    return prediction


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Batch-convert RAGTime runs to MiRAGE format")
    parser.add_argument("--nuggets_dir", type=str, required=True)
    parser.add_argument("--runs_dir", type=str, required=True)
    parser.add_argument(
        "--scores_dir", type=str,
        help="Optional score directory; when supplied, convert only scored runs",
    )
    parser.add_argument("--output_dir", type=str, default="data/ragtime")
    parser.add_argument(
        "--topic_selection", choices=["all", "odd", "even"], default="odd",
        help="Topic parity to convert (official judged 2025 subset: odd)",
    )
    args = parser.parse_args()

    evaluated_topics = get_evaluated_topics(args.nuggets_dir, args.topic_selection)
    logger.info("Found %d %s topic(s)", len(evaluated_topics), args.topic_selection)

    nuggets = load_nuggets(args.nuggets_dir, evaluated_topics)
    logger.info("Loaded nuggets for %d topics", len(nuggets))

    available_runs = set(os.listdir(args.runs_dir))
    if args.scores_dir:
        scored_runs = get_scored_runs(args.scores_dir)
        logger.info("Found %d runs with human scores", len(scored_runs))
        convertible = scored_runs & available_runs
        logger.info("Runs with both scores and run files: %d", len(convertible))
    else:
        convertible = available_runs
        logger.info("No score filter supplied; converting %d available runs", len(convertible))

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
