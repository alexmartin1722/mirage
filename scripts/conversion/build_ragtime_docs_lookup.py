"""Build a compact RAGTIME document lookup from the full JSONL collection.

The official RAGTIME collection is large, while MiRAGE only needs documents
that either attest an official nugget answer or occur in evaluated runs.  This
utility streams one or more collection JSONL files and writes a compact
``{document_id: text}`` JSON lookup without loading the corpus into memory.

Example:

    python scripts/conversion/build_ragtime_docs_lookup.py \
        --reference data/ragtime/ragtime_reference.json \
        --preds_dir data/ragtime/predictions \
        --corpus /path/to/mlirtrans-docs-even-date.jsonl \
        --existing_lookup data/ragtime/cited_docs.json \
        --output data/ragtime/cited_docs.json
"""

import argparse
import glob
import json
import logging
import os
import tempfile


logger = logging.getLogger(__name__)
NO_REFERENCE_DOC = "no-reference-doc"


def _valid_source_id(value):
    return isinstance(value, str) and value and value != NO_REFERENCE_DOC


def reference_source_ids(reference):
    """Return answer-specific source IDs from canonical or legacy references."""
    source_ids = set()
    for topic in reference.values():
        raw_claims = topic.get("claims", {})
        if not isinstance(raw_claims, dict):
            continue
        for meta in raw_claims.values():
            if not isinstance(meta, dict):
                continue
            answers = meta.get("answers")
            if isinstance(answers, list):
                for answer in answers:
                    if not isinstance(answer, dict):
                        continue
                    source_ids.update(
                        source for source in answer.get("sources", [])
                        if _valid_source_id(source)
                    )
            elif isinstance(answers, dict):
                for sources in answers.values():
                    source_ids.update(
                        source for source in sources
                        if _valid_source_id(source)
                    )
            source_ids.update(
                source for source in meta.get("sources", [])
                if _valid_source_id(source)
            )
            source_ids.update(
                source for source in meta.get("unattributed_sources", [])
                if _valid_source_id(source)
            )
    return source_ids


def prediction_source_ids(prediction):
    """Return cited and run-level document IDs from one converted run."""
    source_ids = set()
    for topic in prediction.values():
        for citations in topic.get("citations", []):
            if isinstance(citations, dict):
                citations = citations.keys()
            if not isinstance(citations, (list, tuple, set, dict)):
                continue
            source_ids.update(source for source in citations if _valid_source_id(source))
        source_ids.update(
            source for source in topic.get("documents", [])
            if _valid_source_id(source)
        )
    return source_ids


def load_existing_lookup(path):
    if not path:
        return {}
    with open(path) as stream:
        lookup = json.load(stream)
    if not isinstance(lookup, dict):
        raise ValueError(f"Existing lookup {path!r} must be a JSON object")
    return {
        str(source): text if isinstance(text, str) else text.get("text", "")
        for source, text in lookup.items()
        if isinstance(text, str) or isinstance(text, dict)
    }


def collect_from_corpora(corpus_paths, needed_ids, lookup):
    remaining = set(needed_ids) - set(lookup)
    corpus_missing_records = set()
    for corpus_path in corpus_paths:
        if not remaining:
            break
        logger.info("Scanning %s for %d remaining document(s)", corpus_path, len(remaining))
        with open(corpus_path) as stream:
            for line_number, line in enumerate(stream, start=1):
                if not remaining:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("Couldn't find docid ") and " in translation" in stripped:
                    source_id = stripped[len("Couldn't find docid "):].split(
                        " in translation", 1,
                    )[0]
                    corpus_missing_records.add(source_id)
                    continue
                try:
                    document = json.loads(stripped)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON in {corpus_path}:{line_number}: {error}"
                    ) from error
                source_id = document.get("id")
                if source_id not in remaining:
                    continue
                text = document.get("text")
                if not isinstance(text, str):
                    logger.warning("Document %s has no string text; leaving unresolved", source_id)
                    continue
                lookup[source_id] = text
                remaining.remove(source_id)
                if len(lookup) % 250 == 0:
                    logger.info("Resolved %d requested document(s)", len(needed_ids) - len(remaining))
    if corpus_missing_records:
        requested_missing = corpus_missing_records & remaining
        logger.warning(
            "Corpus contained %d explicit missing-translation record(s); %d were requested",
            len(corpus_missing_records), len(requested_missing),
        )
    return remaining


def write_lookup_atomic(path, lookup):
    output_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(output_dir, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output_dir,
        prefix=".ragtime_docs_", suffix=".json", delete=False,
    )
    temporary_path = handle.name
    try:
        with handle:
            json.dump(lookup, handle, ensure_ascii=False, separators=(",", ":"))
            handle.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True,
                        help="Canonical RAGTIME reference JSON")
    parser.add_argument("--prediction", action="append", default=[],
                        help="Converted prediction JSON (repeatable)")
    parser.add_argument("--preds_dir",
                        help="Directory containing ragtime_pred_*.json files")
    parser.add_argument("--corpus", action="append", required=True,
                        help="Full collection JSONL path (repeatable)")
    parser.add_argument("--existing_lookup",
                        help="Optional compact JSON lookup to retain and extend")
    parser.add_argument("--output", required=True,
                        help="Output compact {document_id: text} JSON")
    parser.add_argument("--allow_missing", action="store_true",
                        help="Write the lookup even if requested IDs are unresolved")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    with open(args.reference) as stream:
        reference = json.load(stream)
    gold_ids = reference_source_ids(reference)
    needed_ids = set(gold_ids)
    logger.info("Reference requests %d unique gold document(s)", len(gold_ids))

    prediction_paths = list(args.prediction)
    if args.preds_dir:
        prediction_paths.extend(sorted(glob.glob(
            os.path.join(args.preds_dir, "ragtime_pred_*.json")
        )))
    for prediction_path in dict.fromkeys(prediction_paths):
        with open(prediction_path) as stream:
            needed_ids.update(prediction_source_ids(json.load(stream)))
    logger.info("Need %d unique document(s) after adding run evidence", len(needed_ids))

    lookup = load_existing_lookup(args.existing_lookup)
    remaining = collect_from_corpora(args.corpus, needed_ids, lookup)
    missing_gold = remaining & gold_ids
    missing_run = remaining - gold_ids
    if missing_gold and not args.allow_missing:
        sample = ", ".join(sorted(missing_gold)[:10])
        raise RuntimeError(
            f"Could not resolve {len(missing_gold)} gold document(s); examples: {sample}. "
            "Pass --allow_missing only for a deliberately incomplete diagnostic lookup."
        )
    if missing_gold:
        logger.warning(
            "Writing an incomplete lookup with %d unresolved gold ID(s)",
            len(missing_gold),
        )
    if missing_run:
        sample = ", ".join(sorted(missing_run)[:10])
        logger.warning(
            "%d submitted citation/run document ID(s) were not in the corpus and "
            "will remain unavailable during evaluation; examples: %s",
            len(missing_run), sample,
        )

    write_lookup_atomic(args.output, lookup)
    logger.info("Wrote %d document(s) to %s", len(lookup), args.output)


if __name__ == "__main__":
    main()
