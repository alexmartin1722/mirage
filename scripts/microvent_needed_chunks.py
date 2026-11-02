"""Compute the minimal set of video chunks an eval needs and emit per-shard
member lists for selective ``tar`` extraction.

Collection-mode eval only touches chunks that are either (a) cited by the
prediction or (b) listed by the reference claim set the prediction targets.
References may be keyed by topic ID or, for query-scoped references, query ID.
The reference and prediction are both chunk-keyed, so the only catalog lookup
is ``chunk_id -> shard_index``; this script writes one
``shard_NNNNNN.members`` file per shard that has needed members, so the bash
wrapper can ``tar -x ... -T shard_NNNNNN.members`` instead of unpacking all
chunks.

Every gold chunk must resolve through the catalog.  A missing submitted
citation can remain unavailable and score unsupported, but silently dropping
gold evidence would change the collection being evaluated, so it is fatal.

Usage:
    python scripts/microvent_needed_chunks.py \
        --reference reference.json --queries queries.jsonl \
        --prediction pred.json --catalog catalog.csv \
        --manifest_dir $TMPDIR/manifest
"""

import os
import sys
import csv
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from microvent import load_reference, load_query_to_topic, parse_prediction_entry


def normalize_to_chunk_id(citation: str) -> str:
    name = citation
    if name.startswith("file://"):
        name = name[len("file://"):]
    name = os.path.basename(name)
    if name.endswith(".mp4"):
        name = name[:-len(".mp4")]
    return name


def collect_needed_chunk_ids(prediction, reference, query_to_topic):
    """Return ``(all_needed, gold, cited)`` chunk-ID sets for *prediction*.

    A reference entry is looked up by topic ID first and then by query ID, so
    query-scoped claim sets resolve too.  Keying by query ID is what stops
    extraction from silently omitting gold chunks when a query-scoped
    reference splits one topic across several claim sets.
    """
    gold_chunk_ids = set()
    cited_chunk_ids = set()
    for query_id in prediction:
        topic_id = query_to_topic.get(query_id)
        entry = reference.get(topic_id) if topic_id is not None else None
        if entry is None:
            entry = reference.get(query_id)
        if entry is not None:
            gold_chunk_ids.update(entry["chunks"])
        _, _, _, citations_per_sentence, _ = parse_prediction_entry(prediction[query_id])
        for cites in citations_per_sentence:
            for cite in cites:
                cited_chunk_ids.add(normalize_to_chunk_id(cite))
    return gold_chunk_ids | cited_chunk_ids, gold_chunk_ids, cited_chunk_ids


def catalog_shard_members(catalog_path, needed_chunk_ids):
    """Resolve needed chunk IDs to per-shard tar member names."""
    shard_members = {}
    resolved_chunk_ids = set()
    with open(catalog_path) as f:
        for row in csv.DictReader(f):
            chunk_id = row["chunk_id"]
            if chunk_id in needed_chunk_ids and chunk_id not in resolved_chunk_ids:
                shard = int(row["shard_index"])
                shard_members.setdefault(shard, set()).add(f"{chunk_id}.mp4")
                resolved_chunk_ids.add(chunk_id)
    return shard_members, resolved_chunk_ids, sorted(shard_members)


def validate_gold_coverage(gold_chunk_ids, resolved_chunk_ids):
    """Raise when selective extraction would omit any required gold chunk."""
    missing = sorted(gold_chunk_ids - resolved_chunk_ids)
    if missing:
        raise SystemExit(
            f"ERROR: catalog is missing {len(missing)} required gold chunk(s): "
            + ", ".join(missing)
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--prediction", required=True, nargs="+",
                    help="One or more prediction files; their citations are unioned.")
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--manifest_dir", required=True)
    args = ap.parse_args()

    reference = load_reference(args.reference)
    query_to_topic = load_query_to_topic(args.queries)

    needed_chunk_ids = set()
    gold_chunk_ids = set()
    cited_chunk_ids = set()
    for prediction_path in args.prediction:
        with open(prediction_path) as f:
            prediction = json.load(f)
        needed, gold, cited = collect_needed_chunk_ids(
            prediction, reference, query_to_topic,
        )
        needed_chunk_ids |= needed
        gold_chunk_ids |= gold
        cited_chunk_ids |= cited

    shard_members, resolved_chunk_ids, shards = catalog_shard_members(
        args.catalog, needed_chunk_ids,
    )
    validate_gold_coverage(gold_chunk_ids, resolved_chunk_ids)

    missing_cited = sorted(cited_chunk_ids - resolved_chunk_ids)
    if missing_cited:
        print(
            f"Warning: catalog is missing {len(missing_cited)} cited chunk(s); "
            "they will remain unavailable and score unsupported: "
            + ", ".join(missing_cited)
        )

    os.makedirs(args.manifest_dir, exist_ok=True)
    for shard, members in sorted(shard_members.items()):
        path = os.path.join(args.manifest_dir, f"shard_{shard:06d}.members")
        with open(path, "w") as out:
            out.write("\n".join(sorted(members)) + "\n")

    print(
        f"needed chunks={len(needed_chunk_ids)} resolved={len(resolved_chunk_ids)} "
        f"shards={shards}"
    )


if __name__ == "__main__":
    main()
