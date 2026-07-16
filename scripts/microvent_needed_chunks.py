"""Compute the minimal set of video chunks an eval needs and emit per-shard
member lists for selective ``tar`` extraction.

Collection-mode eval only touches chunks that are either (a) cited by the
prediction or (b) listed by the reference topics the prediction targets. The
reference and prediction are both chunk-keyed, so the only catalog lookup is
``chunk_id -> shard_index``; this script writes one ``shard_NNNNNN.members``
file per shard that has needed members, so the bash wrapper can
``tar -x ... -T shard_NNNNNN.members`` instead of unpacking all chunks.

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--prediction", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--manifest_dir", required=True)
    args = ap.parse_args()

    reference = load_reference(args.reference)
    query_to_topic = load_query_to_topic(args.queries)
    prediction = json.load(open(args.prediction))

    needed_chunk_ids = set()
    for query_id in prediction:
        topic_id = query_to_topic.get(query_id)
        if topic_id in reference:
            needed_chunk_ids.update(reference[topic_id]["chunks"])
        _, _, _, citations_per_sentence, _ = parse_prediction_entry(prediction[query_id])
        for cites in citations_per_sentence:
            for cite in cites:
                needed_chunk_ids.add(normalize_to_chunk_id(cite))

    shard_members = {}
    n_chunks = 0
    with open(args.catalog) as f:
        for row in csv.DictReader(f):
            if row["chunk_id"] in needed_chunk_ids:
                shard = int(row["shard_index"])
                shard_members.setdefault(shard, set()).add(f"{row['chunk_id']}.mp4")
                n_chunks += 1

    os.makedirs(args.manifest_dir, exist_ok=True)
    for shard, members in sorted(shard_members.items()):
        path = os.path.join(args.manifest_dir, f"shard_{shard:06d}.members")
        with open(path, "w") as out:
            out.write("\n".join(sorted(members)) + "\n")

    print(
        f"needed chunks={len(needed_chunk_ids)} resolved={n_chunks} "
        f"shards={sorted(shard_members)}"
    )


if __name__ == "__main__":
    main()
