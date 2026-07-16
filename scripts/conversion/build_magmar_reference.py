"""Build MAGMaR reference JSON from notes, queries, and video mapping.

Reads:
  - Notes: per-topic JSONs mapping video_id -> [claims]
  - Queries: JSONL with query metadata
  - Video mapping: topic -> [video_ids]

Produces a reference JSON keyed by query_id, compatible with the MiRAGE
evaluation framework.
"""

import json
import os
import argparse


NOTES_TO_QUERY_TOPIC = {
    "2025_Alaskan_Typhoon": "2025-Alaska-typhoon",
    "2025_Canadian_Federal_Election": "2025_canadian_federal_election",
    "2025_Myanmar_Earthquake": "2025_Myanmar_earthquake",
    "Blue_Ghost_Mission_1": "Blue_Mission_Ghost_1",
    "Central_Texas_Floods": "2025-Central-Texas-floods",
    "Liberation_Day_Tariffs": "Liberation-Day-tariffs",
    "Nepal_Youth_Protests": "2025_nepal_youth_protests",
    "Palisades_Fire": "2025_Palisades_fires",
    "Shi_Yongxin_Scandal": "2025_Shi_Yongxin_Scandal",
    "Tropical_Storm_Wipha": "2025_Tropical_Storm_Wipha",
}


def load_notes(notes_dir):
    """Load all per-topic notes JSONs and return {canonical_topic: {vid: [claims]}}."""
    topic_notes = {}
    for fname in os.listdir(notes_dir):
        if not fname.endswith(".json"):
            continue
        notes_topic = fname.replace(".json", "")
        canonical = NOTES_TO_QUERY_TOPIC.get(notes_topic)
        if canonical is None:
            print(f"Warning: no mapping for notes topic '{notes_topic}', skipping")
            continue
        with open(os.path.join(notes_dir, fname)) as f:
            data = json.load(f)
        topic_notes[canonical] = data
    return topic_notes


def load_queries(queries_path):
    """Load queries JSONL and return list of query dicts."""
    queries = []
    with open(queries_path) as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def invert_video_claims(video_to_claims):
    """Invert {video_id: [claims]} to {claim: {"supporting_videos": [video_ids]}}."""
    claim_to_videos = {}
    for video_id, claims in video_to_claims.items():
        for claim in claims:
            if claim not in claim_to_videos:
                claim_to_videos[claim] = {"supporting_videos": []}
            if video_id not in claim_to_videos[claim]["supporting_videos"]:
                claim_to_videos[claim]["supporting_videos"].append(video_id)
    return claim_to_videos


def build_article(claim_to_videos):
    """Concatenate unique claims into a reference article string."""
    return " ".join(claim_to_videos.keys())


def main():
    parser = argparse.ArgumentParser(description="Build MAGMaR reference JSON")
    parser.add_argument("--notes_dir", type=str, required=True,
                        help="Directory containing per-topic notes JSONs")
    parser.add_argument("--queries", type=str, required=True,
                        help="Path to MAGMaR queries JSONL")
    parser.add_argument("--video_mapping", type=str, required=True,
                        help="Path to topic_video_mapping.json")
    parser.add_argument("--output", type=str, required=True,
                        help="Output path for the reference JSON")
    args = parser.parse_args()

    topic_notes = load_notes(args.notes_dir)
    queries = load_queries(args.queries)
    with open(args.video_mapping) as f:
        video_mapping = json.load(f)

    reference = {}
    for query in queries:
        qid = query["query_id"]
        topic = query["title"]

        if topic not in topic_notes:
            print(f"Warning: no notes for topic '{topic}' (query {qid}), skipping")
            continue

        claims_to_videos = invert_video_claims(topic_notes[topic])
        article = build_article(claims_to_videos)
        videos = video_mapping.get(topic, [])

        reference[qid] = {
            "article": article,
            "claims_to_supporting_videos": claims_to_videos,
            "videos": videos,
            "query_id": qid,
            "title": topic,
            "query": query["query"],
            "query_type": query.get("query_type", ""),
            "persona_title": query.get("persona_title", ""),
        }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(reference, f, indent=2)
    print(f"Wrote reference with {len(reference)} entries to {args.output}")
    for qid in sorted(reference, key=lambda x: int(x)):
        entry = reference[qid]
        n_claims = len(entry["claims_to_supporting_videos"])
        n_videos = len(entry["videos"])
        print(f"  query {qid}: {entry['title']} — {n_claims} claims, {n_videos} videos")


if __name__ == "__main__":
    main()
