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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from mirage.driver_common import SourceIdResolutionError, SourceIdResolver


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


class MagmarReferenceValidationError(ValueError):
    """Raised when raw MAGMaR inputs cannot form a consistent reference."""


def _examples(values: Iterable[Any], limit: int = 5) -> str:
    """Format a bounded, deterministic list for validation errors."""
    ordered = sorted({repr(value) for value in values})
    shown = ordered[:limit]
    suffix = "" if len(ordered) <= limit else f", ... (+{len(ordered) - limit} more)"
    return ", ".join(shown) + suffix


def _canonicalize_official_videos(
    topic: str,
    official_videos: Sequence[Any],
    source_id_aliases: Optional[Mapping[str, str]] = None,
) -> Tuple[List[str], SourceIdResolver]:
    """Validate and canonicalize one topic's authoritative video pool."""
    if isinstance(official_videos, (str, bytes)) or not isinstance(
        official_videos, Sequence
    ):
        raise MagmarReferenceValidationError(
            f"MAGMaR source validation failed for topic {topic!r}: "
            "video_mapping must be a list of source IDs"
        )
    if not official_videos:
        raise MagmarReferenceValidationError(
            f"MAGMaR source validation failed for topic {topic!r}: "
            "video_mapping has no source IDs"
        )

    invalid_types = [
        source for source in official_videos if not isinstance(source, str)
    ]
    if invalid_types:
        raise MagmarReferenceValidationError(
            f"MAGMaR source validation failed for topic {topic!r}: "
            f"video_mapping contains {len(invalid_types)} non-string source "
            f"ID(s); examples: {_examples(invalid_types)}"
        )

    empty = [source for source in official_videos if not source.strip()]
    if empty:
        raise MagmarReferenceValidationError(
            f"MAGMaR source validation failed for topic {topic!r}: "
            f"video_mapping contains {len(empty)} empty source ID(s)"
        )

    try:
        resolver = SourceIdResolver(
            official_videos,
            aliases=source_id_aliases,
        )
        canonical_videos = [
            resolver.canonicalize(source) for source in official_videos
        ]
    except SourceIdResolutionError as exc:
        raise MagmarReferenceValidationError(
            f"MAGMaR source validation failed for topic {topic!r}: "
            f"invalid or ambiguous video_mapping source ID ({exc})"
        ) from exc

    duplicate_ids = sorted({
        source for source in canonical_videos
        if canonical_videos.count(source) > 1
    })
    if duplicate_ids:
        duplicate_count = len(canonical_videos) - len(set(canonical_videos))
        raise MagmarReferenceValidationError(
            f"MAGMaR source validation failed for topic {topic!r}: "
            f"video_mapping has {duplicate_count} duplicate canonical source "
            f"ID(s); examples: {_examples(duplicate_ids)}"
        )

    return canonical_videos, resolver


def canonicalize_topic_sources(
    topic: str,
    video_to_claims: Mapping[Any, List[str]],
    official_videos: Sequence[Any],
    source_id_aliases: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, List[str]], List[str]]:
    """Normalize a topic and enforce the gold-source-pool invariant.

    The video mapping is authoritative. Notes sources may use any unambiguous
    alias accepted by :class:`SourceIdResolver`, but this function never adds
    an out-of-pool notes source to the mapping and never drops its claims.
    """
    canonical_videos, resolver = _canonicalize_official_videos(
        topic, official_videos, source_id_aliases
    )

    canonical_notes: Dict[str, List[str]] = {}
    raw_by_canonical: Dict[str, Any] = {}
    outside_pool: List[Any] = []
    official_set = set(canonical_videos)
    for raw_source, claims in video_to_claims.items():
        if not isinstance(raw_source, str) or not raw_source.strip():
            outside_pool.append(raw_source)
            continue
        try:
            canonical = resolver.canonicalize(raw_source)
        except SourceIdResolutionError:
            outside_pool.append(raw_source)
            continue

        if canonical not in official_set:
            outside_pool.append(raw_source)
            continue

        if canonical in raw_by_canonical:
            first = raw_by_canonical[canonical]
            raise MagmarReferenceValidationError(
                f"MAGMaR source validation failed for topic {topic!r}: notes "
                "contain multiple source IDs with the same canonical ID "
                f"{canonical!r}; examples: {_examples([first, raw_source])}"
            )
        raw_by_canonical[canonical] = raw_source
        canonical_notes[canonical] = claims

    if outside_pool:
        outside_count = len({
            (type(source).__name__, repr(source)) for source in outside_pool
        })
        raise MagmarReferenceValidationError(
            f"MAGMaR source validation failed for topic {topic!r}: "
            f"{outside_count} supporting source ID(s) are "
            "not in the official video_mapping; examples: "
            f"{_examples(outside_pool)}. Fix the notes source IDs or the "
            "official video mapping before rebuilding."
        )

    return canonical_notes, canonical_videos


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


def build_reference(
    topic_notes: Mapping[str, Mapping[Any, List[str]]],
    queries: Sequence[Mapping[str, Any]],
    video_mapping: Mapping[str, Sequence[Any]],
    source_id_aliases: Optional[Mapping[str, str]] = None,
) -> Dict[Any, Dict[str, Any]]:
    """Build and fully validate a MAGMaR reference in memory.

    Validation happens before the caller opens the output path, so a bad topic
    cannot leave behind a partially updated reference file.
    """
    if source_id_aliases is not None and not isinstance(source_id_aliases, Mapping):
        raise MagmarReferenceValidationError(
            "MAGMaR source_id_aliases must be a JSON object mapping aliases "
            "to canonical source IDs"
        )

    topics = list(dict.fromkeys(
        query["title"] for query in queries if query["title"] in topic_notes
    ))
    base_sources: Dict[str, Tuple[List[str], SourceIdResolver]] = {}
    for topic in topics:
        base_sources[topic] = _canonicalize_official_videos(
            topic, video_mapping.get(topic, [])
        )

    # Alias config is global, but each topic owns a separate source pool. Map
    # an alias only into topics containing its target; first require every
    # explicit target to exist in at least one official pool.
    aliases_by_topic: Dict[str, Dict[str, str]] = {topic: {} for topic in topics}
    if source_id_aliases:
        syntax_resolver = SourceIdResolver([])
        global_official_ids: List[str] = []
        try:
            for official_videos in video_mapping.values():
                for source in official_videos:
                    canonical = syntax_resolver.canonicalize(source)
                    if canonical not in global_official_ids:
                        global_official_ids.append(canonical)
            global_alias_resolver = SourceIdResolver(
                global_official_ids,
                aliases=source_id_aliases,
            )
        except (SourceIdResolutionError, TypeError) as exc:
            raise MagmarReferenceValidationError(
                "MAGMaR source_id_aliases are invalid or target a source not "
                f"present in any official video_mapping ({exc})"
            ) from exc

        for alias, target in global_alias_resolver.aliases.items():
            for topic, (canonical_videos, _) in base_sources.items():
                if target in set(canonical_videos):
                    aliases_by_topic[topic][alias] = target

    reference: Dict[Any, Dict[str, Any]] = {}
    canonical_topics: Dict[str, Tuple[Dict[str, List[str]], List[str]]] = {}
    for query in queries:
        qid = query["query_id"]
        topic = query["title"]

        if topic not in topic_notes:
            print(f"Warning: no notes for topic '{topic}' (query {qid}), skipping")
            continue

        if topic not in canonical_topics:
            canonical_topics[topic] = canonicalize_topic_sources(
                topic,
                topic_notes[topic],
                video_mapping.get(topic, []),
                aliases_by_topic[topic],
            )
        canonical_notes, videos = canonical_topics[topic]
        claims_to_videos = invert_video_claims(canonical_notes)
        article = build_article(claims_to_videos)

        reference[qid] = {
            "article": article,
            "claims_to_supporting_videos": claims_to_videos,
            "videos": list(videos),
            "query_id": qid,
            "title": topic,
            "query": query["query"],
            "query_type": query.get("query_type", ""),
            "persona_title": query.get("persona_title", ""),
        }

    return reference


def main():
    parser = argparse.ArgumentParser(description="Build MAGMaR reference JSON")
    parser.add_argument("--notes_dir", type=str, required=True,
                        help="Directory containing per-topic notes JSONs")
    parser.add_argument("--queries", type=str, required=True,
                        help="Path to MAGMaR queries JSONL")
    parser.add_argument("--video_mapping", type=str, required=True,
                        help="Path to topic_video_mapping.json")
    parser.add_argument(
        "--source_id_aliases",
        type=str,
        default=None,
        help="Optional path to a JSON object mapping verified source-ID aliases "
             "to canonical IDs. No aliases are guessed.",
    )
    parser.add_argument("--output", type=str, required=True,
                        help="Output path for the reference JSON")
    args = parser.parse_args()

    topic_notes = load_notes(args.notes_dir)
    queries = load_queries(args.queries)
    with open(args.video_mapping) as f:
        video_mapping = json.load(f)
    source_id_aliases = None
    if args.source_id_aliases:
        with open(args.source_id_aliases) as f:
            source_id_aliases = json.load(f)

    reference = build_reference(
        topic_notes,
        queries,
        video_mapping,
        source_id_aliases=source_id_aliases,
    )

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
