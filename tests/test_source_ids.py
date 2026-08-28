"""Regression tests for WikiVideo/MAGMaR citation identity and media lookup."""

import argparse
import json
import re
from pathlib import Path

import pytest

from mirage.driver_common import (
    SourceIdResolutionError,
    SourceIdResolver,
    add_common_args,
    build_task_source_resolver,
    parse_args_with_config,
    prepare_reference_source_mappings,
)


CANONICAL_ID = "AbC123-x_Y"
MAGMAR_ALIAS = {"S0C0crjCBvM": "S0C0crjCBvM3"}


@pytest.fixture
def resolver():
    return SourceIdResolver([CANONICAL_ID, "second-id"])


@pytest.mark.parametrize(
    "citation",
    [
        CANONICAL_ID,
        f"{CANONICAL_ID}.mp4",
        f"videos/{CANONICAL_ID}.mp4",
        f"../exports/videos/{CANONICAL_ID}.mp4",
        f"/srv/submission/videos/{CANONICAL_ID}.mp4",
        f"file:///srv/submission/videos/{CANONICAL_ID}.mp4",
        rf"C:\submission\videos\{CANONICAL_ID}.mp4",
    ],
)
def test_bare_filename_and_path_forms_share_one_canonical_id(resolver, citation):
    assert resolver.canonicalize(citation) == CANONICAL_ID


@pytest.mark.parametrize(
    "extension",
    [".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"],
)
def test_supported_media_extensions_are_aliases_case_insensitively(extension):
    resolver = SourceIdResolver([CANONICAL_ID])

    assert resolver.canonicalize(f"archive/{CANONICAL_ID}{extension}") == CANONICAL_ID
    assert resolver.canonicalize(f"archive/{CANONICAL_ID}{extension.upper()}") == CANONICAL_ID


def test_canonical_source_id_case_is_preserved():
    resolver = SourceIdResolver([CANONICAL_ID])

    assert resolver.canonicalize(f"videos/{CANONICAL_ID}.MP4") == CANONICAL_ID


def test_recognized_youtube_forms_share_the_reference_source():
    video_id = "1fjrDbFYWW0"
    resolver = SourceIdResolver([f"watch?v={video_id}&t=46s"])
    canonical = resolver.canonicalize(f"watch?v={video_id}&t=46s")

    assert resolver.canonicalize(video_id) == canonical
    assert resolver.canonicalize(f"{video_id}.mp4") == canonical
    assert resolver.canonicalize(
        f"https://www.youtube.com/watch?v={video_id}&t=46s"
    ) == canonical
    assert resolver.canonicalize(f"https://youtu.be/{video_id}?t=46") == canonical


def test_alias_deduplication_preserves_first_canonical_order(resolver):
    citations = [
        f"videos/{CANONICAL_ID}.mp4",
        CANONICAL_ID,
        f"file:///another/machine/{CANONICAL_ID}.webm",
        "second-id.mp4",
        r"C:\another\second-id.MOV",
    ]

    assert resolver.normalize_citations(citations) == [CANONICAL_ID, "second-id"]


def test_unknown_arbitrary_suffix_is_preserved_not_mapped_to_known_source():
    resolver = SourceIdResolver([CANONICAL_ID])

    assert resolver.canonicalize(f"{CANONICAL_ID}.txt") == f"{CANONICAL_ID}.txt"


def test_magmar_occurrence_suffix_is_not_guessed():
    resolver = SourceIdResolver([CANONICAL_ID])

    assert resolver.canonicalize(f"{CANONICAL_ID}_0.mp4") == f"{CANONICAL_ID}_0"


def test_explicit_magmar_legacy_alias_is_auditable_and_not_heuristic(tmp_path):
    canonical = "S0C0crjCBvM3"
    legacy = "S0C0crjCBvM"
    local_media = tmp_path / f"{legacy}.mp4"
    local_media.write_bytes(b"media")
    resolver = SourceIdResolver(
        [canonical],
        video_dir=tmp_path,
        aliases={legacy: canonical},
    )

    assert resolver.canonicalize(f"videos/{legacy}.mp4") == canonical
    assert Path(resolver.media_path(canonical)) == local_media
    assert resolver.canonicalize(f"{canonical}_0.mp4") == f"{canonical}_0"


@pytest.mark.parametrize(
    "config_name",
    ["magmar_reference.json", "magmar_collection.json", "magmar_api.json"],
)
def test_official_magmar_configs_pin_the_verified_alias(config_name):
    """Every pinned alias must be auditable, not a heuristic.

    Two verified kinds are allowed: the documented legacy ID correction, and
    segment-suffixed spellings (``<video>_<n>``) that MAGMaR submissions cite as
    file paths. The submissions cite e.g. ``ycVLlIHTkpI_0.mp4`` while the
    reference registers the bare ``ycVLlIHTkpI``; without these the citations
    resolve to unknown sources and every Cite score collapses to zero. Each
    target must be a real reference video, which is what makes the mapping
    checkable rather than a guess.
    """
    repo_root = Path(__file__).resolve().parents[1]
    with (repo_root / "configs" / config_name).open(encoding="utf-8") as stream:
        config = json.load(stream)

    aliases = config["source_id_aliases"]
    reference = json.loads(
        (repo_root / "data" / "MAGMaR26" / "magmar_reference.union.json").read_text(
            encoding="utf-8"
        )
    )
    known = {vid for entry in reference.values() for vid in entry["videos"]}

    for legacy, canonical in MAGMAR_ALIAS.items():
        assert aliases[legacy] == canonical

    for alias, target in aliases.items():
        if alias in MAGMAR_ALIAS:
            continue
        assert target in known, f"alias {alias!r} targets unknown video {target!r}"
        assert re.fullmatch(re.escape(target) + r"_\d+", alias), (
            f"alias {alias!r} is not a segment spelling of {target!r}"
        )


def test_source_aliases_parse_from_cli_json(monkeypatch):
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr(
        "sys.argv",
        ["test", "--source_id_aliases", json.dumps(MAGMAR_ALIAS)],
    )

    args = parse_args_with_config(parser)

    assert args.source_id_aliases == MAGMAR_ALIAS


def test_source_aliases_parse_from_config_object(monkeypatch, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"source_id_aliases": MAGMAR_ALIAS}),
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr("sys.argv", ["test", "--config", str(config_path)])

    args = parse_args_with_config(parser)

    assert args.source_id_aliases == MAGMAR_ALIAS


def test_wikivideo_collection_uses_ordered_video_keys_not_metadata_values():
    reference_instance = {
        "videos": {
            "gold-b": {"anon_scale_id": "metadata-2", "relevance": 3},
            "gold-a": {"anon_scale_id": "metadata-1", "relevance": 2},
            "gold-unattributed": {"anon_scale_id": "metadata-3"},
        },
        "claims_to_supporting_videos": {
            "A supported claim.": {"supporting_videos": ["gold-a"]},
            "Another supported claim.": {"supporting_videos": ["gold-b"]},
        },
    }
    resolver = build_task_source_resolver({"topic": reference_instance})

    claim_to_sources, source_to_claims, collection_ids = (
        prepare_reference_source_mappings(
            reference_instance,
            resolver,
            instance_id="topic",
        )
    )

    assert collection_ids == ["gold-b", "gold-a", "gold-unattributed"]
    assert set(resolver.canonical_ids) == {
        "gold-a",
        "gold-b",
        "gold-unattributed",
    }
    assert "metadata-1" not in resolver.canonical_ids
    assert claim_to_sources == {
        "A supported claim.": ["gold-a"],
        "Another supported claim.": ["gold-b"],
    }
    assert source_to_claims["gold-a"] == ["A supported claim."]


def test_reference_support_must_be_inside_declared_collection():
    reference_instance = {
        "title": "2025-Alaska-typhoon",
        "videos": ["official-source"],
        "claims_to_supporting_videos": {
            "A claim with stale attribution.": {
                "supporting_videos": ["old-pool-source"],
            },
        },
    }
    resolver = build_task_source_resolver({"10": reference_instance})

    with pytest.raises(SourceIdResolutionError) as exc_info:
        prepare_reference_source_mappings(
            reference_instance,
            resolver,
            instance_id="10",
        )

    message = str(exc_info.value)
    assert "'10'" in message
    assert "2025-Alaska-typhoon" in message
    assert "old-pool-source" in message
    assert "outside" in message


def test_explicit_alias_can_reconcile_verified_support_and_collection_spelling():
    reference_instance = {
        "videos": ["S0C0crjCBvM3"],
        "claims_to_supporting_videos": {
            "A claim.": {"supporting_videos": ["S0C0crjCBvM3"]},
        },
    }
    resolver = build_task_source_resolver(
        {"7": reference_instance},
        aliases=MAGMAR_ALIAS,
    )

    claim_to_sources, source_to_claims, collection_ids = (
        prepare_reference_source_mappings(
            reference_instance,
            resolver,
            instance_id="7",
        )
    )

    assert collection_ids == ["S0C0crjCBvM3"]
    assert claim_to_sources == {"A claim.": ["S0C0crjCBvM3"]}
    assert source_to_claims == {"S0C0crjCBvM3": ["A claim."]}
    assert resolver.normalize_citations(["videos/S0C0crjCBvM.mp4"]) == [
        "S0C0crjCBvM3"
    ]


def test_ambiguous_basename_alias_fails_instead_of_guessing():
    def resolve_short_alias():
        resolver = SourceIdResolver(["camera-a/shared.mp4", "camera-b/shared.webm"])
        return resolver.canonicalize("shared")

    with pytest.raises(SourceIdResolutionError, match="ambig"):
        resolve_short_alias()


def test_collection_media_path_uses_local_root_not_submission_path(tmp_path):
    local_media = tmp_path / "nested" / f"{CANONICAL_ID}.webm"
    local_media.parent.mkdir()
    local_media.write_bytes(b"media")
    resolver = SourceIdResolver([CANONICAL_ID], video_dir=tmp_path)

    canonical = resolver.canonicalize(
        f"file:///nonexistent/submission/machine/{CANONICAL_ID}.mp4"
    )

    assert Path(resolver.media_path(canonical)) == local_media


def test_collection_media_lookup_requires_a_unique_file(tmp_path):
    first = tmp_path / "one" / f"{CANONICAL_ID}.mp4"
    second = tmp_path / "two" / f"{CANONICAL_ID}.webm"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    with pytest.raises(SourceIdResolutionError, match="ambig"):
        resolver = SourceIdResolver([CANONICAL_ID], video_dir=tmp_path)
        resolver.media_path(CANONICAL_ID)


def test_missing_gold_collection_media_is_an_error(tmp_path):
    resolver = SourceIdResolver(["missing-gold-source"], video_dir=tmp_path)

    with pytest.raises(SourceIdResolutionError, match="missing-gold-source"):
        resolver.media_path("missing-gold-source")
