"""Format regressions at the WikiVideo/MAGMaR CiteF1 driver boundary.

Dataset drivers canonicalize source identifiers before calling the metric. The
metric therefore receives stable IDs for reference matching even when a system
submission recorded filenames or machine-specific paths.
"""

from unittest.mock import patch

import pytest

from mirage.driver_common import SourceIdResolver
from mirage.metrics.citef1 import judge_inference_llm, judge_inference_vlm
from mirage.scoring_functions import score_claims_sentences


class AlwaysYesScorer:
    """Binary mock that isolates source matching from judge behavior."""

    model_name = "mock"

    def __init__(self):
        self.calls = []

    def score(self, prompts, **kwargs):
        self.calls.append(list(prompts))
        return ["yes"] * len(prompts)


class RecordingMediaScorer:
    """Media mock that records the evaluator-local path it receives."""

    model_name = "mock"

    def __init__(self):
        self.calls = []

    def score(self, prompts, context_path=None, **kwargs):
        self.calls.append({"prompts": list(prompts), "context_path": context_path})
        return ["yes"] * len(prompts)


REFERENCE_CLAIMS = {
    "The fire started on April 15.": ["abc123"],
    "The spire collapsed during the fire.": ["abc123", "def456"],
}

REFERENCE_SOURCES_TO_CLAIMS = {
    "abc123": [
        "The fire started on April 15.",
        "The spire collapsed during the fire.",
    ],
    "def456": ["The spire collapsed during the fire."],
}


@pytest.mark.parametrize(
    "submitted_citation",
    [
        "abc123",
        "abc123.mp4",
        "videos/abc123.mp4",
        "/home/submitter/wikivideo/videos/abc123.mp4",
        "file:///home/submitter/wikivideo/videos/abc123.mp4",
        r"C:\submitter\wikivideo\videos\abc123.mp4",
    ],
)
@patch("mirage.metrics.citef1.create_scorer")
def test_reference_scoring_is_independent_of_submitted_path_form(
    mock_create,
    submitted_citation,
):
    scorer = AlwaysYesScorer()
    mock_create.return_value = scorer
    resolver = SourceIdResolver(["abc123", "def456"])
    canonical_sources = resolver.normalize_citations([submitted_citation])

    scores = judge_inference_llm(
        predicted_claims=[[{
            "claim_id": "notre-dame:s0:c0",
            "claim": "A fire broke out at Notre-Dame on April 15.",
            "citations": canonical_sources,
        }]],
        predicted_contexts=["A fire broke out at Notre-Dame on April 15."],
        predicted_videos_to_sentences=[{
            canonical_sources[0]: [
                "A fire broke out at Notre-Dame on April 15.",
                "The spire collapsed during the fire.",
            ],
        }],
        reference_claims=[REFERENCE_CLAIMS],
        reference_contexts=["The Notre-Dame fire started on April 15."],
        reference_videos_to_claims=[REFERENCE_SOURCES_TO_CLAIMS],
        eval_type="reference",
        scorer="mock",
        return_all_judgments=True,
    )

    assert scores[0]["precision"] == 1.0
    assert scores[0]["recall"] == 1.0
    precision_judgment = scores[0]["precision_judgments"][0]
    assert precision_judgment["citations"] == ["abc123"]
    assert precision_judgment["evaluated_sources"] == ["abc123"]
    assert all(item["supported"] for item in scores[0]["recall_judgments"])


def test_empty_sentence_groups_remain_unsupported_without_model_calls():
    scorer = AlwaysYesScorer()

    score, judgments = score_claims_sentences(
        hypothesis_claims=[
            "The fire started on April 15.",
            "The spire collapsed.",
        ],
        hypothesis_context="",
        sentences_from_prediction=[
            [[], []],
            [[]],
        ],
        scorer=scorer,
        system_prompt="sys",
        user_prompt=(
            "[PUT_CONTEXT_HERE] [PUT_CLAIM_HERE] "
            "[PUT_VERIFICATION_CONTEXT_HERE]"
        ),
        return_all_judgments=True,
    )

    assert score == 0.0
    assert all(judgment["supported"] is False for judgment in judgments)
    assert scorer.calls == []


def test_topic_keys_are_not_silently_rewritten():
    """Source normalization must not introduce topic-name heuristics."""
    submitted_topics = {
        "Canada convoy protest",
        "2018 lower Puna eruption",
        "Notre-Dame fire",
        "Hurricane Irma",
    }
    reference_topics = {
        "Canada_convoy_protest",
        "2018_lower_Puna_eruption",
        "Notre-Dame_fire",
        "Hurricane_Irma",
    }

    assert submitted_topics.isdisjoint(reference_topics)


def test_reference_support_mapping_uses_canonical_keys_only():
    resolver = SourceIdResolver(["abc123", "def456"])
    source_to_claims = {}
    for claim, raw_sources in {
        "Claim A": ["videos/abc123.mp4"],
        "Claim B": [r"C:\archive\abc123.mp4", "def456.webm"],
    }.items():
        for source in resolver.normalize_citations(raw_sources):
            source_to_claims.setdefault(source, []).append(claim)

    assert source_to_claims == {
        "abc123": ["Claim A", "Claim B"],
        "def456": ["Claim B"],
    }


@patch("mirage.metrics.citef1.create_scorer")
def test_unknown_submission_source_is_unavailable_not_a_run_error(mock_create):
    scorer = AlwaysYesScorer()
    mock_create.return_value = scorer
    resolver = SourceIdResolver(["abc123"])
    unknown = resolver.normalize_citations(["exports/unknown-source.mp4"])

    result = judge_inference_llm(
        predicted_claims=[[{
            "claim_id": "topic:s0:c0",
            "claim": "A claim with an unknown citation.",
            "citations": unknown,
        }]],
        predicted_contexts=["A claim with an unknown citation."],
        predicted_videos_to_sentences=[{
            unknown[0]: ["A claim with an unknown citation."],
        }],
        reference_claims=[{}],
        reference_contexts=[""],
        reference_videos_to_claims=[{"abc123": ["A known fact."]}],
        eval_type="reference",
        scorer="mock",
        return_all_judgments=True,
        precision_only=True,
    )[0]

    assert unknown == ["unknown-source"]
    assert result["precision"] == 0.0
    assert result["precision_judgments"][0]["unavailable_sources"] == [
        "unknown-source"
    ]
    assert scorer.calls == []


@patch("mirage.metrics.citef1.create_scorer")
def test_collection_keeps_canonical_provenance_but_scores_local_path(
    mock_create,
    tmp_path,
):
    canonical_source = "abc123"
    local_media = tmp_path / "evaluator-media" / "abc123.webm"
    local_media.parent.mkdir()
    local_media.write_bytes(b"media")
    scorer = RecordingMediaScorer()
    mock_create.return_value = scorer

    result = judge_inference_vlm(
        predicted_claims=[[{
            "claim_id": "topic:s0:c0",
            "claim": "The cited video supports this claim.",
            "citations": [canonical_source],
        }]],
        predicted_contexts=[""],
        scorer="mock",
        collection_source_paths=[{canonical_source: str(local_media)}],
        return_all_judgments=True,
    )[0]

    assert result["precision"] == 1.0
    assert len(scorer.calls) == 1
    assert scorer.calls[0]["context_path"] == str(local_media)
    assert len(scorer.calls[0]["prompts"]) == 1
    judgment = result["precision_judgments"][0]
    assert judgment["citations"] == [canonical_source]
    assert judgment["evaluated_sources"] == [canonical_source]
    assert judgment["unavailable_sources"] == []
    assert judgment["source_judgments"][0]["source"] == canonical_source
    assert judgment["source_judgments"][0]["context_path"] == str(local_media)


@patch("mirage.metrics.citef1.create_scorer")
def test_collection_unavailable_source_provenance_stays_canonical(mock_create):
    scorer = RecordingMediaScorer()
    mock_create.return_value = scorer

    result = judge_inference_vlm(
        predicted_claims=[[{
            "claim_id": "topic:s0:c0",
            "claim": "The claim cites unavailable media.",
            "citations": ["unknown-source"],
        }]],
        predicted_contexts=[""],
        scorer="mock",
        collection_source_paths=[{}],
        return_all_judgments=True,
    )[0]

    assert result["precision"] == 0.0
    judgment = result["precision_judgments"][0]
    assert judgment["citations"] == ["unknown-source"]
    assert judgment["unavailable_sources"] == ["unknown-source"]
    assert judgment["evaluated_sources"] == []
    assert scorer.calls == []
