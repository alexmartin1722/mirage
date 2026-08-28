"""Regression tests for claim-local binary Cite Precision evidence handling."""

import argparse
import json
import os
import sys
import tempfile
from unittest.mock import patch

import pytest

from mirage.driver_common import (  # noqa: E402
    _build_output_filename,
    add_common_args,
    build_claim_occurrences,
    parse_args_with_config,
)
from mirage.metrics.citef1 import (  # noqa: E402
    f1_score,
    judge_inference_llm,
    judge_inference_vlm,
)


SYSTEM_PROMPT = "Judge citation support."
USER_PROMPT = """REPORT_START
[PUT_CONTEXT_HERE]
REPORT_END
CLAIM_START
[PUT_CLAIM_HERE]
CLAIM_END
EVIDENCE_START
[PUT_VERIFICATION_CONTEXT_HERE]
EVIDENCE_END"""


def _between(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0].strip()


def _support_when_claim_is_in_evidence(prompt):
    claim = _between(prompt, "CLAIM_START", "CLAIM_END")
    evidence = _between(prompt, "EVIDENCE_START", "EVIDENCE_END")
    return "yes" if claim in evidence else "no"


class RecordingScorer:
    """Small binary scorer that records every batch and prompt it receives."""

    model_name = "mock"

    def __init__(self, responder=_support_when_claim_is_in_evidence):
        self.responder = responder
        self.calls = []

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.append(list(prompts))
        return [self.responder(prompt) for prompt in prompts]


class RecordingMediaScorer:
    model_name = "mock"

    def __init__(self, supporting_source):
        self.supporting_source = supporting_source
        self.calls = []

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.append({"source": context_path, "prompts": list(prompts)})
        verdict = "yes" if context_path == self.supporting_source else "no"
        return [verdict for _ in prompts]


def _reference_precision(occurrences, sources_to_claims, mode="independent", scorer=None):
    scorer = scorer or RecordingScorer()
    with patch("mirage.metrics.citef1.create_scorer", return_value=scorer):
        result = judge_inference_llm(
            predicted_claims=[occurrences],
            predicted_contexts=["The complete prediction is intentionally irrelevant."],
            predicted_videos_to_sentences=[{}],
            reference_claims=[{}],
            reference_contexts=["unused topic reference"],
            reference_videos_to_claims=[sources_to_claims],
            eval_type="reference",
            scorer="mock",
            system_prompt=SYSTEM_PROMPT,
            user_prompt=USER_PROMPT,
            return_all_judgments=True,
            precision_only=True,
            citation_evidence_mode=mode,
        )
    return result[0], scorer


@pytest.mark.parametrize("mode", ["independent", "joint"])
def test_swapped_citations_cannot_use_another_claims_evidence(mode):
    occurrences = [
        {"claim_id": "q:s0:c0", "claim": "The mayor resigned.", "citations": ["bridge-source"]},
        {"claim_id": "q:s1:c0", "claim": "The bridge collapsed.", "citations": ["mayor-source"]},
    ]
    sources_to_claims = {
        "mayor-source": ["The mayor resigned."],
        "bridge-source": ["The bridge collapsed."],
    }

    result, scorer = _reference_precision(occurrences, sources_to_claims, mode)

    assert result["precision"] == 0.0
    assert [item["supported"] for item in result["precision_judgments"]] == [False, False]
    prompts = [prompt for call in scorer.calls for prompt in call]
    assert len(prompts) == 2
    for prompt in prompts:
        claim = _between(prompt, "CLAIM_START", "CLAIM_END")
        evidence = _between(prompt, "EVIDENCE_START", "EVIDENCE_END")
        assert claim not in evidence


def test_uncited_claim_scores_zero_without_a_model_call():
    occurrences = [{"claim_id": "q:s0:c0", "claim": "An uncited fact.", "citations": []}]
    scorer = RecordingScorer(lambda _prompt: pytest.fail("uncited claims must not call the scorer"))

    result, scorer = _reference_precision(occurrences, {}, scorer=scorer)

    assert result["precision"] == 0.0
    assert scorer.calls == []
    assert result["precision_judgments"][0] == {
        "claim_id": "q:s0:c0",
        "claim": "An uncited fact.",
        "supported": False,
        "citation_evidence_mode": "independent",
        "citations": [],
        "evaluated_sources": [],
        "skipped_sources": [],
        "unavailable_sources": [],
        "source_judgments": [],
    }


def test_independent_mode_ors_sources_and_stops_after_first_yes():
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "The claim is supported.",
        "citations": ["source-a", "source-b", "source-c"],
    }]
    sources_to_claims = {
        "source-a": ["A different fact."],
        "source-b": ["The claim is supported."],
        "source-c": ["The claim is supported."],
    }

    result, scorer = _reference_precision(occurrences, sources_to_claims)

    assert result["precision"] == 1.0
    assert len(scorer.calls) == 2
    judgment = result["precision_judgments"][0]
    assert judgment["evaluated_sources"] == ["source-a", "source-b"]
    assert judgment["skipped_sources"] == ["source-c"]
    assert [
        (item["source"], item["supported"])
        for item in judgment["source_judgments"]
    ] == [("source-a", False), ("source-b", True)]
    assert [
        item["decision_trace"][0]["decision"]["raw_text"]
        for item in judgment["source_judgments"]
    ] == ["no", "yes"]


def test_independent_mode_evaluates_every_source_when_all_are_negative():
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "The unsupported claim.",
        "citations": ["source-a", "source-b", "source-c"],
    }]
    sources_to_claims = {
        "source-a": ["First unrelated fact."],
        "source-b": ["Second unrelated fact."],
        "source-c": ["Third unrelated fact."],
    }

    result, scorer = _reference_precision(occurrences, sources_to_claims)

    assert result["precision"] == 0.0
    assert len(scorer.calls) == 3
    judgment = result["precision_judgments"][0]
    assert judgment["evaluated_sources"] == ["source-a", "source-b", "source-c"]
    assert judgment["skipped_sources"] == []


def test_independent_mode_skips_every_later_source_when_first_supports():
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "The supported claim.",
        "citations": ["source-a", "source-b", "source-c"],
    }]
    sources_to_claims = {
        "source-a": ["The supported claim."],
        "source-b": ["The supported claim."],
        "source-c": ["The supported claim."],
    }

    result, scorer = _reference_precision(occurrences, sources_to_claims)

    assert result["precision"] == 1.0
    assert len(scorer.calls) == 1
    judgment = result["precision_judgments"][0]
    assert judgment["evaluated_sources"] == ["source-a"]
    assert judgment["skipped_sources"] == ["source-b", "source-c"]


def test_joint_mode_uses_one_call_with_separated_cited_sources_only():
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "A multi-source claim.",
        "citations": ["source-a", "source-b"],
    }]
    sources_to_claims = {
        "source-a": ["First premise."],
        "source-b": ["Second premise."],
        "not-cited": ["A multi-source claim."],
    }
    scorer = RecordingScorer(lambda _prompt: "yes")

    result, scorer = _reference_precision(
        occurrences, sources_to_claims, mode="joint", scorer=scorer,
    )

    assert result["precision"] == 1.0
    assert len(scorer.calls) == 1
    assert len(scorer.calls[0]) == 1
    evidence = _between(scorer.calls[0][0], "EVIDENCE_START", "EVIDENCE_END")
    assert evidence.count('<source id="source-a">') == 1
    assert evidence.count('<source id="source-b">') == 1
    assert "</source>\n\n<source" in evidence
    assert "not-cited" not in evidence
    assert "A multi-source claim." not in evidence
    source_judgment = result["precision_judgments"][0]["source_judgments"][0]
    assert source_judgment["sources"] == ["source-a", "source-b"]
    assert source_judgment["supported"] is True
    assert source_judgment["decision_trace"][0]["decision"]["raw_text"] == "yes"


def test_joint_mode_escapes_source_ids_in_delimiters():
    source_id = 'source<&"one'
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "A supported claim.",
        "citations": [source_id],
    }]

    _, scorer = _reference_precision(
        occurrences,
        {source_id: ["A supported claim."]},
        mode="joint",
    )

    evidence = _between(scorer.calls[0][0], "EVIDENCE_START", "EVIDENCE_END")
    assert '<source id="source&lt;&amp;&quot;one">' in evidence
    assert f'<source id="{source_id}">' not in evidence


def test_unknown_source_is_recorded_but_later_valid_source_can_support():
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "A supported claim.",
        "citations": ["missing-source", "valid-source"],
    }]

    result, scorer = _reference_precision(
        occurrences,
        {"valid-source": ["A supported claim."]},
    )

    assert result["precision"] == 1.0
    assert len(scorer.calls) == 1
    judgment = result["precision_judgments"][0]
    assert judgment["unavailable_sources"] == ["missing-source"]
    assert judgment["evaluated_sources"] == ["valid-source"]


def test_repeated_claim_occurrences_keep_distinct_citations_and_scores():
    occurrences, report = build_claim_occurrences(
        "query-7",
        [["A repeated claim."], ["A repeated claim."]],
        [["supporting-source"], ["wrong-source"]],
        deduplicate_claims="none",
    )

    assert report is None
    assert [item["claim_id"] for item in occurrences] == ["query-7:s0:c0", "query-7:s1:c0"]
    assert [item["citations"] for item in occurrences] == [["supporting-source"], ["wrong-source"]]

    result, _ = _reference_precision(
        occurrences,
        {
            "supporting-source": ["A repeated claim."],
            "wrong-source": ["An unrelated claim."],
        },
    )
    assert result["precision"] == 0.5
    assert [item["claim_id"] for item in result["precision_judgments"]] == [
        "query-7:s0:c0", "query-7:s1:c0",
    ]


def test_exact_dedup_keeps_first_occurrence_and_its_ordered_unique_citations():
    occurrences, report = build_claim_occurrences(
        "query-7",
        [["A repeated claim."], ["A repeated claim."]],
        [["source-a", "source-a", "source-b"], ["source-c"]],
        deduplicate_claims="exact",
    )

    assert len(occurrences) == 1
    assert occurrences[0]["claim_id"] == "query-7:s0:c0"
    assert occurrences[0]["citations"] == ["source-a", "source-b"]
    assert report["total_instances"] == 2
    assert report["after_dedup"] == 1


def test_joint_collection_is_rejected_before_model_construction():
    with patch("mirage.metrics.citef1.create_scorer") as create_scorer:
        with pytest.raises(ValueError, match="not supported for collection"):
            judge_inference_vlm(
                predicted_claims=[[]],
                predicted_contexts=["prediction"],
                scorer="mock",
                citation_evidence_mode="joint",
            )
    create_scorer.assert_not_called()


def test_collection_independent_mode_stops_after_first_supporting_source():
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "A video-supported claim.",
        "citations": ["video-a.mp4", "video-b.mp4", "video-c.mp4"],
    }]
    scorer = RecordingMediaScorer("video-b.mp4")

    with (
        patch("mirage.metrics.citef1.create_scorer", return_value=scorer),
        patch("mirage.metrics.citef1.os.path.exists", return_value=True),
        patch("mirage.scoring_functions._sanity_check_sources"),
    ):
        results = judge_inference_vlm(
            predicted_claims=[occurrences],
            predicted_contexts=["prediction context"],
            scorer="mock",
            return_all_judgments=True,
            citation_evidence_mode="independent",
        )

    assert results[0]["precision"] == 1.0
    assert [call["source"] for call in scorer.calls] == ["video-a.mp4", "video-b.mp4"]
    judgment = results[0]["precision_judgments"][0]
    assert judgment["evaluated_sources"] == ["video-a.mp4", "video-b.mp4"]
    assert judgment["skipped_sources"] == ["video-c.mp4"]


def test_f1_rejects_joint_collection_before_constructing_any_scorer():
    with patch("mirage.metrics.citef1.create_scorer") as create_scorer:
        with pytest.raises(ValueError, match="not supported for collection"):
            f1_score(
                predicted_contexts=["prediction"],
                predicted_claims=[[]],
                predicted_videos_to_sentences=[{}],
                reference_contexts=["reference"],
                reference_claims=[{}],
                reference_videos_to_claims=[{}],
                eval_type="collection",
                text_scorer="mock",
                video_scorer="mock",
                citation_evidence_mode="joint",
            )
    create_scorer.assert_not_called()


def _parse_common_args(argv):
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    with patch.object(sys, "argv", argv):
        return parse_args_with_config(parser)


def test_citation_evidence_mode_defaults_to_independent():
    args = _parse_common_args(["test"])
    assert args.citation_evidence_mode == "independent"


def test_citation_evidence_mode_loads_from_config_and_validates_choices():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as file:
        json.dump({"citation_evidence_mode": "joint"}, file)
        config_path = file.name
    try:
        args = _parse_common_args(["test", "--config", config_path])
        assert args.citation_evidence_mode == "joint"
    finally:
        os.unlink(config_path)

    with pytest.raises(SystemExit):
        _parse_common_args(["test", "--citation_evidence_mode", "pooled"])


@pytest.mark.parametrize("mode", ["independent", "joint"])
def test_output_filename_always_identifies_citation_evidence_mode(mode):
    filename = _build_output_filename(
        "predictions.json",
        "reference",
        "api",
        "cite_f1_scores",
        extra_flags={"citation_evidence_mode": mode},
    )
    assert f"citation_evidence_mode-{mode}" in filename
