import math

import pytest

from mirage.verdicts import (
    BinaryDecision,
    BinaryDecisionError,
    parse_generated_token,
    request_binary_decisions,
)


@pytest.mark.parametrize(
    ("text", "supported"),
    [
        ("yes", True),
        ("YES", True),
        ("  Yes\n", True),
        ("no", False),
        ("NO", False),
        ("\tNo  ", False),
        ("<response>yes</response>", True),
        (" <RESPONSE> No </RESPONSE> ", False),
        ("<response>yes<response>", True),
        ("<response> NO <response>", False),
    ],
)
def test_parse_generated_token_accepts_only_anchored_forms(text, supported):
    decision = parse_generated_token(text)
    assert decision.supported is supported
    assert decision.method == "generated_token"
    assert decision.status == "ok"
    assert decision.raw_text == text


@pytest.mark.parametrize(
    "value",
    [
        "",
        "maybe",
        "yesterday",
        "knowledge",
        "yes, because it is supported",
        "the answer is no",
        "yes no",
        "no ... yes",
        "yes.",
        "<response>yes",
        "yes</response>",
        "prefix <response>yes</response>",
        "<response>yes</response> suffix",
        None,
        1,
        True,
    ],
)
def test_parse_generated_token_rejects_prose_substrings_and_non_strings(value):
    with pytest.raises(BinaryDecisionError, match="Generated|Malformed"):
        parse_generated_token(value)


def test_parse_generated_token_records_attempts_and_method():
    decision = parse_generated_token("yes", attempts=3, method="backend_generated")
    assert decision.attempts == 3
    assert decision.method == "backend_generated"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"supported": 1, "method": "generated_token"},
        {"supported": True, "method": ""},
        {"supported": True, "method": "generated_token", "attempts": 0},
        {"supported": True, "method": "logits", "probability_yes": -0.1},
        {"supported": True, "method": "logits", "probability_yes": 1.1},
        {"supported": True, "method": "logits", "probability_yes": math.nan},
        {"supported": True, "method": "logits", "yes_logprob": math.nan},
        {"supported": True, "method": "logits", "logits_mode": "unknown"},
    ],
)
def test_binary_decision_rejects_invalid_fields(kwargs):
    with pytest.raises(BinaryDecisionError):
        BinaryDecision(**kwargs)


def test_binary_decision_to_dict_keeps_provenance_and_omits_absent_fields():
    decision = BinaryDecision(
        supported=True,
        method="logits",
        yes_logprob=-0.2,
        no_logprob=-1.7,
        probability_yes=0.8176,
        logit_margin=1.5,
        attempts=2,
    )
    assert decision.to_dict() == {
        "supported": True,
        "method": "logits",
        "status": "ok",
        "yes_logprob": -0.2,
        "no_logprob": -1.7,
        "probability_yes": 0.8176,
        "logit_margin": 1.5,
        "attempts": 2,
    }


class BinaryScorer:
    def __init__(self, results):
        self.results = results
        self.binary_calls = []
        self.raw_calls = []

    def score_binary(self, **kwargs):
        self.binary_calls.append(kwargs)
        return self.results

    def score(self, **kwargs):
        self.raw_calls.append(kwargs)
        raise AssertionError("score() must not run when score_binary() exists")


class LegacyScorer:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def score(self, **kwargs):
        self.calls.append(kwargs)
        return self.results


def test_request_prefers_score_binary_and_preserves_decisions():
    expected = [
        BinaryDecision(
            supported=True,
            method="logits",
            yes_logprob=-0.1,
            no_logprob=-2.0,
            probability_yes=0.87,
            logit_margin=1.9,
        )
    ]
    scorer = BinaryScorer(expected)
    actual = request_binary_decisions(
        scorer, prompts=["prompt"], system_prompt="system"
    )
    assert actual == expected
    assert len(scorer.binary_calls) == 1
    assert scorer.raw_calls == []


@pytest.mark.parametrize(
    ("raw", "supported", "method"),
    [
        (["yes"], True, "generated_token"),
        (["<response>no<response>"], False, "generated_token"),
        ([0.51], True, "native"),
        ([0.5], False, "native"),
        ([0.49], False, "native"),
    ],
)
def test_request_adapts_legacy_string_and_numeric_results(raw, supported, method):
    decisions = request_binary_decisions(LegacyScorer(raw), prompts=["prompt"])
    assert decisions[0].supported is supported
    assert decisions[0].method == method


@pytest.mark.parametrize("value", [math.nan, math.inf, -0.1, 1.1, True, None])
def test_request_rejects_invalid_native_results(value):
    with pytest.raises(BinaryDecisionError, match="batch index 0"):
        request_binary_decisions(LegacyScorer([value]), prompts=["prompt"])


@pytest.mark.parametrize("results", [[], ["yes", "no"]])
def test_request_enforces_exact_response_cardinality(results):
    with pytest.raises(BinaryDecisionError, match="wrong number"):
        request_binary_decisions(LegacyScorer(results), prompts=["prompt"])


@pytest.mark.parametrize(
    "results",
    ["yes", 0.8, None, iter(["yes"]), {"yes": True}, {"yes", "no"}],
)
def test_request_requires_a_sized_response_sequence(results):
    with pytest.raises(BinaryDecisionError, match="sequence"):
        request_binary_decisions(LegacyScorer(results), prompts=["prompt"])


def test_request_rejects_non_ok_backend_status():
    decision = BinaryDecision(
        supported=False,
        method="generated_token",
        status="malformed",
        raw_text="maybe",
    )
    with pytest.raises(BinaryDecisionError, match="non-ok status"):
        request_binary_decisions(BinaryScorer([decision]), prompts=["prompt"])


def test_request_can_use_explicit_expected_count():
    decisions = request_binary_decisions(
        LegacyScorer(["yes"]), expected_count=1, arbitrary="value"
    )
    assert decisions[0].supported is True


def test_request_requires_a_way_to_determine_expected_count():
    with pytest.raises(BinaryDecisionError, match="expected_count"):
        request_binary_decisions(LegacyScorer([]))
