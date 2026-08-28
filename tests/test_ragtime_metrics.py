"""Unit tests for grouped RAGTIME nugget metrics."""

from unittest.mock import patch

import pytest


from mirage.metrics.ragtime import (
    chunk_document_text,
    flatten_proxy_evidence,
    format_qa_variant,
    nugget_source_ids,
    normalize_nugget_groups,
    resolve_document_chunks,
    score_claims_joint_text_collection,
    score_claims_text_collection,
    score_grouped_cite_recall,
    score_grouped_info_recall,
    source_proxy_evidence,
)


SYSTEM_PROMPT = "Verify the claim."
USER_PROMPT = "claim=[PUT_CLAIM_HERE] ctx=[PUT_CONTEXT_HERE] evidence=[PUT_VERIFICATION_CONTEXT_HERE]"


class RecordingScorer:
    model_name = "mock"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.append(list(prompts))
        assert self.responses, "unexpected scorer call"
        response = self.responses.pop(0)
        assert len(response) == len(prompts)
        return response


class PremiseScorer:
    model_name = "mock"

    def __init__(self):
        self.calls = []

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.append(list(prompts))
        return [
            "yes" if "first premise" in prompt and "second premise" in prompt else "no"
            for prompt in prompts
        ]


def _groups(operator="OR"):
    return {
        "What happened?": {
            "operator": operator,
            "answers": [
                {"answer": "First answer.", "sources": ["doc-a"]},
                {"answer": "Second answer.", "sources": ["doc-b"]},
                {"answer": "Third answer.", "sources": ["doc-c"]},
            ],
        }
    }


def test_normalize_preserves_groups_answers_and_answer_specific_sources():
    normalized = normalize_nugget_groups({
        "  Which result?  ": [
            "and",
            {
                "  Answer A  ": ["doc-1", "doc-1", "no-reference-doc"],
                "Answer B": ["doc-2"],
            },
        ]
    })

    assert normalized == {
        "Which result?": {
            "operator": "AND",
            "answers": [
                {"answer": "Answer A", "sources": ["doc-1"]},
                {"answer": "Answer B", "sources": ["doc-2"]},
            ],
        }
    }


def test_lossy_pooled_source_schema_is_rejected():
    with pytest.raises(ValueError, match="pooled sources"):
        normalize_nugget_groups({"Question?": {"sources": ["doc-1"]}})


def test_blank_answer_is_not_scored_but_its_collection_sources_are_retained():
    normalized = normalize_nugget_groups({
        "Question?": [
            "OR",
            {
                "Accepted answer": ["answer-doc"],
                "": ["unattributed-doc", "answer-doc"],
            },
        ]
    })

    assert normalized["Question?"]["answers"] == [
        {"answer": "Accepted answer", "sources": ["answer-doc"]},
    ]
    assert normalized["Question?"]["unattributed_sources"] == [
        "unattributed-doc", "answer-doc",
    ]
    assert flatten_proxy_evidence(normalized) == [
        "Question: Question?\nAnswer: Accepted answer",
    ]
    assert source_proxy_evidence(normalized) == {
        "answer-doc": ["Question: Question?\nAnswer: Accepted answer"],
    }
    assert nugget_source_ids(normalized) == ["answer-doc", "unattributed-doc"]


def test_group_with_only_blank_answers_fails_loudly():
    with pytest.raises(ValueError, match="non-empty answer"):
        normalize_nugget_groups({"Question?": ["OR", {"": ["doc"]}]})


def test_proxy_format_and_flattening_are_deterministic():
    assert format_qa_variant(" What   happened? ", " A thing. ") == (
        "Question: What happened?\nAnswer: A thing."
    )
    assert flatten_proxy_evidence(_groups())[0] == (
        "Question: What happened?\nAnswer: First answer."
    )


def test_answer_specific_source_views_do_not_union_variants():
    groups = _groups()
    assert nugget_source_ids(groups) == ["doc-a", "doc-b", "doc-c"]
    proxies = source_proxy_evidence(groups)
    assert "First answer" in proxies["doc-a"][0]
    assert "Second answer" not in proxies["doc-a"][0]
    assert "Second answer" in proxies["doc-b"][0]


def test_document_chunking_covers_tail_and_overlaps_boundaries():
    text = "a" * 15 + " " + "b" * 15 + " " + "TAIL"
    chunks = chunk_document_text(text, chunk_chars=20, overlap_chars=5)
    assert len(chunks) > 1
    assert "TAIL" in chunks[-1]
    assert any(set(left[-5:]) & set(right[:5]) for left, right in zip(chunks, chunks[1:]))

    resolved, missing = resolve_document_chunks(
        ["present", "missing"], {"present": text}, 20, 5,
    )
    assert resolved["present"] == chunks
    assert missing == ["missing"]


def test_info_or_scores_one_group_and_short_circuits_remaining_variants():
    scorer = RecordingScorer(["no"], ["yes"])
    score, judgments = score_grouped_info_recall(
        _groups(),
        "prediction",
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )

    assert score == 1.0
    assert len(scorer.calls) == 2
    assert judgments[0]["supported"] is True
    assert [item["supported"] for item in judgments[0]["variant_judgments"]] == [False, True]
    assert [item["answer"] for item in judgments[0]["skipped_variants"]] == ["Third answer."]


def test_info_and_counts_each_answer_as_a_separate_denominator_item():
    scorer = RecordingScorer(["yes"], ["no"], ["no"])
    score, judgments = score_grouped_info_recall(
        _groups(operator="AND"),
        "prediction",
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )

    assert score == pytest.approx(1 / 3)
    assert len(scorer.calls) == 3
    assert len(judgments) == 3
    assert [item["supported"] for item in judgments] == [True, False, False]
    assert judgments[0]["denominator_id"].endswith("::answer:0")
    assert judgments[2]["variant_judgments"][0]["answer"] == "Third answer."


def test_info_strategy_receives_prediction_evidence_not_answer_sources():
    with patch(
        "mirage.metrics.ragtime._score_with_strategy",
        return_value=(1.0, [{"claim": "ignored", "supported": True}]),
    ) as score:
        score_grouped_info_recall(
            {"Q?": {"operator": "OR", "answers": [{"answer": "A", "sources": ["doc"]}]}},
            "prediction text",
            object(),
            SYSTEM_PROMPT,
            USER_PROMPT,
            verification_strategy="claim_window",
            prediction_claims=["original prediction claim"],
            prediction_sentences=["original prediction sentence"],
        )

    assert score.call_args.kwargs["strategy"] == "claim_window"
    assert score.call_args.kwargs["reference_context"] == "prediction text"
    assert score.call_args.kwargs["reference_claims"] == ["original prediction claim"]
    assert score.call_args.kwargs["reference_sentences"] == ["original prediction sentence"]


def test_info_recall_scores_every_transformed_reference_hypothesis():
    groups = {
        "When and where?": {
            "operator": "OR",
            "answers": [{"answer": "It happened then.", "sources": ["doc-a"]}],
        }
    }
    with patch(
        "mirage.metrics.ragtime._score_with_strategy",
        return_value=(0.5, [
            {"claim": "The event happened at 1:50.", "supported": True},
            {"claim": "The event happened downtown.", "supported": False},
        ]),
    ) as score_call:
        score, judgments = score_grouped_info_recall(
            groups,
            "prediction text",
            object(),
            SYSTEM_PROMPT,
            USER_PROMPT,
            reference_hypothesis_claims=[[
                "The event happened at 1:50.",
                "The event happened downtown.",
            ]],
            return_all_judgments=True,
        )

    assert score == 0.0
    assert score_call.call_args.kwargs["hypothesis_claims"] == [
        "The event happened at 1:50.",
        "The event happened downtown.",
    ]
    variant = judgments[0]["variant_judgments"][0]
    assert variant["claim"] == "Question: When and where?\nAnswer: It happened then."
    assert variant["scoring_claims"] == score_call.call_args.kwargs["hypothesis_claims"]
    assert [item["supported"] for item in variant["claim_judgments"]] == [True, False]


def test_info_recall_explicit_none_transform_preserves_legacy_score_and_shape():
    implicit = score_grouped_info_recall(
        _groups(operator="AND"),
        "prediction",
        RecordingScorer(["yes"], ["no"], ["yes"]),
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )
    explicit = score_grouped_info_recall(
        _groups(operator="AND"),
        "prediction",
        RecordingScorer(["yes"], ["no"], ["yes"]),
        SYSTEM_PROMPT,
        USER_PROMPT,
        reference_hypothesis_claims=None,
        return_all_judgments=True,
    )

    assert explicit == implicit
    assert all(
        "scoring_claims" not in item["variant_judgments"][0]
        for item in explicit[1]
    )


def test_cite_recall_keeps_each_answer_variants_sources_isolated():
    scorer = RecordingScorer(["no"], ["yes"])
    score, judgments = score_grouped_cite_recall(
        _groups(),
        {"doc-a": ["sentence from A"], "doc-b": ["sentence from B"]},
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )

    assert score == 1.0
    assert len(scorer.calls) == 2
    assert "sentence from A" in scorer.calls[0][0]
    assert "sentence from B" not in scorer.calls[0][0]
    assert "sentence from B" in scorer.calls[1][0]
    assert "sentence from A" not in scorer.calls[1][0]
    variants = judgments[0]["variant_judgments"]
    assert variants[0]["available_sources"] == ["doc-a"]
    assert variants[1]["available_sources"] == ["doc-b"]
    assert variants[0]["decision_trace"][0]["source_id"] == "doc-a"
    assert variants[1]["decision_trace"][0]["source_id"] == "doc-b"
    assert judgments[0]["skipped_variants"][0]["sources"] == ["doc-c"]


def test_cite_recall_scores_every_transformed_reference_hypothesis():
    groups = {
        "What happened?": {
            "operator": "OR",
            "answers": [{"answer": "An event.", "sources": ["doc-a"]}],
        }
    }
    returned_judgments = [
        {"claim": "The event began.", "supported": True, "decision_trace": []},
        {"claim": "The event ended.", "supported": False, "decision_trace": []},
    ]
    with patch(
        "mirage.metrics.ragtime.score_claims_sentences",
        return_value=(0.5, returned_judgments),
    ) as score_call:
        score, judgments = score_grouped_cite_recall(
            groups,
            {"doc-a": ["The cited sentence."]},
            object(),
            SYSTEM_PROMPT,
            USER_PROMPT,
            reference_hypothesis_claims=[["The event began.", "The event ended."]],
            return_all_judgments=True,
        )

    assert score == 0.0
    assert score_call.call_args.kwargs["hypothesis_claims"] == [
        "The event began.", "The event ended.",
    ]
    assert len(score_call.call_args.kwargs["sentences_from_prediction"]) == 2
    variant = judgments[0]["variant_judgments"][0]
    assert variant["scoring_claims"] == ["The event began.", "The event ended."]
    assert variant["claim_judgments"] == returned_judgments


def test_cite_recall_never_composes_separate_same_source_sentences():
    groups = {
        "What combined fact happened?": {
            "operator": "OR",
            "answers": [{"answer": "Combined answer", "sources": ["doc-a"]}],
        }
    }
    scorer = PremiseScorer()
    score, judgments = score_grouped_cite_recall(
        groups,
        {
            "doc-a": [
                {
                    "occurrence_id": "topic:s3",
                    "sentence_index": 3,
                    "sentence": "Only the first premise is here.",
                },
                {
                    "occurrence_id": "topic:s7",
                    "sentence_index": 7,
                    "sentence": "Only the second premise is here.",
                },
            ]
        },
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )

    assert score == 0.0
    assert len(scorer.calls) == 2
    assert all(len(batch) == 1 for batch in scorer.calls)
    variant = judgments[0]["variant_judgments"][0]
    assert [item["occurrence_id"] for item in variant["evaluated_evidence"]] == [
        "topic:s3", "topic:s7",
    ]
    assert {item["source_id"] for item in variant["decision_trace"]} == {"doc-a"}


def test_cite_recall_complete_sentence_supports_with_occurrence_provenance():
    groups = {
        "What combined fact happened?": {
            "operator": "OR",
            "answers": [{"answer": "Combined answer", "sources": ["doc-a"]}],
        }
    }
    scorer = PremiseScorer()
    score, judgments = score_grouped_cite_recall(
        groups,
        {
            "doc-a": [
                {
                    "occurrence_id": "topic:s1",
                    "sentence_index": 1,
                    "sentence": "The first premise and second premise are both here.",
                },
                {
                    "occurrence_id": "topic:s5",
                    "sentence_index": 5,
                    "sentence": "This duplicate source occurrence is later.",
                },
            ]
        },
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )

    assert score == 1.0
    assert len(scorer.calls) == 1
    variant = judgments[0]["variant_judgments"][0]
    assert variant["evaluated_evidence"][0]["occurrence_id"] == "topic:s1"
    assert variant["decision_trace"][0]["sentence_index"] == 1
    assert variant["skipped_evidence"][0]["occurrence_id"] == "topic:s5"


def test_cite_and_counts_each_answer_as_a_separate_denominator_item():
    scorer = RecordingScorer(["yes"], ["no"], ["yes"])
    score, judgments = score_grouped_cite_recall(
        _groups(operator="AND"),
        {
            "doc-a": ["sentence A"],
            "doc-b": ["sentence B"],
            "doc-c": ["sentence C"],
        },
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )

    assert score == pytest.approx(2 / 3)
    assert len(judgments) == 3
    assert [item["supported"] for item in judgments] == [True, False, True]


def test_cite_variant_without_cited_sentences_makes_no_model_call():
    scorer = RecordingScorer()
    score, judgments = score_grouped_cite_recall(
        {"Q?": {"operator": "OR", "answers": [{"answer": "A", "sources": ["missing"]}]}},
        {},
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )
    assert score == 0.0
    assert scorer.calls == []
    assert judgments[0]["variant_judgments"][0]["missing_sources"] == ["missing"]


def test_text_collection_uses_independent_chunks_and_real_early_stop():
    scorer = RecordingScorer(["yes", "no"], ["yes"])
    score, judgments = score_claims_text_collection(
        ["claim one", "claim two"],
        {"source-1": ["chunk one"], "source-2": ["chunk two"], "source-empty": []},
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )

    assert score == 1.0
    assert len(scorer.calls) == 2
    assert "chunk one" in scorer.calls[0][0]
    assert "chunk one" in scorer.calls[0][1]
    assert "chunk two" in scorer.calls[1][0]
    first_evidence = judgments[0]["evaluated_evidence"][0]
    assert {
        key: first_evidence[key]
        for key in ("source_id", "chunk_index", "supported")
    } == {"source_id": "source-1", "chunk_index": 0, "supported": True}
    assert first_evidence["decision_trace"][0]["decision"]["raw_text"] == "yes"
    assert judgments[0]["skipped_evidence"] == [
        {"source_id": "source-2", "chunk_index": 0}
    ]
    assert judgments[1]["evaluated_evidence"][-1]["source_id"] == "source-2"
    assert judgments[0]["empty_sources"] == ["source-empty"]


def test_empty_text_collection_scores_zero_without_model_calls():
    scorer = RecordingScorer()
    score, judgments = score_claims_text_collection(
        ["claim"],
        {"empty": ["  "]},
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        return_all_judgments=True,
    )
    assert score == 0.0
    assert scorer.calls == []
    assert judgments[0]["empty_sources"] == ["empty"]


def test_joint_text_collection_separates_and_combines_cited_sources():
    scorer = RecordingScorer(["yes"])
    score, judgments = score_claims_joint_text_collection(
        ["combined claim"],
        {"source-1": ["first premise"], "source-2": ["second premise"]},
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        max_context_chars=1000,
        return_all_judgments=True,
    )

    assert score == 1.0
    prompt = scorer.calls[0][0]
    assert '<source id="source-1" chunk="0">' in prompt
    assert '<source id="source-2" chunk="0">' in prompt
    assert "first premise" in prompt and "second premise" in prompt
    assert len(judgments[0]["evaluated_windows"]) == 1


def test_joint_text_collection_bounds_context_without_dropping_tail():
    scorer = RecordingScorer(["no"], ["yes"])
    score, judgments = score_claims_joint_text_collection(
        ["tail claim"],
        {"source": ["a" * 35 + "TAIL"]},
        scorer,
        SYSTEM_PROMPT,
        USER_PROMPT,
        max_context_chars=75,
        return_all_judgments=True,
    )

    assert score == 1.0
    assert len(scorer.calls) == 2
    assert all(
        1 <= len(call[0].split("evidence=", 1)[1]) <= 75
        for call in scorer.calls
    )
    assert "TAIL" in scorer.calls[-1][0]
    assert len(judgments[0]["evaluated_windows"]) == 2
