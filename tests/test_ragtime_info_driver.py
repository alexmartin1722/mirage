"""RAGTIME InfoF1 reference/collection routing regressions."""

import json
from unittest.mock import patch

from infof1_ragtime import InfoF1, parse_args
from mirage.metrics.ragtime import flatten_proxy_evidence
from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
)


class RecordingScorer:
    model_name = "mock"

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.append({"prompts": list(prompts), "system_prompt": system_prompt})
        response = self.responses.pop(0)
        assert len(response) == len(prompts)
        return response


def _groups():
    return {
        "Which award?": {
            "operator": "OR",
            "answers": [
                {"answer": "The Turing Award", "sources": ["doc-a"]},
                {"answer": "An alternative award", "sources": ["doc-b"]},
            ],
        }
    }


def _compute(metric, scorer, eval_type, **overrides):
    groups = _groups()
    proxy_claims = flatten_proxy_evidence(groups)
    kwargs = {
        "predictions": ["Hinton received the Turing Award."],
        "references": [
            "Question: Which award?\nAccepted answers (OR):\n"
            "- The Turing Award\n- An alternative award"
        ],
        "predicted_claims": [["Hinton received the Turing Award."]],
        "reference_claims": [proxy_claims],
        "reference_claim_groups": [groups],
        "eval_type": eval_type,
        "text_scorer": "mock",
        "predicted_claim_contexts": [""],
        "reference_claim_contexts": [""],
        "predicted_sentences": [["Hinton received the Turing Award."]],
        "precision_evidence_claims": [proxy_claims],
        "precision_evidence_sentences": [proxy_claims],
        "recall_evidence_claims": [["Hinton received the Turing Award."]],
        "recall_evidence_sentences": [["Hinton received the Turing Award."]],
        "precision_system_prompt": CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
        "precision_user_prompt": CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
        "recall_system_prompt": RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
        "recall_user_prompt": RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
        "return_all_judgments": True,
    }
    kwargs.update(overrides)
    with patch("infof1_ragtime.create_scorer", return_value=scorer):
        return metric._compute(**kwargs)


def test_reference_info_uses_qa_proxy_for_precision_and_grouped_or_recall():
    scorer = RecordingScorer(["yes"], ["no"], ["yes"])
    scores = _compute(InfoF1(), scorer, "reference")

    assert scores[0]["precision"] == 1.0
    assert scores[0]["recall"] == 1.0
    assert len(scores[0]["recall_judgments"]) == 1
    assert len(scores[0]["recall_judgments"][0]["variant_judgments"]) == 2
    assert "Accepted answers (OR)" in scorer.calls[0]["prompts"][0]
    assert "Question: Which award?" in scorer.calls[1]["prompts"][0]
    assert "Question: Which award?" in scorer.calls[2]["prompts"][0]


def test_collection_info_uses_raw_gold_document_text_and_same_grouped_recall():
    scorer = RecordingScorer(["yes"], ["yes"])
    scores = _compute(
        InfoF1(), scorer, "collection",
        relevant_text_sources=[{"doc-a": ["RAW GOLD DOCUMENT FACT"]}],
    )

    assert scores[0]["precision"] == 1.0
    assert scores[0]["recall"] == 1.0
    precision_prompt = scorer.calls[0]["prompts"][0]
    assert "RAW GOLD DOCUMENT FACT" in precision_prompt
    assert "Accepted answers (OR)" not in precision_prompt
    assert "Hinton received the Turing Award" in scorer.calls[1]["prompts"][0]


def test_collection_info_requires_explicit_text_sources():
    scorer = RecordingScorer()
    try:
        _compute(InfoF1(), scorer, "collection", relevant_text_sources=None)
    except ValueError as error:
        assert "relevant_text_sources" in str(error)
    else:
        raise AssertionError("collection scoring accepted missing document evidence")


def test_config_can_supply_batch_input_and_distinct_missing_policies(
    tmp_path, monkeypatch,
):
    config_path = tmp_path / "ragtime.json"
    config_path.write_text(json.dumps({
        "preds_dir": "predictions",
        "reference": "reference.json",
        "eval_type": "collection",
        "missing_gold_document_policy": "error",
        "missing_cited_document_policy": "warn",
    }))
    monkeypatch.setattr(
        "sys.argv", ["infof1_ragtime.py", "--config", str(config_path)],
    )

    args = parse_args()

    assert args.preds_dir == "predictions"
    assert args.prediction is None
    assert args.missing_gold_document_policy == "error"
    assert args.missing_cited_document_policy == "warn"
