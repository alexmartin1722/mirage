"""Focused tests for InfoF1 hypothesis/evidence direction isolation."""

import sys
from unittest.mock import MagicMock, patch


for _module in [
    "torch",
    "torch.nn",
    "torch.nn.functional",
    "vllm",
    "transformers",
    "qwen_vl_utils",
    "peft",
    "tqdm",
]:
    sys.modules.setdefault(_module, MagicMock())


from mirage.metrics.infof1 import f1_score, judge_inference_llm  # noqa: E402


def _judge(**kwargs):
    return judge_inference_llm(
        predicted_claims=[["pred transformed"]],
        predicted_contexts=["prediction text"],
        reference_claims=[["ref transformed"]],
        reference_contexts=["reference text"],
        eval_type="reference",
        scorer="API",
        **kwargs,
    )


def test_direction_specific_evidence_is_separate_from_transformed_hypotheses():
    with patch("mirage.metrics.infof1.create_scorer", return_value=object()), patch(
        "mirage.metrics.infof1._score_with_strategy", side_effect=[0.25, 0.5]
    ) as score:
        result = _judge(
            precision_verification_strategy="claim_window",
            recall_verification_strategy="sentence_window",
            precision_evidence_claims=[["ref original claim"]],
            precision_evidence_sentences=[["ref original sentence"]],
            recall_evidence_claims=[["pred original claim"]],
            recall_evidence_sentences=[["pred original sentence"]],
        )

    assert result == [{"precision": 0.25, "recall": 0.5}]
    precision_call, recall_call = score.call_args_list

    assert precision_call.kwargs["hypothesis_claims"] == ["pred transformed"]
    assert precision_call.kwargs["reference_claims"] == ["ref original claim"]
    assert precision_call.kwargs["reference_sentences"] == ["ref original sentence"]

    assert recall_call.kwargs["hypothesis_claims"] == ["ref transformed"]
    assert recall_call.kwargs["reference_claims"] == ["pred original claim"]
    assert recall_call.kwargs["reference_sentences"] == ["pred original sentence"]


def test_evidence_inputs_default_to_legacy_direction_targets():
    with patch("mirage.metrics.infof1.create_scorer", return_value=object()), patch(
        "mirage.metrics.infof1._score_with_strategy", side_effect=[1.0, 1.0]
    ) as score:
        _judge(
            precision_verification_strategy="paired",
            recall_verification_strategy="paired",
            predicted_sentences=[["pred legacy sentence"]],
            reference_sentences=[["ref legacy sentence"]],
        )

    precision_call, recall_call = score.call_args_list
    assert precision_call.kwargs["reference_claims"] == ["ref transformed"]
    assert precision_call.kwargs["reference_sentences"] == ["ref legacy sentence"]
    assert recall_call.kwargs["reference_claims"] == ["pred transformed"]
    assert recall_call.kwargs["reference_sentences"] == ["pred legacy sentence"]


def test_f1_score_forwards_direction_specific_evidence():
    evidence = {
        "precision_evidence_claims": [["ref original claim"]],
        "recall_evidence_claims": [["pred original claim"]],
        "precision_evidence_sentences": [["ref original sentence"]],
        "recall_evidence_sentences": [["pred original sentence"]],
    }
    with patch(
        "mirage.metrics.infof1.judge_inference_llm",
        return_value=[{"precision": 1.0, "recall": 1.0}],
    ) as judge:
        result = f1_score(
            predicted_claims=[["pred transformed"]],
            predicted_contexts=["prediction text"],
            reference_claims=[["ref transformed"]],
            reference_contexts=["reference text"],
            **evidence,
        )

    assert result[0]["f1"] == 1.0
    for name, value in evidence.items():
        assert judge.call_args.kwargs[name] == value
