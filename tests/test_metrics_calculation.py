"""
Tests for mirage/metrics/infof1.py and mirage/metrics/citef1.py

Covers:
  infof1.judge_inference_llm  — precision + recall via text scoring
  infof1.judge_inference_vlm  — precision via video collection scoring
  citef1.judge_inference_llm  — citation precision (ref claims from videos)
                                + recall via sentence groups
  citef1.judge_inference_vlm  — precision with bug regression tests
  infof1/citef1 F1 computation — correct formula and P=R=0 edge case

No GPU or LLM calls are made; all scorer calls are replaced by MockScorer.
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

for _mod in ["torch", "torch.nn", "torch.nn.functional",
             "vllm", "transformers", "qwen_vl_utils", "peft", "tqdm"]:
    sys.modules.setdefault(_mod, MagicMock())

from mirage.metrics.infof1 import (          # noqa: E402
    judge_inference_llm as infof1_judge_llm,
    judge_inference_vlm as infof1_judge_vlm,
    f1_score              as infof1_f1_score,
)
from mirage.metrics.citef1 import (          # noqa: E402
    judge_inference_llm as citef1_judge_llm,
    judge_inference_vlm as citef1_judge_vlm,
)

_SYS  = "You are a fact-checker."
_TEXT = "[PUT_CLAIM_HERE] | ctx: [PUT_CONTEXT_HERE] | ref: [PUT_VERIFICATION_CONTEXT_HERE]"
_VID  = "[PUT_CLAIM_HERE] | ctx: [PUT_CONTEXT_HERE]"


class MockScorer:
    model_name = "mock"

    def __init__(self, *response_batches):
        self._queue = list(response_batches)

    def score(self, prompts, context_path=None, system_prompt=None):
        assert self._queue, "MockScorer ran out of batches"
        batch = self._queue.pop(0)
        assert len(batch) == len(prompts), (
            f"Batch size mismatch: expected {len(prompts)}, got {len(batch)}"
        )
        return list(batch)

    @property
    def batches_remaining(self):
        return len(self._queue)


# ---------------------------------------------------------------------------
# infof1.judge_inference_llm
# ---------------------------------------------------------------------------

class TestInfoF1JudgeLLM(unittest.TestCase):
    """
    Two score() calls per topic: first scores pred_claims for precision,
    then ref_claims for recall.
    """

    def _run(self, pred_claims, ref_claims, mock_batches):
        mock_model = MockScorer(*mock_batches)
        with patch("mirage.metrics.infof1.create_scorer", return_value=mock_model):
            return infof1_judge_llm(
                predicted_claims=[pred_claims],
                predicted_contexts=["pred text"],
                reference_claims=[ref_claims],
                reference_contexts=["ref text"],
                eval_type="reference",
                scorer="API",
                api_config={},
            )

    def test_perfect_precision_and_recall(self):
        results = self._run(["p_A", "p_B"], ["r_A", "r_B"],
                            [["yes", "yes"], ["yes", "yes"]])
        self.assertAlmostEqual(results[0]["precision"], 1.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_zero_precision_full_recall(self):
        results = self._run(["p_A", "p_B"], ["r_A"],
                            [["no", "no"], ["yes"]])
        self.assertAlmostEqual(results[0]["precision"], 0.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_half_precision_full_recall(self):
        results = self._run(["p_A", "p_B"], ["r_A"],
                            [["yes", "no"], ["yes"]])
        self.assertAlmostEqual(results[0]["precision"], 0.5)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_multiple_topics_are_independent(self):
        mock_model = MockScorer(
            ["yes", "yes"],  # topic 1 precision
            ["yes"],         # topic 1 recall
            ["no"],          # topic 2 precision
            ["yes", "yes"],  # topic 2 recall
        )
        with patch("mirage.metrics.infof1.create_scorer", return_value=mock_model):
            results = infof1_judge_llm(
                predicted_claims=[["p_A", "p_B"], ["p_C"]],
                predicted_contexts=["ctx1", "ctx2"],
                reference_claims=[["r_A"], ["r_B", "r_C"]],
                reference_contexts=["ref1", "ref2"],
                eval_type="reference",
                scorer="API",
                api_config={},
            )
        self.assertAlmostEqual(results[0]["precision"], 1.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)
        self.assertAlmostEqual(results[1]["precision"], 0.0)
        self.assertAlmostEqual(results[1]["recall"],    1.0)


# ---------------------------------------------------------------------------
# infof1.judge_inference_vlm
# ---------------------------------------------------------------------------

class TestInfoF1JudgeVLM(unittest.TestCase):
    """
    Checks predicted claims against reference videos; returns only precision.
    predicted_claims is a list of claim-string lists (one per topic).
    """

    def _run(self, pred_claims_list, ref_videos_list, mock_batches):
        mock_model = MockScorer(*mock_batches)
        with patch("mirage.metrics.infof1.create_scorer", return_value=mock_model), \
             patch("mirage.scoring_functions._sanity_check_sources"):
            return infof1_judge_vlm(
                predicted_claims=pred_claims_list,
                predicted_contexts=["ctx"] * len(pred_claims_list),
                reference_videos=ref_videos_list,
                scorer="API",
                api_config={},
            )

    def test_all_claims_supported(self):
        results = self._run([["A", "B"]], [["v1.mp4"]], [["yes", "yes"]])
        self.assertAlmostEqual(results[0]["precision"], 1.0)

    def test_no_claims_supported(self):
        results = self._run([["A", "B"]], [["v1.mp4"]], [["no", "no"]])
        self.assertAlmostEqual(results[0]["precision"], 0.0)

    def test_half_claims_supported(self):
        results = self._run([["A", "B"]], [["v1.mp4"]], [["yes", "no"]])
        self.assertAlmostEqual(results[0]["precision"], 0.5)

    def test_returns_only_precision_key(self):
        results = self._run([["A"]], [["v1.mp4"]], [["yes"]])
        self.assertIn("precision", results[0])
        self.assertNotIn("recall", results[0])


# ---------------------------------------------------------------------------
# citef1.judge_inference_llm
# ---------------------------------------------------------------------------

class TestCiteF1JudgeLLM(unittest.TestCase):
    """
    Precision: builds a synthetic reference from ref_videos_to_claims
    ("Claims from <video>: c1. c2.") and calls score_claims_reference.

    Recall: builds sentence groups from pred_videos_to_sentences and
    calls score_claims_sentences (one batch per ref claim).
    """

    def _run(self, pred_claims, pred_videos_to_sents,
             ref_claims, ref_videos_to_claims, mock_batches):
        mock_model = MockScorer(*mock_batches)
        with patch("mirage.metrics.citef1.create_scorer", return_value=mock_model):
            return citef1_judge_llm(
                predicted_claims=[pred_claims],
                predicted_contexts=["article text"],
                predicted_videos_to_sentences=[pred_videos_to_sents],
                reference_claims=[ref_claims],
                reference_contexts=["reference text"],
                reference_videos_to_claims=[ref_videos_to_claims],
                eval_type="reference",
                scorer="API",
                api_config={},
            )

    def test_full_precision_and_recall(self):
        # Precision: pred_claim_A checked against "Claims from v1.mp4: r1. r2."
        # Recall: ref_claim_1 checked against sentences from v1.mp4
        results = self._run(
            pred_claims={"pred_claim_A": ["v1.mp4"]},
            pred_videos_to_sents={"v1.mp4": ["sentence_1", "sentence_2"]},
            ref_claims={"ref_claim_1": ["v1.mp4"]},
            ref_videos_to_claims={"v1.mp4": ["ref_claim_1", "ref_claim_2"]},
            mock_batches=[["yes"], ["yes"]],
        )
        self.assertAlmostEqual(results[0]["precision"], 1.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_zero_precision_full_recall(self):
        results = self._run(
            pred_claims={"pred_claim_A": ["v1.mp4"]},
            pred_videos_to_sents={"v1.mp4": ["sentence_1"]},
            ref_claims={"ref_claim_1": ["v1.mp4"]},
            ref_videos_to_claims={"v1.mp4": ["ref_claim_1"]},
            mock_batches=[["no"], ["yes"]],
        )
        self.assertAlmostEqual(results[0]["precision"], 0.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_video_with_no_reference_claims_excluded_from_precision(self):
        # Cited video not in ref_videos_to_claims → reference_context is just
        # "Claims from v_unknown.mp4: ." (no real claims).
        # v1.mp4 has no sentences in pred_videos_to_sents → recall call gets
        # empty prompts, so the recall batch is [].
        results = self._run(
            pred_claims={"pred_claim_A": ["v_unknown.mp4"]},
            pred_videos_to_sents={},
            ref_claims={"ref_claim_1": ["v1.mp4"]},
            ref_videos_to_claims={},  # v_unknown not mapped
            # The unresolved precision citation makes no model call; only the
            # unchanged recall path sends its empty batch to the scorer.
            mock_batches=[[]],
        )
        self.assertAlmostEqual(results[0]["precision"], 0.0)
        self.assertAlmostEqual(results[0]["recall"],    0.0)


# ---------------------------------------------------------------------------
# citef1.judge_inference_vlm — precision bug regression
# ---------------------------------------------------------------------------

class TestCiteF1JudgeVLMPrecision(unittest.TestCase):
    """
    Regression tests for the precision bug in citef1.judge_inference_vlm.

    BUG: score_claims_collection returns a proportion (0–1) but was summed
    across videos as if it were a count, deflating precision by ~claims/video.
    A claim citing two supportive videos could push precision above 1.0.

    FIX: return_all_judgments=True gives per-claim verdicts; a set prevents
    double-counting across videos.
    """

    def _run(self, pred_claims_dict, mock_batches, existing_videos=None):
        if existing_videos is None:
            existing_videos = {v for vids in pred_claims_dict.values() for v in vids}
        mock_model = MockScorer(*mock_batches)
        with patch("mirage.metrics.citef1.create_scorer", return_value=mock_model), \
             patch("mirage.metrics.citef1.os.path.exists",
                   side_effect=lambda p: p in existing_videos), \
             patch("mirage.scoring_functions._sanity_check_sources"):
            results = citef1_judge_vlm(
                predicted_claims=[pred_claims_dict],
                predicted_contexts=["article text"],
                scorer="API",
                api_config={},
            )
        return results[0]["precision"]

    def test_all_claims_one_video_all_supported(self):
        # OLD: score=1.0 → total=1.0 → 1.0/4 = 0.25   ← wrong
        # NEW: supported={A,B,C,D} → 4/4 = 1.0         ← correct
        pred = {"A": ["v1.mp4"], "B": ["v1.mp4"], "C": ["v1.mp4"], "D": ["v1.mp4"]}
        self.assertAlmostEqual(self._run(pred, [["yes", "yes", "yes", "yes"]]), 1.0)

    def test_deflation_bug_fixed(self):
        # OLD: score=0.5 → total=0.5 → 0.5/4 = 0.125  ← wrong
        # NEW: supported={A,B} → 2/4 = 0.5             ← correct
        pred = {"A": ["v1.mp4"], "B": ["v1.mp4"], "C": ["v1.mp4"], "D": ["v1.mp4"]}
        self.assertAlmostEqual(self._run(pred, [["yes", "yes", "no", "no"]]), 0.5)

    def test_double_counting_bug_fixed(self):
        # OLD: 1.0 + 1.0 = 2.0 → 2.0/1 = 2.0          ← > 1, wrong
        # NEW: supported={A} → 1/1 = 1.0               ← correct
        pred = {"A": ["v1.mp4", "v2.mp4"]}
        self.assertAlmostEqual(self._run(pred, [["yes"], ["yes"]]), 1.0)

    def test_claim_supported_only_by_second_video(self):
        pred = {"A": ["v1.mp4", "v2.mp4"]}
        self.assertAlmostEqual(self._run(pred, [["no"], ["yes"]]), 1.0)

    def test_no_claims_supported(self):
        pred = {"A": ["v1.mp4"], "B": ["v2.mp4"]}
        self.assertAlmostEqual(self._run(pred, [["no"], ["no"]]), 0.0)

    def test_partial_support_across_videos(self):
        pred = {"A": ["v1.mp4"], "B": ["v2.mp4"]}
        self.assertAlmostEqual(self._run(pred, [["yes"], ["no"]]), 0.5)

    def test_missing_video_skipped(self):
        pred = {"A": ["v1.mp4"], "B": ["v2.mp4"]}
        self.assertAlmostEqual(
            self._run(pred, [["yes"]], existing_videos={"v1.mp4"}), 0.5)


# ---------------------------------------------------------------------------
# F1 computation (infof1.f1_score)
# ---------------------------------------------------------------------------

class TestF1Computation(unittest.TestCase):
    """
    Tests the F1 = 2*P*R / (P+R) formula and the P=R=0 guard,
    independent of any scorer by patching judge_inference_llm directly.
    """

    def _f1(self, precision, recall):
        with patch("mirage.metrics.infof1.judge_inference_llm",
                   return_value=[{"precision": precision, "recall": recall}]):
            results = infof1_f1_score(
                predicted_claims=[["p"]],
                predicted_contexts=["ctx"],
                reference_claims=[["r"]],
                reference_contexts=["ref"],
                eval_type="reference",
                text_scorer="API",
                api_config={},
            )
        return results[0]

    def test_zero_precision_and_recall_gives_zero_f1(self):
        # Guard against division by zero
        result = self._f1(0.0, 0.0)
        self.assertAlmostEqual(result["f1"], 0.0)

    def test_perfect_scores(self):
        result = self._f1(1.0, 1.0)
        self.assertAlmostEqual(result["f1"], 1.0)

    def test_half_precision_full_recall(self):
        # F1 = 2*(0.5*1.0)/(0.5+1.0) = 1.0/1.5 = 2/3
        result = self._f1(0.5, 1.0)
        self.assertAlmostEqual(result["f1"], 2 / 3)

    def test_equal_precision_and_recall(self):
        # F1 = P when P == R
        result = self._f1(0.6, 0.6)
        self.assertAlmostEqual(result["f1"], 0.6)

    def test_result_contains_all_keys(self):
        result = self._f1(0.8, 0.9)
        for key in ("precision", "recall", "f1"):
            self.assertIn(key, result)


if __name__ == "__main__":
    unittest.main()
