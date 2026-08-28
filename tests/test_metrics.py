"""
Unit tests for mirage metrics and scoring functions.

All tests use MockScorer — no LLM or VLM calls are made and no GPU is needed.

Coverage:
  - score_claims_reference       (scoring_functions.py)
  - score_claims_collection      (scoring_functions.py)
  - judge_inference_vlm          (metrics/citef1.py)  ← precision bug regression tests
  - judge_inference_llm          (metrics/infof1.py)
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Stub out heavy native dependencies before any mirage import.
# 'from vllm import LLM, SamplingParams' resolves to attributes on the mock,
# so no ImportError is raised and no GPU is touched.
# ---------------------------------------------------------------------------
for _mod in [
    "torch", "torch.nn", "torch.nn.functional",
    "vllm",
    "transformers",
    "qwen_vl_utils",
    "peft",
    "tqdm",
]:
    sys.modules.setdefault(_mod, MagicMock())

from mirage.scoring_functions import (       # noqa: E402
    score_claims_reference,
    score_claims_collection,
)
from mirage.metrics.citef1 import judge_inference_vlm as citef1_judge_vlm  # noqa: E402
from mirage.metrics.infof1 import judge_inference_llm as infof1_judge_llm  # noqa: E402
from mirage.verdicts import BinaryDecisionError  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Minimal prompt templates with all placeholders the scoring functions need.
_SYS  = "You are a fact-checker."
_TEXT = "[PUT_CLAIM_HERE] | context: [PUT_CONTEXT_HERE] | ref: [PUT_VERIFICATION_CONTEXT_HERE]"
_VID  = "[PUT_CLAIM_HERE] | context: [PUT_CONTEXT_HERE]"


class MockScorer:
    """
    Deterministic stand-in for any scorer class.

    Pass response batches as positional arguments; each batch is a list of
    strings consumed in order by successive score() calls.

        scorer = MockScorer(["yes", "no"], ["yes"])
        scorer.score(["p1", "p2"])   # → ["yes", "no"]
        scorer.score(["p3"])         # → ["yes"]

    Asserts that batch sizes match the number of prompts so mismatches are
    caught immediately rather than producing silently wrong scores.
    """

    model_name = "mock"

    def __init__(self, *response_batches):
        self._queue = list(response_batches)

    def score(self, prompts, context_path=None, system_prompt=None):
        assert self._queue, (
            "MockScorer ran out of pre-configured response batches — "
            "the code under test made more score() calls than expected."
        )
        batch = self._queue.pop(0)
        assert len(batch) == len(prompts), (
            f"MockScorer batch size mismatch: "
            f"expected {len(prompts)} responses, got {len(batch)}.\n"
            f"Prompts: {prompts}\nBatch: {batch}"
        )
        return list(batch)

    @property
    def batches_remaining(self):
        return len(self._queue)


# ---------------------------------------------------------------------------
# score_claims_reference
# ---------------------------------------------------------------------------

class TestScoreClaimsReference(unittest.TestCase):
    """
    score_claims_reference(hypothesis_claims, hypothesis_context,
                           reference_context, scorer, system_prompt,
                           user_prompt)
    Returns the proportion of hypothesis_claims supported by the reference.
    """

    def _run(self, responses, **kwargs):
        claims = [f"claim_{i}" for i in range(len(responses))]
        scorer = MockScorer(responses)
        return score_claims_reference(
            hypothesis_claims=claims,
            hypothesis_context="hypothesis context",
            reference_context="reference context",
            scorer=scorer,
            system_prompt=_SYS,
            user_prompt=_TEXT,
            **kwargs,
        )

    def test_all_supported(self):
        self.assertAlmostEqual(self._run(["yes", "yes", "yes"]), 1.0)

    def test_none_supported(self):
        self.assertAlmostEqual(self._run(["no", "no", "no"]), 0.0)

    def test_half_supported(self):
        self.assertAlmostEqual(self._run(["yes", "no"]), 0.5)

    def test_two_thirds_supported(self):
        self.assertAlmostEqual(self._run(["yes", "no", "yes"]), 2 / 3)

    def test_empty_claims_returns_zero(self):
        # score_claims_reference still calls scorer.score(prompts=[]) for empty
        # input; provide an empty batch so the mock doesn't complain.
        scorer = MockScorer([])
        result = score_claims_reference(
            hypothesis_claims=[],
            hypothesis_context="ctx",
            reference_context="ref",
            scorer=scorer,
            system_prompt=_SYS,
            user_prompt=_TEXT,
        )
        self.assertAlmostEqual(result, 0.0)

    def test_unclear_response_fails_closed(self):
        with self.assertRaises(BinaryDecisionError):
            self._run(["maybe", "yes"])

    def test_return_all_judgments_structure(self):
        claims = ["claim_0", "claim_1", "claim_2"]
        scorer = MockScorer(["yes", "no", "yes"])
        score, judgments = score_claims_reference(
            hypothesis_claims=claims,
            hypothesis_context="ctx",
            reference_context="ref",
            scorer=scorer,
            system_prompt=_SYS,
            user_prompt=_TEXT,
            return_all_judgments=True,
        )
        self.assertAlmostEqual(score, 2 / 3)
        self.assertEqual(
            [(item["claim"], item["supported"]) for item in judgments],
            [("claim_0", True), ("claim_1", False), ("claim_2", True)],
        )
        self.assertEqual(
            judgments[0]["decision_trace"][0]["decision"]["raw_text"],
            "yes",
        )


# ---------------------------------------------------------------------------
# score_claims_collection
# ---------------------------------------------------------------------------

class TestScoreClaimsCollection(unittest.TestCase):
    """
    score_claims_collection(hypothesis_claims, hypothesis_context,
                            reference_contexts, scorer, ...)
    Returns the proportion of claims supported by ANY context in the list.
    """

    def setUp(self):
        # _sanity_check_sources raises ValueError for non-existent paths;
        # skip it here so tests don't need real files on disk.
        patcher = patch("mirage.scoring_functions._sanity_check_sources")
        self.mock_sanity = patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, claims, reference_contexts, scorer, **kwargs):
        return score_claims_collection(
            hypothesis_claims=claims,
            hypothesis_context="ctx",
            reference_contexts=reference_contexts,
            scorer=scorer,
            system_prompt=_SYS,
            user_prompt=_VID,
            **kwargs,
        )

    def test_single_video_all_supported(self):
        scorer = MockScorer(["yes", "yes"])
        score = self._run(["A", "B"], ["v1.mp4"], scorer)
        self.assertAlmostEqual(score, 1.0)

    def test_single_video_none_supported(self):
        scorer = MockScorer(["no", "no"])
        score = self._run(["A", "B"], ["v1.mp4"], scorer)
        self.assertAlmostEqual(score, 0.0)

    def test_claim_supported_by_second_video(self):
        # V1 says no, V2 says yes → claim is supported overall
        scorer = MockScorer(["no"], ["yes"])
        score = self._run(["A"], ["v1.mp4", "v2.mp4"], scorer)
        self.assertAlmostEqual(score, 1.0)

    def test_early_exit_when_all_verified(self):
        # Both claims supported by V1 — V2 should never be queried.
        # Provide a second batch for V2; if the early-exit works, it stays
        # unconsumed and batches_remaining will be 1 after the call.
        scorer = MockScorer(["yes", "yes"], ["UNUSED", "UNUSED"])
        score = self._run(["A", "B"], ["v1.mp4", "v2.mp4"], scorer)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(scorer.batches_remaining, 1,
                         "V2 should not have been queried after all claims verified")

    def test_partial_support_split_across_videos(self):
        # A supported by V1; B not supported by V1, not by V2 either
        scorer = MockScorer(["yes", "no"], ["no"])
        score = self._run(["A", "B"], ["v1.mp4", "v2.mp4"], scorer)
        self.assertAlmostEqual(score, 0.5)


# ---------------------------------------------------------------------------
# citef1.judge_inference_vlm — precision calculation
# ---------------------------------------------------------------------------

class TestCiteF1JudgeVLMPrecision(unittest.TestCase):
    """
    Regression tests for the precision calculation in citef1.judge_inference_vlm.

    BUG (fixed): score_claims_collection returns a *proportion* (0–1), but the
    original code summed those proportions across videos and divided by
    len(pred_claims), deflating precision by roughly claims-per-video.

    A secondary issue: a claim citing multiple videos that both support it
    could exceed a count of 1 (precision > 1.0 for a single claim).

    FIX: use return_all_judgments=True to get per-claim verdicts, then
    accumulate into a set so each claim counts at most once.
    """

    def _run(self, pred_claims_dict, mock_batches, existing_videos=None):
        """
        pred_claims_dict  – {claim_text: [video_path, ...]}
        mock_batches      – list of response lists, consumed in the order
                            videos appear in the dict
        existing_videos   – set of paths that 'exist'; defaults to all cited
        """
        if existing_videos is None:
            existing_videos = {
                v for vids in pred_claims_dict.values() for v in vids
            }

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

    # -- deflation regression --------------------------------------------------

    def test_all_claims_one_video_all_supported(self):
        # 4 claims all cite V1, V1 supports all.
        # OLD: score=1.0 → total=1.0 → precision=1.0/4=0.25   ← wrong
        # NEW: supported={A,B,C,D} → precision=4/4=1.0         ← correct
        pred = {"A": ["v1.mp4"], "B": ["v1.mp4"], "C": ["v1.mp4"], "D": ["v1.mp4"]}
        precision = self._run(pred, [["yes", "yes", "yes", "yes"]])
        self.assertAlmostEqual(precision, 1.0)

    def test_deflation_bug_fixed_partial_support(self):
        # 4 claims all cite V1; only A and B supported.
        # OLD: score=0.5 → total=0.5 → precision=0.5/4=0.125  ← wrong
        # NEW: supported={A,B}       → precision=2/4=0.5       ← correct
        pred = {"A": ["v1.mp4"], "B": ["v1.mp4"], "C": ["v1.mp4"], "D": ["v1.mp4"]}
        precision = self._run(pred, [["yes", "yes", "no", "no"]])
        self.assertAlmostEqual(precision, 0.5)

    # -- double-counting regression --------------------------------------------

    def test_double_counting_bug_fixed(self):
        # 1 claim cites V1 and V2; both support it.
        # OLD: 1.0 + 1.0 = 2.0 → precision=2.0/1=2.0   ← > 1, wrong
        # NEW: supported={A}    → precision=1/1=1.0      ← correct
        pred = {"A": ["v1.mp4", "v2.mp4"]}
        precision = self._run(pred, [["yes"], ["yes"]])
        self.assertAlmostEqual(precision, 1.0)

    def test_claim_supported_by_second_video_only(self):
        # V1 does not support A; V2 does — still counts as supported
        pred = {"A": ["v1.mp4", "v2.mp4"]}
        precision = self._run(pred, [["no"], ["yes"]])
        self.assertAlmostEqual(precision, 1.0)

    # -- normal cases ----------------------------------------------------------

    def test_no_claims_supported(self):
        pred = {"A": ["v1.mp4"], "B": ["v2.mp4"]}
        precision = self._run(pred, [["no"], ["no"]])
        self.assertAlmostEqual(precision, 0.0)

    def test_partial_support_across_videos(self):
        # A cites V1 (supported), B cites V2 (not supported)
        pred = {"A": ["v1.mp4"], "B": ["v2.mp4"]}
        precision = self._run(pred, [["yes"], ["no"]])
        self.assertAlmostEqual(precision, 0.5)

    def test_missing_video_skipped(self):
        # V2 doesn't exist on disk; claim B treated as not supported
        pred = {"A": ["v1.mp4"], "B": ["v2.mp4"]}
        precision = self._run(
            pred,
            [["yes"]],           # only V1 gets a score() call
            existing_videos={"v1.mp4"},
        )
        self.assertAlmostEqual(precision, 0.5)


# ---------------------------------------------------------------------------
# infof1.judge_inference_llm — precision and recall
# ---------------------------------------------------------------------------

class TestInfoF1JudgeLLM(unittest.TestCase):
    """
    judge_inference_llm scores predicted claims against the reference text
    (precision) and reference claims against the predicted text (recall).
    Two score() calls per topic: first for precision, then for recall.
    """

    def _run(self, pred_claims, ref_claims, mock_batches):
        mock_model = MockScorer(*mock_batches)
        with patch("mirage.metrics.infof1.create_scorer", return_value=mock_model):
            return infof1_judge_llm(
                predicted_claims=[pred_claims],
                predicted_contexts=["prediction text"],
                reference_claims=[ref_claims],
                reference_contexts=["reference text"],
                eval_type="reference",
                scorer="API",
                api_config={},
            )

    def test_perfect_precision_and_recall(self):
        results = self._run(
            pred_claims=["pred_A", "pred_B"],
            ref_claims=["ref_A", "ref_B"],
            mock_batches=[["yes", "yes"], ["yes", "yes"]],
        )
        self.assertAlmostEqual(results[0]["precision"], 1.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_zero_precision_full_recall(self):
        results = self._run(
            pred_claims=["pred_A", "pred_B"],
            ref_claims=["ref_A"],
            mock_batches=[["no", "no"], ["yes"]],
        )
        self.assertAlmostEqual(results[0]["precision"], 0.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_half_precision_full_recall(self):
        # precision=0.5, recall=1.0  →  F1 = 2*(0.5*1.0)/(0.5+1.0) = 2/3
        results = self._run(
            pred_claims=["pred_A", "pred_B"],
            ref_claims=["ref_A"],
            mock_batches=[["yes", "no"], ["yes"]],
        )
        self.assertAlmostEqual(results[0]["precision"], 0.5)
        self.assertAlmostEqual(results[0]["recall"],    1.0)

    def test_multiple_topics_independent(self):
        # Two topics processed in one call; verify results are kept separate
        mock_model = MockScorer(
            ["yes", "yes"],  # topic 1 precision
            ["yes"],         # topic 1 recall
            ["no"],          # topic 2 precision
            ["yes", "yes"],  # topic 2 recall
        )
        with patch("mirage.metrics.infof1.create_scorer", return_value=mock_model):
            results = infof1_judge_llm(
                predicted_claims=[["p_A", "p_B"], ["p_C"]],
                predicted_contexts=["pred_text_1", "pred_text_2"],
                reference_claims=[["r_A"], ["r_B", "r_C"]],
                reference_contexts=["ref_text_1", "ref_text_2"],
                eval_type="reference",
                scorer="API",
                api_config={},
            )
        self.assertAlmostEqual(results[0]["precision"], 1.0)
        self.assertAlmostEqual(results[0]["recall"],    1.0)
        self.assertAlmostEqual(results[1]["precision"], 0.0)
        self.assertAlmostEqual(results[1]["recall"],    1.0)


if __name__ == "__main__":
    unittest.main()
