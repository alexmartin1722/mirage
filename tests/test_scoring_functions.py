"""
Tests for mirage/scoring_functions.py

Covers the three public scoring helpers:
  score_claims_reference      — text-based claim verification
  score_claims_collection     — video/collection-based claim verification
  score_claims_sentences      — citation recall via sentence groups (CiteF1)

No GPU or LLM calls are made; all scorer calls are replaced by MockScorer.
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

for _mod in ["torch", "torch.nn", "torch.nn.functional",
             "vllm", "transformers", "qwen_vl_utils", "peft", "tqdm"]:
    sys.modules.setdefault(_mod, MagicMock())

from mirage.scoring_functions import (      # noqa: E402
    score_claims_reference,
    score_claims_collection,
    score_claims_sentences,
)

_SYS  = "You are a fact-checker."
_TEXT = "[PUT_CLAIM_HERE] | ctx: [PUT_CONTEXT_HERE] | ref: [PUT_VERIFICATION_CONTEXT_HERE]"
_VID  = "[PUT_CLAIM_HERE] | ctx: [PUT_CONTEXT_HERE]"


class MockScorer:
    """
    Deterministic scorer that consumes pre-configured response batches in order.
    Asserts batch size matches prompt count so mismatches surface immediately.
    """
    model_name = "mock"

    def __init__(self, *response_batches):
        self._queue = list(response_batches)

    def score(self, prompts, context_path=None, system_prompt=None):
        assert self._queue, (
            "MockScorer ran out of batches — more score() calls than expected."
        )
        batch = self._queue.pop(0)
        assert len(batch) == len(prompts), (
            f"Batch size mismatch: expected {len(prompts)}, got {len(batch)}"
        )
        return list(batch)

    @property
    def batches_remaining(self):
        return len(self._queue)


# ---------------------------------------------------------------------------
# score_claims_reference
# ---------------------------------------------------------------------------

class TestScoreClaimsReference(unittest.TestCase):

    def _run(self, responses, **kwargs):
        claims = [f"claim_{i}" for i in range(len(responses))]
        return score_claims_reference(
            hypothesis_claims=claims,
            hypothesis_context="hyp ctx",
            reference_context="ref ctx",
            scorer=MockScorer(responses),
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
        # score() is still called with an empty prompt list; provide empty batch
        result = score_claims_reference(
            hypothesis_claims=[],
            hypothesis_context="ctx",
            reference_context="ref",
            scorer=MockScorer([]),
            system_prompt=_SYS,
            user_prompt=_TEXT,
        )
        self.assertAlmostEqual(result, 0.0)

    def test_unclear_response_treated_as_unsupported(self):
        self.assertAlmostEqual(self._run(["maybe", "yes"]), 0.5)

    def test_return_all_judgments_values(self):
        claims = ["c0", "c1", "c2"]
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
        self.assertEqual(judgments[0], {"claim": "c0", "supported": True})
        self.assertEqual(judgments[1], {"claim": "c1", "supported": False})
        self.assertEqual(judgments[2], {"claim": "c2", "supported": True})


# ---------------------------------------------------------------------------
# score_claims_collection
# ---------------------------------------------------------------------------

class TestScoreClaimsCollection(unittest.TestCase):

    def setUp(self):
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
        self.assertAlmostEqual(
            self._run(["A", "B"], ["v1.mp4"], MockScorer(["yes", "yes"])), 1.0)

    def test_single_video_none_supported(self):
        self.assertAlmostEqual(
            self._run(["A", "B"], ["v1.mp4"], MockScorer(["no", "no"])), 0.0)

    def test_claim_supported_by_second_video(self):
        # V1 rejects, V2 accepts — overall supported
        scorer = MockScorer(["no"], ["yes"])
        self.assertAlmostEqual(self._run(["A"], ["v1.mp4", "v2.mp4"], scorer), 1.0)

    def test_early_exit_once_all_verified(self):
        # V1 supports everything; V2 batch must stay unconsumed
        scorer = MockScorer(["yes", "yes"], ["UNUSED", "UNUSED"])
        score = self._run(["A", "B"], ["v1.mp4", "v2.mp4"], scorer)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(scorer.batches_remaining, 1,
                         "V2 should not have been queried after early exit")

    def test_partial_support_across_videos(self):
        # A supported by V1; B not supported by V1, not by V2
        scorer = MockScorer(["yes", "no"], ["no"])
        self.assertAlmostEqual(
            self._run(["A", "B"], ["v1.mp4", "v2.mp4"], scorer), 0.5)

    def test_return_all_judgments_structure(self):
        scorer = MockScorer(["yes", "no"])
        score, judgments = self._run(
            ["A", "B"], ["v1.mp4"], scorer, return_all_judgments=True)
        self.assertAlmostEqual(score, 0.5)
        self.assertEqual(judgments[0], {"claim": "A", "supported": True})
        self.assertEqual(judgments[1], {"claim": "B", "supported": False})


# ---------------------------------------------------------------------------
# score_claims_sentences  (CiteF1 recall)
# ---------------------------------------------------------------------------

class TestScoreClaimsSentences(unittest.TestCase):
    """
    score_claims_sentences(hypothesis_claims, hypothesis_context,
                           sentences_from_prediction, scorer, ...)

    sentences_from_prediction[i] is a list of sentence groups for claim i.
    Each group is a list of sentence strings from one citation/video.
    One score() call is made per claim, with one prompt per non-empty group.
    The first "yes" response marks the claim as supported; the loop breaks.
    """

    def _run(self, claims, sentences_per_claim, mock_batches):
        return score_claims_sentences(
            hypothesis_claims=claims,
            hypothesis_context="ctx",
            sentences_from_prediction=sentences_per_claim,
            scorer=MockScorer(*mock_batches),
            system_prompt=_SYS,
            user_prompt=_TEXT,
        )

    def test_single_claim_single_group_supported(self):
        # 1 claim, 1 group with 1 sentence → score() called with 1 prompt
        self.assertAlmostEqual(
            self._run(["A"], [[["s1"]]], [["yes"]]), 1.0)

    def test_single_claim_not_supported(self):
        self.assertAlmostEqual(
            self._run(["A"], [[["s1"]]], [["no"]]), 0.0)

    def test_supported_by_later_group(self):
        # claim has 2 groups; first "no", second "yes" → still supported
        # Both prompts sent in one batch; loop stops at first "yes"
        self.assertAlmostEqual(
            self._run(["A"], [[["s1"], ["s2"]]], [["no", "yes"]]), 1.0)

    def test_empty_group_skipped(self):
        # First group is empty (no sentences) → skipped; second group has a sentence
        # Only 1 prompt is built, so batch has 1 element
        self.assertAlmostEqual(
            self._run(["A"], [[[], ["s1"]]], [["yes"]]), 1.0)

    def test_multiple_claims_partial_support(self):
        # claim_A supported, claim_B not — one score() call per claim
        self.assertAlmostEqual(
            self._run(["A", "B"], [[["s1"]], [["s2"]]], [["yes"], ["no"]]), 0.5)

    def test_all_claims_supported(self):
        self.assertAlmostEqual(
            self._run(["A", "B"], [[["s1"]], [["s2"]]], [["yes"], ["yes"]]), 1.0)

    def test_empty_claims_returns_zero(self):
        # No claims → no score() calls; MockScorer with no batches must not fail
        result = score_claims_sentences(
            hypothesis_claims=[],
            hypothesis_context="ctx",
            sentences_from_prediction=[],
            scorer=MockScorer(),
            system_prompt=_SYS,
            user_prompt=_TEXT,
        )
        self.assertAlmostEqual(result, 0.0)


if __name__ == "__main__":
    unittest.main()
