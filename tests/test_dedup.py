"""
Unit tests for mirage.dedup — claim deduplication utilities.

All tests use MockScorer — no LLM calls are made and no GPU is needed.
"""

import sys
import unittest
from unittest.mock import MagicMock

for _mod in [
    "torch", "torch.nn", "torch.nn.functional",
    "vllm",
    "transformers",
    "qwen_vl_utils",
    "peft",
    "tqdm",
]:
    sys.modules.setdefault(_mod, MagicMock())

from mirage.dedup import (  # noqa: E402
    deduplicate_claims_exact,
    deduplicate_claims_semantic,
    deduplicate_claim_dict_exact,
    deduplicate_claim_dict_semantic,
    _parse_dedup_response,
)


class MockScorer:
    model_name = "mock"

    def __init__(self, *response_batches):
        self._queue = list(response_batches)

    def score(self, prompts, system_prompt=None):
        assert self._queue, "MockScorer ran out of response batches"
        batch = self._queue.pop(0)
        assert len(batch) == len(prompts), (
            f"Batch size mismatch: expected {len(prompts)}, got {len(batch)}"
        )
        return list(batch)


# ---------------------------------------------------------------------------
# deduplicate_claims_exact
# ---------------------------------------------------------------------------

class TestDeduplicateExact(unittest.TestCase):

    def test_no_dupes_unchanged(self):
        claims = ["A", "B", "C"]
        self.assertEqual(deduplicate_claims_exact(claims), ["A", "B", "C"])

    def test_all_identical_returns_one(self):
        self.assertEqual(deduplicate_claims_exact(["A", "A", "A"]), ["A"])

    def test_preserves_order(self):
        self.assertEqual(
            deduplicate_claims_exact(["C", "A", "B", "A", "C"]),
            ["C", "A", "B"],
        )

    def test_empty_list(self):
        self.assertEqual(deduplicate_claims_exact([]), [])

    def test_single_element(self):
        self.assertEqual(deduplicate_claims_exact(["X"]), ["X"])


# ---------------------------------------------------------------------------
# _parse_dedup_response
# ---------------------------------------------------------------------------

class TestParseResponse(unittest.TestCase):

    def test_no_response(self):
        self.assertIsNone(_parse_dedup_response("no"))
        self.assertIsNone(_parse_dedup_response("No"))
        self.assertIsNone(_parse_dedup_response("  NO  "))

    def test_number_response(self):
        self.assertEqual(_parse_dedup_response("1"), 0)
        self.assertEqual(_parse_dedup_response("3"), 2)
        self.assertEqual(_parse_dedup_response("  2  "), 1)

    def test_unclear_response(self):
        self.assertIsNone(_parse_dedup_response("maybe"))
        self.assertIsNone(_parse_dedup_response(""))


# ---------------------------------------------------------------------------
# deduplicate_claims_semantic
# ---------------------------------------------------------------------------

class TestDeduplicateSemantic(unittest.TestCase):

    def test_no_dupes(self):
        scorer = MockScorer(["no"], ["no"])
        result = deduplicate_claims_semantic(["A", "B", "C"], scorer)
        self.assertEqual(result, ["A", "B", "C"])

    def test_first_occurrence_kept(self):
        # B matches A (claim #1), so B is dropped
        scorer = MockScorer(["1"], ["no"])
        result = deduplicate_claims_semantic(["A", "B", "C"], scorer)
        self.assertEqual(result, ["A", "C"])

    def test_all_duplicates(self):
        # B matches A, C matches A
        scorer = MockScorer(["1"], ["1"])
        result = deduplicate_claims_semantic(["A", "B", "C"], scorer)
        self.assertEqual(result, ["A"])

    def test_single_claim(self):
        result = deduplicate_claims_semantic(["A"], MockScorer())
        self.assertEqual(result, ["A"])

    def test_empty_list(self):
        result = deduplicate_claims_semantic([], MockScorer())
        self.assertEqual(result, [])

    def test_exact_dedup_runs_first(self):
        # "A" appears twice — exact dedup removes the second before semantic runs
        # Only B vs A goes to the scorer
        scorer = MockScorer(["no"])
        result = deduplicate_claims_semantic(["A", "A", "B"], scorer)
        self.assertEqual(result, ["A", "B"])

    def test_return_matches(self):
        scorer = MockScorer(["1"])
        result, match_log = deduplicate_claims_semantic(
            ["A", "B"], scorer, return_matches=True
        )
        self.assertEqual(result, ["A"])
        self.assertEqual(len(match_log), 1)
        self.assertEqual(match_log[0]["dropped"], "B")
        self.assertEqual(match_log[0]["matched"], "A")


# ---------------------------------------------------------------------------
# deduplicate_claim_dict_exact
# ---------------------------------------------------------------------------

class TestDeduplicateDictExact(unittest.TestCase):

    def test_returns_input_unchanged(self):
        d = {"A": ["v1"], "B": ["v2"]}
        self.assertEqual(deduplicate_claim_dict_exact(d), d)

    def test_empty_dict(self):
        self.assertEqual(deduplicate_claim_dict_exact({}), {})


# ---------------------------------------------------------------------------
# deduplicate_claim_dict_semantic
# ---------------------------------------------------------------------------

class TestDeduplicateDictSemantic(unittest.TestCase):

    def test_no_dupes(self):
        scorer = MockScorer(["no"], ["no"])
        d = {"A": ["v1"], "B": ["v2"], "C": ["v3"]}
        result = deduplicate_claim_dict_semantic(d, scorer)
        self.assertEqual(list(result.keys()), ["A", "B", "C"])

    def test_equivalent_claim_removed(self):
        # B matches A (claim #1), so B is removed; C is kept
        scorer = MockScorer(["1"], ["no"])
        d = {"A": ["v1"], "B": ["v2"], "C": ["v3"]}
        result = deduplicate_claim_dict_semantic(d, scorer)
        self.assertEqual(list(result.keys()), ["A", "C"])
        self.assertEqual(result["A"], ["v1"])  # first-mention citations kept

    def test_single_entry(self):
        d = {"A": ["v1"]}
        result = deduplicate_claim_dict_semantic(d, MockScorer())
        self.assertEqual(result, {"A": ["v1"]})

    def test_empty_dict(self):
        result = deduplicate_claim_dict_semantic({}, MockScorer())
        self.assertEqual(result, {})


from mirage.driver_common import compute_modality_breakdown  # noqa: E402


# ---------------------------------------------------------------------------
# compute_modality_breakdown
# ---------------------------------------------------------------------------

class TestModalityBreakdown(unittest.TestCase):

    def test_basic_breakdown(self):
        score_entry = {
            "precision": 0.8,
            "recall": 0.75,
            "recall_judgments": [
                {"claim": "A", "supported": True},
                {"claim": "B", "supported": False},
                {"claim": "C", "supported": True},
            ],
        }
        claims_to_modalities = {
            "A": ["video-text"],
            "B": ["video-text", "audio-speech"],
            "C": ["audio-speech"],
        }
        result = compute_modality_breakdown(score_entry, claims_to_modalities)
        # video family: A(yes), B(no) -> recall = 0.5
        self.assertAlmostEqual(result["video"]["recall"], 0.5)
        self.assertEqual(result["video"]["ref_claims"], 2)
        # audio family: B(no), C(yes) -> recall = 0.5
        self.assertAlmostEqual(result["audio"]["recall"], 0.5)
        self.assertEqual(result["audio"]["ref_claims"], 2)
        # audiovisual: B has both audio+video -> recall = 0.0 (unsupported)
        self.assertAlmostEqual(result["audiovisual"]["recall"], 0.0)
        self.assertEqual(result["audiovisual"]["ref_claims"], 1)
        # sub-modality: video-text has A(yes), B(no) -> recall = 0.5
        self.assertAlmostEqual(result["video-text"]["recall"], 0.5)
        self.assertEqual(result["video-text"]["ref_claims"], 2)
        # sub-modality: audio-speech has B(no), C(yes) -> recall = 0.5
        self.assertAlmostEqual(result["audio-speech"]["recall"], 0.5)
        self.assertEqual(result["audio-speech"]["ref_claims"], 2)
        # sub-modalities with no claims
        self.assertIsNone(result["video-non-text"]["recall"])
        self.assertIsNone(result["audio-non-speech"]["recall"])
        # precision is always the overall precision
        self.assertAlmostEqual(result["video"]["precision"], 0.8)
        self.assertEqual(
            sorted(result.keys()),
            ["audio", "audio-non-speech", "audio-speech",
             "audiovisual", "video", "video-non-text", "video-text"],
        )

    def test_empty_judgments(self):
        result = compute_modality_breakdown({"precision": 0.5}, {})
        self.assertEqual(result, {})

    def test_no_recall_judgments_key(self):
        result = compute_modality_breakdown({"precision": 0.5}, {"A": ["video-text"]})
        self.assertEqual(result, {})

    def test_video_only_claims(self):
        score_entry = {
            "precision": 0.6,
            "recall_judgments": [
                {"claim": "X", "supported": True},
                {"claim": "Y", "supported": True},
            ],
        }
        claims_to_modalities = {
            "X": ["video-non-text"],
            "Y": ["video-text"],
        }
        result = compute_modality_breakdown(score_entry, claims_to_modalities)
        self.assertAlmostEqual(result["video"]["recall"], 1.0)
        self.assertEqual(result["video"]["ref_claims"], 2)
        self.assertAlmostEqual(result["video-non-text"]["recall"], 1.0)
        self.assertEqual(result["video-non-text"]["ref_claims"], 1)
        self.assertAlmostEqual(result["video-text"]["recall"], 1.0)
        self.assertEqual(result["video-text"]["ref_claims"], 1)
        self.assertIsNone(result["audio"]["recall"])
        self.assertEqual(result["audio"]["ref_claims"], 0)
        self.assertIsNone(result["audiovisual"]["recall"])
        self.assertEqual(result["audiovisual"]["ref_claims"], 0)


if __name__ == "__main__":
    unittest.main()
