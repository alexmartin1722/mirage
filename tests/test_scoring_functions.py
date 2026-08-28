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
    score_claims_reference_paired,
    score_claims_reference_windowed,
    score_claims_reference_sentence_windowed,
    score_claims_collection,
    score_claims_sentences,
)
from mirage.verdicts import BinaryDecision, BinaryDecisionError  # noqa: E402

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


class LenientMockScorer(MockScorer):
    """Mock that lets the centralized cardinality validator see bad batches."""

    def score(self, prompts, context_path=None, system_prompt=None):
        assert self._queue
        return list(self._queue.pop(0))


class BinaryMockScorer:
    model_name = "mock"

    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.binary_calls = 0

    def score_binary(self, **_kwargs):
        self.binary_calls += 1
        return self.decisions

    def score(self, **_kwargs):
        raise AssertionError("raw score() should not be used")


class ClueMockScorer:
    model_name = "CLUE"

    def __init__(self, responses):
        self.responses = list(responses)

    def score(self, claims, contexts):
        return self.responses


class EvidenceRecordingScorer:
    """Return yes only when one independently submitted passage has both premises."""

    model_name = "mock"

    def __init__(self):
        self.calls = []

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.append(list(prompts))
        return [
            "yes"
            if "first premise" in prompt.rsplit("ref: ", 1)[-1]
            and "second premise" in prompt.rsplit("ref: ", 1)[-1]
            else "no"
            for prompt in prompts
        ]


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
        # Empty inputs short-circuit without calling the scorer.
        result = score_claims_reference(
            hypothesis_claims=[],
            hypothesis_context="ctx",
            reference_context="ref",
            scorer=MockScorer([]),
            system_prompt=_SYS,
            user_prompt=_TEXT,
        )
        self.assertAlmostEqual(result, 0.0)

    def test_unclear_response_fails_closed(self):
        with self.assertRaises(BinaryDecisionError):
            self._run(["maybe", "yes"])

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
        self.assertEqual(
            [(item["claim"], item["supported"]) for item in judgments],
            [("c0", True), ("c1", False), ("c2", True)],
        )
        self.assertEqual(
            judgments[0]["decision_trace"][0]["decision"]["method"],
            "generated_token",
        )
        self.assertEqual(
            judgments[1]["decision_trace"][0]["decision"]["raw_text"],
            "no",
        )

    def test_binary_backend_is_preferred_and_logit_provenance_is_retained(self):
        scorer = BinaryMockScorer([
            BinaryDecision(
                supported=True,
                method="logits",
                yes_logprob=-0.2,
                no_logprob=-1.2,
                probability_yes=0.731,
                logit_margin=1.0,
                attempts=2,
            )
        ])
        score, judgments = score_claims_reference(
            hypothesis_claims=["claim"],
            hypothesis_context="",
            reference_context="reference",
            scorer=scorer,
            system_prompt=_SYS,
            user_prompt=_TEXT,
            return_all_judgments=True,
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(scorer.binary_calls, 1)
        decision = judgments[0]["decision_trace"][0]["decision"]
        self.assertEqual(decision["method"], "logits")
        self.assertEqual(decision["probability_yes"], 0.731)
        self.assertEqual(decision["attempts"], 2)

    def test_native_clue_probability_uses_binary_threshold(self):
        score, judgments = score_claims_reference(
            hypothesis_claims=["a", "b", "c"],
            hypothesis_context="",
            reference_context="reference",
            scorer=ClueMockScorer([0.49, 0.5, 0.51]),
            system_prompt=_SYS,
            user_prompt=_TEXT,
            return_all_judgments=True,
        )
        self.assertAlmostEqual(score, 1 / 3)
        self.assertEqual([j["supported"] for j in judgments], [False, False, True])
        self.assertEqual(
            judgments[2]["decision_trace"][0]["decision"]["probability_yes"],
            0.51,
        )

    def test_wrong_response_count_fails_closed(self):
        for batch in ([], ["yes", "no"]):
            with self.subTest(batch=batch), self.assertRaises(BinaryDecisionError):
                score_claims_reference(
                    hypothesis_claims=["claim"],
                    hypothesis_context="",
                    reference_context="reference",
                    scorer=LenientMockScorer(batch),
                    system_prompt=_SYS,
                    user_prompt=_TEXT,
                )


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
        self.assertEqual(
            [(item["claim"], item["supported"]) for item in judgments],
            [("A", True), ("B", False)],
        )
        self.assertEqual(
            judgments[0]["decision_trace"][0]["context_path"], "v1.mp4"
        )

    def test_malformed_collection_response_fails_closed(self):
        with self.assertRaises(BinaryDecisionError):
            self._run(["A"], ["v1.mp4"], MockScorer(["yesterday"]))


# ---------------------------------------------------------------------------
# score_claims_sentences  (CiteF1 recall)
# ---------------------------------------------------------------------------

class TestScoreClaimsSentences(unittest.TestCase):
    """
    score_claims_sentences(hypothesis_claims, hypothesis_context,
                           sentences_from_prediction, scorer, ...)

    sentences_from_prediction[i] is a list of source groups for claim i. Each
    sentence occurrence becomes its own prompt. The scorer batches the next
    occurrence across unresolved claims and stops a claim after its first yes.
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
        self.assertAlmostEqual(
            self._run(["A"], [[["s1"], ["s2"]]], [["no"], ["yes"]]), 1.0)

    def test_empty_group_skipped(self):
        # First group is empty (no sentences) → skipped; second group has a sentence
        # Only 1 prompt is built, so batch has 1 element
        self.assertAlmostEqual(
            self._run(["A"], [[[], ["s1"]]], [["yes"]]), 1.0)

    def test_multiple_claims_partial_support(self):
        # The first occurrence for unresolved claims is batched together.
        self.assertAlmostEqual(
            self._run(["A", "B"], [[["s1"]], [["s2"]]], [["yes", "no"]]), 0.5)

    def test_all_claims_supported(self):
        self.assertAlmostEqual(
            self._run(["A", "B"], [[["s1"]], [["s2"]]], [["yes", "yes"]]), 1.0)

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

    def test_malformed_sentence_response_fails_closed(self):
        with self.assertRaises(BinaryDecisionError):
            self._run(["A"], [[['s1']]], [["the answer is yes"]])

    def test_extra_sentence_response_cannot_create_support(self):
        with self.assertRaises(BinaryDecisionError):
            score_claims_sentences(
                hypothesis_claims=["A"],
                hypothesis_context="ctx",
                sentences_from_prediction=[[['s1']]],
                scorer=LenientMockScorer(["no", "yes"]),
                system_prompt=_SYS,
                user_prompt=_TEXT,
            )

    def test_sentence_judgment_records_every_evaluated_group(self):
        score, judgments = score_claims_sentences(
            hypothesis_claims=["A"],
            hypothesis_context="ctx",
            sentences_from_prediction=[[['s1'], ['s2']]],
            scorer=MockScorer(["no"], ["yes"]),
            system_prompt=_SYS,
            user_prompt=_TEXT,
            return_all_judgments=True,
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(
            [entry["sentence_group_index"] for entry in judgments[0]["decision_trace"]],
            [0, 1],
        )
        self.assertEqual(
            [entry["decision"]["supported"] for entry in judgments[0]["decision_trace"]],
            [False, True],
        )

    def test_two_half_evidence_sentences_from_one_source_do_not_pool(self):
        scorer = EvidenceRecordingScorer()
        score, judgments = score_claims_sentences(
            hypothesis_claims=["combined fact"],
            hypothesis_context="",
            sentences_from_prediction=[[{  # one valid source, two occurrences
                "source_id": "doc-a",
                "occurrences": [
                    {
                        "occurrence_id": "topic:s4",
                        "sentence_index": 4,
                        "sentence": "The first premise appears here.",
                    },
                    {
                        "occurrence_id": "topic:s9",
                        "sentence_index": 9,
                        "sentence": "The second premise appears here.",
                    },
                ],
            }]],
            scorer=scorer,
            system_prompt=_SYS,
            user_prompt=_TEXT,
            return_all_judgments=True,
        )

        self.assertEqual(score, 0.0)
        self.assertEqual(len(scorer.calls), 2)
        self.assertTrue(all(len(batch) == 1 for batch in scorer.calls))
        self.assertTrue(all(
            not ("first premise" in batch[0] and "second premise" in batch[0])
            for batch in scorer.calls
        ))
        self.assertEqual(
            [item["occurrence_id"] for item in judgments[0]["evaluated_evidence"]],
            ["topic:s4", "topic:s9"],
        )
        self.assertEqual(
            {item["source_id"] for item in judgments[0]["decision_trace"]},
            {"doc-a"},
        )

    def test_complete_occurrence_supports_and_skips_later_sources(self):
        scorer = EvidenceRecordingScorer()
        score, judgments = score_claims_sentences(
            hypothesis_claims=["combined fact"],
            hypothesis_context="",
            sentences_from_prediction=[[
                {
                    "source_id": "doc-a",
                    "occurrences": [{
                        "occurrence_id": "topic:s1",
                        "sentence_index": 1,
                        "sentence": "The first premise and second premise are both here.",
                    }],
                },
                {
                    "source_id": "doc-b",
                    "occurrences": [{
                        "occurrence_id": "topic:s2",
                        "sentence_index": 2,
                        "sentence": "This later sentence must not be judged.",
                    }],
                },
            ]],
            scorer=scorer,
            system_prompt=_SYS,
            user_prompt=_TEXT,
            return_all_judgments=True,
        )

        self.assertEqual(score, 1.0)
        self.assertEqual(len(scorer.calls), 1)
        self.assertEqual(
            judgments[0]["evaluated_evidence"][0]["occurrence_id"], "topic:s1"
        )
        self.assertEqual(
            [(item["source_id"], item["occurrence_id"])
             for item in judgments[0]["skipped_evidence"]],
            [("doc-b", "topic:s2")],
        )

    def test_duplicate_sentence_text_occurrences_keep_distinct_ids(self):
        repeated = "The same sentence text."
        score, judgments = score_claims_sentences(
            hypothesis_claims=["claim"],
            hypothesis_context="",
            sentences_from_prediction=[[{
                "source_id": "doc-a",
                "occurrences": [
                    {
                        "occurrence_id": "topic:s2",
                        "sentence_index": 2,
                        "sentence": repeated,
                    },
                    {
                        "occurrence_id": "topic:s8",
                        "sentence_index": 8,
                        "sentence": repeated,
                    },
                ],
            }]],
            scorer=MockScorer(["no"], ["no"]),
            system_prompt=_SYS,
            user_prompt=_TEXT,
            return_all_judgments=True,
        )

        self.assertEqual(score, 0.0)
        self.assertEqual(
            [item["occurrence_id"] for item in judgments[0]["evaluated_evidence"]],
            ["topic:s2", "topic:s8"],
        )


class TestStrategyCallsites(unittest.TestCase):
    def _common_kwargs(self, scorer):
        return {
            "hypothesis_claims": ["claim"],
            "hypothesis_context": "",
            "scorer": scorer,
            "system_prompt": _SYS,
            "user_prompt": _TEXT,
        }

    def test_paired_strategy_fails_closed_on_malformed_verdict(self):
        with self.assertRaises(BinaryDecisionError):
            score_claims_reference_paired(
                reference_claims=["reference"],
                **self._common_kwargs(MockScorer(["knowledge"])),
            )

    def test_claim_window_strategy_fails_closed_on_malformed_verdict(self):
        with self.assertRaises(BinaryDecisionError):
            score_claims_reference_windowed(
                reference_claims=["reference"],
                **self._common_kwargs(MockScorer(["no because unsupported"])),
            )

    def test_sentence_window_strategy_fails_closed_on_malformed_verdict(self):
        with self.assertRaises(BinaryDecisionError):
            score_claims_reference_sentence_windowed(
                reference_sentences=["reference"],
                **self._common_kwargs(MockScorer(["yes no"])),
            )

    def test_paired_strategy_preserves_or_early_stop_and_trace(self):
        scorer = MockScorer(["no"], ["yes"], ["UNUSED"])
        score, judgments = score_claims_reference_paired(
            reference_claims=["r0", "r1", "r2"],
            return_all_judgments=True,
            **self._common_kwargs(scorer),
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(scorer.batches_remaining, 1)
        self.assertEqual(
            [entry["reference_claim_index"] for entry in judgments[0]["decision_trace"]],
            [0, 1],
        )


if __name__ == "__main__":
    unittest.main()


class TestConfigDrivenPrompts(unittest.TestCase):
    """A config may replace verification prompts without editing prompts.py.

    This is what lets a prompt sweep run through the real CiteF1/InfoF1 drivers
    instead of a parallel reimplementation of their aggregation.
    """

    def _args(self, prompts):
        from types import SimpleNamespace
        return SimpleNamespace(prompts=prompts)

    def test_absent_section_leaves_defaults_untouched(self):
        from mirage.driver_common import resolve_prompt_overrides, override_prompt
        args = self._args(None)
        self.assertEqual(resolve_prompt_overrides(args), {})
        self.assertEqual(
            override_prompt(args.prompt_overrides, "precision_user", "default [PUT_CLAIM_HERE]"),
            "default [PUT_CLAIM_HERE]",
        )

    def test_inline_text_and_json_string_are_both_accepted(self):
        from mirage.driver_common import resolve_prompt_overrides
        import json as _json
        for value in ({"recall_system": "be strict"}, _json.dumps({"recall_system": "be strict"})):
            args = self._args(value)
            resolved = resolve_prompt_overrides(args)
            self.assertEqual(resolved["recall_system"]["text"], "be strict")
            self.assertEqual(len(resolved["recall_system"]["sha256"]), 64)

    def test_prompt_can_be_supplied_by_path_with_provenance(self):
        from mirage.driver_common import resolve_prompt_overrides
        import tempfile, os, hashlib
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sys.txt")
            with open(p, "w") as fh:
                fh.write("judge strictly\n")
            args = self._args({"precision_system": {"path": p}})
            resolved = resolve_prompt_overrides(args)
        self.assertEqual(resolved["precision_system"]["text"], "judge strictly")
        self.assertEqual(
            resolved["precision_system"]["sha256"],
            hashlib.sha256(b"judge strictly").hexdigest(),
        )
        self.assertTrue(resolved["precision_system"]["origin"].endswith("sys.txt"))

    def test_unknown_role_and_empty_prompt_are_rejected(self):
        from mirage.driver_common import resolve_prompt_overrides
        with self.assertRaises(ValueError):
            resolve_prompt_overrides(self._args({"not_a_role": "x"}))
        with self.assertRaises(ValueError):
            resolve_prompt_overrides(self._args({"recall_user": "   "}))

    def test_replacement_must_keep_the_sentinels_it_replaces(self):
        """Dropping a sentinel would judge every claim on an empty prompt."""
        from mirage.driver_common import resolve_prompt_overrides, override_prompt
        default = "claim: [PUT_CLAIM_HERE] evidence: [PUT_VERIFICATION_CONTEXT_HERE]"
        args = self._args({"precision_user": "claim: [PUT_CLAIM_HERE] only"})
        resolve_prompt_overrides(args)
        with self.assertRaises(ValueError) as ctx:
            override_prompt(args.prompt_overrides, "precision_user", default)
        self.assertIn("PUT_VERIFICATION_CONTEXT_HERE", str(ctx.exception))

    def test_replacement_keeping_every_sentinel_is_used(self):
        from mirage.driver_common import resolve_prompt_overrides, override_prompt
        default = "claim: [PUT_CLAIM_HERE] evidence: [PUT_VERIFICATION_CONTEXT_HERE]"
        replacement = "Evidence [PUT_VERIFICATION_CONTEXT_HERE]. Claim [PUT_CLAIM_HERE]. yes/no?"
        args = self._args({"precision_user": replacement})
        resolve_prompt_overrides(args)
        self.assertEqual(
            override_prompt(args.prompt_overrides, "precision_user", default), replacement
        )

    def test_system_prompt_without_sentinels_needs_none(self):
        from mirage.driver_common import resolve_prompt_overrides, override_prompt
        args = self._args({"precision_system": "You are a strict judge."})
        resolve_prompt_overrides(args)
        self.assertEqual(
            override_prompt(args.prompt_overrides, "precision_system", "You are a judge."),
            "You are a strict judge.",
        )


class TestDriverModulesImportCleanly(unittest.TestCase):
    """Every driver must import and expose the names it calls at runtime.

    py_compile only catches syntax, so a missing import in a driver surfaces
    only when a real evaluation runs -- after the job has been queued and the
    endpoint reserved.
    """

    def test_ragtime_drivers_resolve_their_prompt_override_helper(self):
        import importlib
        for module_name in ("citef1_ragtime", "infof1_ragtime",
                            "citef1_wikivideo", "infof1_wikivideo"):
            with self.subTest(module=module_name):
                try:
                    module = importlib.import_module(module_name)
                except ImportError as exc:  # optional heavy deps, not our concern
                    self.skipTest(f"{module_name} unavailable: {exc}")
                source = open(module.__file__, encoding="utf-8").read()
                if "override_prompt(" in source:
                    self.assertTrue(
                        hasattr(module, "override_prompt"),
                        f"{module_name} calls override_prompt but never imports it",
                    )


class TestUnifiedDecompositionPrompt(unittest.TestCase):
    """One modality-agnostic decomposition prompt shared by every task.

    A modality-specific prompt made the same sentence decompose differently
    depending on which driver ran it, which is not a property a shared metric
    should have.
    """

    def test_exactly_one_claim_placeholder(self):
        from mirage.prompts import DECOMP_PROMPT
        # mirage/decomposition.py rejects any other count.
        self.assertEqual(DECOMP_PROMPT.count("[claim]"), 1)

    def test_json_examples_are_valid_json(self):
        """The prompt is never str.format()ed, so braces must not be escaped."""
        import json, re
        from mirage.prompts import DECOMP_PROMPT
        self.assertNotIn("{{", DECOMP_PROMPT)
        blocks = re.findall(r"```json\n(.*?)\n```", DECOMP_PROMPT, re.S)
        self.assertGreaterEqual(len(blocks), 4)
        for block in blocks:
            parsed = json.loads(block)
            self.assertIsInstance(parsed, list)
            self.assertTrue(parsed)
            for item in parsed:
                self.assertEqual(set(item), {"claim"})

    def test_framing_names_no_single_modality(self):
        from mirage.prompts import DECOMP_PROMPT
        head = DECOMP_PROMPT.split("Rules:")[0]
        self.assertNotIn("extracted from a video", head)
        for modality in ("report", "document", "image", "audio", "video"):
            self.assertIn(modality, head)

    def test_worked_examples_match_the_stated_rules(self):
        """The legacy prompt told the model to be conservative, then showed it
        splitting a date, time, location, and appositive apart."""
        import json, re
        from mirage.prompts import DECOMP_PROMPT
        unchanged = DECOMP_PROMPT.split("--- Decompose ---")[0]
        blocks = re.findall(r"```json\n(.*?)\n```", unchanged, re.S)
        for block in blocks:
            self.assertEqual(
                len(json.loads(block)), 1,
                "an example under 'Return unchanged' must return one claim",
            )
        decompose = DECOMP_PROMPT.split("--- Decompose ---")[1]
        blocks = re.findall(r"```json\n(.*?)\n```", decompose, re.S)
        for block in blocks[:-1] if blocks else []:
            self.assertGreater(len(json.loads(block)), 1)

    def test_legacy_prompt_retained_for_rollback(self):
        from mirage.prompts import DECOMP_PROMPT, LEGACY_VIDEO_DECOMP_PROMPT
        self.assertNotEqual(DECOMP_PROMPT, LEGACY_VIDEO_DECOMP_PROMPT)
        self.assertEqual(LEGACY_VIDEO_DECOMP_PROMPT.count("[claim]"), 1)


class TestSharedDecompositionCache(unittest.TestCase):
    """Every metric and eval_type must verify byte-identical claims.

    Without a shared artifact each driver invocation decomposes live, and
    temperature-zero decomposition still drifts in wording, so a
    reference-versus-collection comparison would partly measure that drift.
    """

    def _cache(self, tmpdir, sentences_to_claims):
        import hashlib, json, os
        entries = {}
        for sentence, claims in sentences_to_claims.items():
            digest = hashlib.sha256(sentence.encode()).hexdigest()
            entries[digest] = {
                "sentence": sentence, "sentence_sha256": digest,
                "claims": claims, "status": "parsed", "attempts": 1,
                "identity_output": claims == [sentence],
            }
        path = os.path.join(tmpdir, "decomp.json")
        with open(path, "w") as fh:
            json.dump({
                "schema_version": "mirage-prediction-decomposition-cache-v1",
                "status": "complete",
                "configuration": {"decontextualize": False, "api_model": "m"},
                "entries": entries,
            }, fh)
        return path

    def _args(self, path, **kw):
        from types import SimpleNamespace
        base = dict(decomposition_cache=path, api_model="m", api_base="http://x/v1",
                    temperature=0.0, decomp_max_tokens=2048, decomp_concurrency=4,
                    allow_uncached_decompositions=False)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_cached_sentences_are_served_without_any_api_call(self):
        import tempfile
        from mirage.driver_common import transform_claims_per_sentence
        sents = ["A and B happened.", "C happened."]
        with tempfile.TemporaryDirectory() as d:
            path = self._cache(d, {sents[0]: ["A happened.", "B happened."],
                                   sents[1]: ["C happened."]})
            out, meta = transform_claims_per_sentence(
                self._args(path), sents, [[s] for s in sents], "",
                decontextualize=False, return_metadata=True,
            )
        self.assertEqual(out, [["A happened.", "B happened."], ["C happened."]])
        # Same per-sentence {"sentence_index", "calls": [...]} shape the live
        # path emits, so the decomposition report resolves it.
        for index, record in enumerate(meta):
            self.assertEqual(record["sentence_index"], index)
            for call in record["calls"]:
                self.assertFalse(call["api_called"])
                self.assertEqual(call["status"], "decomposition_cache_hit")
                self.assertFalse(call["identity_fallback"])
                self.assertIn("decomposition_cache_sha256", call)

    def test_missing_sentence_fails_closed_by_default(self):
        import tempfile
        from mirage.driver_common import transform_claims_per_sentence
        with tempfile.TemporaryDirectory() as d:
            path = self._cache(d, {"known": ["known"]})
            with self.assertRaises(ValueError) as ctx:
                transform_claims_per_sentence(
                    self._args(path), ["known", "never seen"],
                    [["known"], ["never seen"]], "", decontextualize=False,
                )
        self.assertIn("absent from the decomposition cache", str(ctx.exception))

    def test_incomplete_or_mismatched_cache_is_rejected(self):
        import hashlib, json, os, tempfile
        from mirage.driver_common import load_decomposition_cache
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.json")
            with open(bad, "w") as fh:
                json.dump({"schema_version": "mirage-prediction-decomposition-cache-v1",
                           "status": "running", "configuration": {"decontextualize": False},
                           "entries": {"x": {"sentence": "s", "claims": ["s"]}}}, fh)
            with self.assertRaises(ValueError):
                load_decomposition_cache(bad)

            wrong_key = os.path.join(d, "wrong.json")
            with open(wrong_key, "w") as fh:
                json.dump({"schema_version": "mirage-prediction-decomposition-cache-v1",
                           "status": "complete", "configuration": {"decontextualize": False},
                           "entries": {"deadbeef": {"sentence": "s", "claims": ["s"]}}}, fh)
            with self.assertRaises(ValueError) as ctx:
                load_decomposition_cache(wrong_key)
        self.assertIn("does not match its key", str(ctx.exception))

    def test_empty_sentence_needs_no_artifact_entry_and_no_call(self):
        """9 of the 17,317 RAGTIME prediction sentences are empty.

        An empty sentence has no proposition to split, so it must not be sent to
        a model and must not be treated as a cache miss -- otherwise the
        fail-closed guard rejects every prediction file that contains one.
        """
        import tempfile
        from mirage.driver_common import transform_claims_per_sentence
        sents = ["A and B happened.", "   "]
        with tempfile.TemporaryDirectory() as d:
            path = self._cache(d, {sents[0]: ["A happened.", "B happened."]})
            out, meta = transform_claims_per_sentence(
                self._args(path), sents, [[s] for s in sents], "",
                decontextualize=False, return_metadata=True,
            )
        self.assertEqual(out[0], ["A happened.", "B happened."])
        self.assertEqual(out[1], ["   "])
        statuses = [c["status"] for record in meta for c in record["calls"]]
        self.assertIn("decomposition_cache_hit", statuses)
        self.assertIn("skipped_empty_input", statuses)
        self.assertTrue(all(not c["api_called"] for r in meta for c in r["calls"]))
