"""
Tests for mirage.driver_common — config loading, arg parsing, dedup reports.

No GPU or LLM calls are needed.
"""

import argparse
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from unittest.mock import MagicMock

for _mod in [
    "torch", "torch.nn", "torch.nn.functional",
    "vllm", "transformers", "qwen_vl_utils", "peft", "tqdm",
]:
    sys.modules.setdefault(_mod, MagicMock())

from mirage.driver_common import (  # noqa: E402
    parse_args_with_config,
    build_dedup_report_entry,
    filter_claims_by_modality,
    filter_claims_to_chunks_by_modality,
    load_config,
    _build_output_filename,
)


# ---------------------------------------------------------------------------
# parse_args_with_config
# ---------------------------------------------------------------------------

class TestParseArgsWithConfig(unittest.TestCase):

    def _make_config(self, data):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        json.dump(data, f)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def _fresh_parser(self, prediction_required=True):
        p = argparse.ArgumentParser()
        p.add_argument("--config", type=str, default=None)
        p.add_argument("--prediction", type=str, required=prediction_required)
        p.add_argument("--eval_type", choices=["reference", "collection"], default="reference")
        return p

    def test_required_arg_from_config(self):
        cfg = self._make_config({"prediction": "/data/pred.json"})
        sys.argv = ["test", "--config", cfg]
        args = parse_args_with_config(self._fresh_parser())
        self.assertEqual(args.prediction, "/data/pred.json")

    def test_cli_overrides_config(self):
        cfg = self._make_config({"prediction": "/data/from_config.json"})
        sys.argv = ["test", "--config", cfg, "--prediction", "/data/from_cli.json"]
        args = parse_args_with_config(self._fresh_parser())
        self.assertEqual(args.prediction, "/data/from_cli.json")

    def test_required_arg_missing_without_config_fails(self):
        sys.argv = ["test"]
        with self.assertRaises(SystemExit):
            parse_args_with_config(self._fresh_parser())

    def test_required_arg_on_cli_without_config(self):
        sys.argv = ["test", "--prediction", "/data/direct.json"]
        args = parse_args_with_config(self._fresh_parser())
        self.assertEqual(args.prediction, "/data/direct.json")

    def test_choices_validated_in_config(self):
        cfg = self._make_config({"eval_type": "invalid_mode"})
        sys.argv = ["test", "--config", cfg, "--prediction", "x"]
        with self.assertRaises(SystemExit):
            parse_args_with_config(self._fresh_parser())

    def test_unknown_config_keys_ignored(self):
        cfg = self._make_config({"prediction": "/data/p.json", "bogus_key": 42})
        sys.argv = ["test", "--config", cfg]
        args = parse_args_with_config(self._fresh_parser())
        self.assertEqual(args.prediction, "/data/p.json")
        self.assertFalse(hasattr(args, "bogus_key"))

    def test_no_config_optional_arg_uses_default(self):
        sys.argv = ["test", "--prediction", "x"]
        args = parse_args_with_config(self._fresh_parser())
        self.assertEqual(args.eval_type, "reference")

    def test_config_sets_optional_arg(self):
        cfg = self._make_config({"prediction": "x", "eval_type": "collection"})
        sys.argv = ["test", "--config", cfg]
        args = parse_args_with_config(self._fresh_parser())
        self.assertEqual(args.eval_type, "collection")


# ---------------------------------------------------------------------------
# build_dedup_report_entry
# ---------------------------------------------------------------------------

class TestBuildDedupReport(unittest.TestCase):

    def test_exact_dedup_tracks_removed(self):
        original = ["A", "A", "B", "C", "C", "C"]
        final = ["A", "B", "C"]
        report = build_dedup_report_entry("exact", original, final)
        self.assertEqual(report["mode"], "exact")
        self.assertEqual(report["total_instances"], 6)
        self.assertEqual(report["after_dedup"], 3)
        self.assertEqual(report["exact_duplicates"], {"A": 2, "C": 3})
        self.assertEqual(set(report["claims_kept"]), {"A", "B", "C"})

    def test_semantic_dedup_tracks_removed_claims(self):
        original = ["A", "B", "C", "D"]
        before_semantic = ["A", "B", "C", "D"]
        final = ["A", "C"]  # B and D were semantic dups
        report = build_dedup_report_entry("semantic", original, final, before_semantic)
        self.assertEqual(report["unique_before_semantic"], 4)
        self.assertEqual(sorted(report["claims_removed_semantic"]), ["B", "D"])
        self.assertEqual(set(report["claims_kept"]), {"A", "C"})

    def test_dict_mode_tracks_kept_claims(self):
        original = ["A", "B", "C"]
        final_dict = {"A": ["v1"], "C": ["v3"]}
        before_semantic = ["A", "B", "C"]
        report = build_dedup_report_entry("semantic", original, final_dict, before_semantic)
        self.assertEqual(set(report["claims_kept"]), {"A", "C"})
        self.assertEqual(report["claims_removed_semantic"], ["B"])

    def test_no_duplicates(self):
        original = ["A", "B", "C"]
        final = ["A", "B", "C"]
        report = build_dedup_report_entry("exact", original, final)
        self.assertEqual(report["exact_duplicates"], {})
        self.assertEqual(report["after_dedup"], 3)
        self.assertEqual(report["removed_instances"], 0)


# ---------------------------------------------------------------------------
# filter_claims_by_modality
# ---------------------------------------------------------------------------

class TestFilterClaimsByModality(unittest.TestCase):

    def setUp(self):
        self.claims = ["A", "B", "C", "D"]
        self.claims_to_mod = {
            "A": ["video-text"],
            "B": ["audio-speech", "video-non-text"],
            "C": ["audio-non-speech"],
            "D": [],
        }

    def test_all_returns_everything(self):
        result = filter_claims_by_modality(self.claims, self.claims_to_mod, "all")
        self.assertEqual(result, self.claims)

    def test_family_audio(self):
        result = filter_claims_by_modality(self.claims, self.claims_to_mod, "audio")
        self.assertEqual(result, ["B", "C"])

    def test_family_video(self):
        result = filter_claims_by_modality(self.claims, self.claims_to_mod, "video")
        self.assertEqual(result, ["A", "B"])

    def test_sub_modality(self):
        result = filter_claims_by_modality(self.claims, self.claims_to_mod, "video-text")
        self.assertEqual(result, ["A"])

    def test_exclusive_mode(self):
        result = filter_claims_by_modality(
            self.claims, self.claims_to_mod, "audio", exclusive=True,
        )
        # B has video-non-text too, so only C is exclusively audio
        self.assertEqual(result, ["C"])

    def test_empty_modalities_excluded(self):
        result = filter_claims_by_modality(self.claims, self.claims_to_mod, "video-text")
        self.assertNotIn("D", result)


class TestFilterClaimsToChunksByModality(unittest.TestCase):

    def test_filters_dict_keys(self):
        claims_to_chunks = {"A": ["c1"], "B": ["c2"], "C": ["c3"]}
        claims_to_mod = {"A": ["video-text"], "B": ["audio-speech"], "C": ["audio-speech"]}
        result = filter_claims_to_chunks_by_modality(
            claims_to_chunks, claims_to_mod, "audio",
        )
        self.assertEqual(set(result.keys()), {"B", "C"})

    def test_all_returns_full_dict(self):
        d = {"A": ["c1"], "B": ["c2"]}
        result = filter_claims_to_chunks_by_modality(d, {}, "all")
        self.assertEqual(result, d)


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------

class TestLoadConfig(unittest.TestCase):

    def test_loads_json(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"key": "value", "number": 42}, f)
            path = f.name
        self.addCleanup(os.unlink, path)
        result = load_config(path)
        self.assertEqual(result, {"key": "value", "number": 42})


# ---------------------------------------------------------------------------
# _build_output_filename
# ---------------------------------------------------------------------------

class TestBuildOutputFilename(unittest.TestCase):

    def test_basic(self):
        name = _build_output_filename(
            "preds.json", "reference", "qwen_7b", "info_f1_scores",
        )
        self.assertEqual(name, "preds_reference_info_f1_scores_qwen_7b.json")

    def test_modality_included(self):
        name = _build_output_filename(
            "preds.json", "collection", "clue_api", "info_f1_scores",
            extra_flags={"modality": "video"},
        )
        self.assertIn("modality-video", name)

    def test_modality_all_excluded(self):
        name = _build_output_filename(
            "preds.json", "collection", "clue_api", "info_f1_scores",
            extra_flags={"modality": "all"},
        )
        self.assertNotIn("modality", name)

    def test_dedup_included(self):
        name = _build_output_filename(
            "preds.json", "reference", "api", "info_f1_scores",
            extra_flags={"deduplicate_claims": "exact"},
        )
        self.assertIn("deduplicate_claims-exact", name)

    def test_dedup_none_excluded(self):
        name = _build_output_filename(
            "preds.json", "reference", "api", "info_f1_scores",
            extra_flags={"deduplicate_claims": "none"},
        )
        self.assertNotIn("deduplicate", name)

    def test_collection_modality(self):
        name = _build_output_filename(
            "preds.json", "collection", "clue_api", "cite_f1_scores",
            extra_flags={"collection_modality": "audio", "modality": "all"},
        )
        self.assertIn("collection_modality-audio", name)
        self.assertNotIn("modality-all", name)

    def test_none_values_excluded(self):
        name = _build_output_filename(
            "preds.json", "reference", "api", "info_f1_scores",
            extra_flags={"collection_modality": None, "modality": None},
        )
        self.assertNotIn("collection_modality", name)
        self.assertNotIn("modality", name)

    def test_model_slash_replaced(self):
        name = _build_output_filename(
            "preds.json", "reference", "Qwen/Qwen2.5-7B-Instruct", "info_f1_scores",
        )
        self.assertNotIn("/", name)
        self.assertIn("Qwen-Qwen2.5-7B-Instruct", name)

    def test_multiple_flags_sorted(self):
        name = _build_output_filename(
            "preds.json", "collection", "clue_api", "info_f1_scores",
            extra_flags={"modality": "video", "deduplicate_claims": "exact"},
        )
        # flags should appear in sorted order
        mod_idx = name.index("deduplicate_claims")
        vid_idx = name.index("modality-video")
        self.assertLess(mod_idx, vid_idx)


if __name__ == "__main__":
    unittest.main()
