"""Reproduce CiteF1 failure modes reported by Christian.

Christian's prediction file has three format mismatches that cause 0 recall:
  1. Topic keys use spaces ("Canada convoy protest") vs reference underscores
  2. Citation paths are absolute ("/home/.../vid.mp4") vs reference-relative
  3. Claims are singleton sentences (minor — hurts precision, not recall)

All tests use a mock scorer that always says "yes" so we isolate the
structural/path-matching bugs from model behavior.
"""

import os
import sys
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mirage.metrics.citef1 import judge_inference_llm, f1_score
from mirage.scoring_functions import score_claims_sentences
from citef1 import _load_ref_claims


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_always_yes_scorer():
    """Scorer mock that says 'yes' to every prompt — isolates path logic."""
    scorer = MagicMock()
    scorer.model_name = "mock"
    scorer.score = MagicMock(side_effect=lambda prompts, **kw: ["yes"] * len(prompts))
    return scorer


# Shared fixture data: a small reference with one topic and two claims,
# each backed by a known video.
REF_VIDEO_A = "videos/abc123.mp4"
REF_VIDEO_B = "videos/def456.mp4"

REFERENCE_CLAIMS = {
    "The fire started on April 15.": [REF_VIDEO_A],
    "The spire collapsed during the fire.": [REF_VIDEO_A, REF_VIDEO_B],
}

REFERENCE_VIDEOS_TO_CLAIMS = {
    REF_VIDEO_A: [
        "The fire started on April 15.",
        "The spire collapsed during the fire.",
    ],
    REF_VIDEO_B: [
        "The spire collapsed during the fire.",
    ],
}


# ---------------------------------------------------------------------------
# 1. Citation path mismatch → 0 recall
# ---------------------------------------------------------------------------

class TestCitationPathMismatch:
    """Core bug: pred citations use absolute paths, reference uses relative."""

    @patch("mirage.metrics.citef1.create_scorer")
    def test_absolute_vs_relative_paths_gives_zero_recall(self, mock_create):
        """Christian's citations are /home/.../abc123.mp4 but the reference
        has videos/abc123.mp4.  The dict lookup in judge_inference_llm
        (pred_videos_to_sentences.get(video, [])) misses every video."""
        mock_create.return_value = _make_always_yes_scorer()

        # Prediction cites the SAME videos but with absolute paths
        pred_claims_to_videos = {
            "A fire broke out at Notre-Dame on April 15 [1].": [
                "/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4"
            ],
        }
        pred_videos_to_sentences = {
            "/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4": [
                "A fire broke out at Notre-Dame on April 15 [1].",
            ],
        }

        scores = judge_inference_llm(
            predicted_claims=[pred_claims_to_videos],
            predicted_contexts=["A fire broke out at Notre-Dame on April 15."],
            predicted_videos_to_sentences=[pred_videos_to_sentences],
            reference_claims=[REFERENCE_CLAIMS],
            reference_contexts=["The Notre-Dame fire started on April 15..."],
            reference_videos_to_claims=[REFERENCE_VIDEOS_TO_CLAIMS],
            eval_type="reference",
            scorer="mock",
            return_all_judgments=True,
        )

        recall = scores[0]["recall"]
        assert recall == 0.0, (
            f"Expected 0 recall due to path mismatch, got {recall}"
        )
        for j in scores[0]["recall_judgments"]:
            assert j["supported"] is False

    @patch("mirage.metrics.citef1.create_scorer")
    def test_matching_paths_gives_nonzero_recall(self, mock_create):
        """When citation paths match the reference paths, recall > 0."""
        mock_create.return_value = _make_always_yes_scorer()

        pred_claims_to_videos = {
            "A fire broke out at Notre-Dame on April 15 [1].": [REF_VIDEO_A],
        }
        pred_videos_to_sentences = {
            REF_VIDEO_A: [
                "A fire broke out at Notre-Dame on April 15 [1].",
            ],
            REF_VIDEO_B: [
                "The spire collapsed during the blaze [2].",
            ],
        }

        scores = judge_inference_llm(
            predicted_claims=[pred_claims_to_videos],
            predicted_contexts=["A fire broke out at Notre-Dame..."],
            predicted_videos_to_sentences=[pred_videos_to_sentences],
            reference_claims=[REFERENCE_CLAIMS],
            reference_contexts=["The Notre-Dame fire started on April 15..."],
            reference_videos_to_claims=[REFERENCE_VIDEOS_TO_CLAIMS],
            eval_type="reference",
            scorer="mock",
            return_all_judgments=True,
        )

        recall = scores[0]["recall"]
        assert recall == 1.0, (
            f"Expected 1.0 recall with matching paths + always-yes scorer, got {recall}"
        )


# ---------------------------------------------------------------------------
# 2. Empty sentence groups → scorer gets no prompts → recall 0
# ---------------------------------------------------------------------------

class TestEmptySentenceGroups:
    """When paths don't match, score_claims_sentences receives all-empty
    sentence groups.  The scorer is called with an empty prompt list, and
    no claim can be verified."""

    def test_all_empty_groups_yield_zero_recall(self):
        scorer = _make_always_yes_scorer()

        # Two reference claims, each with empty sentence groups (simulating
        # what happens when pred_videos_to_sentences.get() returns [])
        result = score_claims_sentences(
            hypothesis_claims=[
                "The fire started on April 15.",
                "The spire collapsed.",
            ],
            hypothesis_context="A fire broke out at Notre-Dame.",
            sentences_from_prediction=[
                [[], []],  # claim 1: two videos, both empty
                [[]],      # claim 2: one video, empty
            ],
            scorer=scorer,
            system_prompt="sys",
            user_prompt="[PUT_CONTEXT_HERE] [PUT_CLAIM_HERE] [PUT_VERIFICATION_CONTEXT_HERE]",
            return_all_judgments=True,
        )

        score, judgments = result
        assert score == 0.0
        assert all(j["supported"] is False for j in judgments)
        # The scorer should have been called with empty prompt lists
        for call_args in scorer.score.call_args_list:
            assert call_args.kwargs.get("prompts", call_args[1].get("prompts", [])) == [] or \
                   len(call_args.kwargs.get("prompts", call_args[1].get("prompts", []))) == 0

    def test_nonempty_groups_yield_nonzero_recall(self):
        scorer = _make_always_yes_scorer()

        result = score_claims_sentences(
            hypothesis_claims=["The fire started on April 15."],
            hypothesis_context="A fire broke out at Notre-Dame.",
            sentences_from_prediction=[
                [["A fire broke out at Notre-Dame on April 15."]],
            ],
            scorer=scorer,
            system_prompt="sys",
            user_prompt="[PUT_CONTEXT_HERE] [PUT_CLAIM_HERE] [PUT_VERIFICATION_CONTEXT_HERE]",
            return_all_judgments=True,
        )

        score, judgments = result
        assert score == 1.0
        assert judgments[0]["supported"] is True


# ---------------------------------------------------------------------------
# 3. Precision with path mismatch → empty verification context
# ---------------------------------------------------------------------------

class TestPrecisionWithPathMismatch:
    """When citation paths don't match, ref_videos_to_claims.get() returns []
    for every cited video.  The 'reference context' fed to the scorer is just
    path strings with no actual claims — 'Claims from /path/to/vid.mp4: .'"""

    def test_mismatched_paths_produce_empty_reference_claims(self):
        """Directly verify the precision data-prep loop in judge_inference_llm:
        with mismatched paths, ref_claims_cited contains no real claim text."""

        pred_claims = {
            "The fire started on April 15 [1].": [
                "/absolute/path/abc123.mp4"
            ],
        }

        # Simulate what the precision loop does (lines 60-74 of citef1.py)
        ref_claims_cited = []
        for claim in pred_claims:
            cited_videos = pred_claims[claim]
            for video in cited_videos:
                ref_claims_for_vid = REFERENCE_VIDEOS_TO_CLAIMS.get(video, [])
                claims_as_sent = ". ".join(ref_claims_for_vid)
                claims_as_sent = f"Claims from {video}: {claims_as_sent}."
                if claims_as_sent not in ref_claims_cited:
                    ref_claims_cited.append(claims_as_sent)

        reference_context = " ".join(ref_claims_cited)

        # The reference context should contain NO real claim text
        assert "The fire started" not in reference_context
        assert "spire collapsed" not in reference_context
        # It should only contain the meaningless path string
        assert "/absolute/path/abc123.mp4" in reference_context

    def test_matched_paths_produce_real_reference_claims(self):
        pred_claims = {
            "The fire started on April 15 [1].": [REF_VIDEO_A],
        }

        ref_claims_cited = []
        for claim in pred_claims:
            cited_videos = pred_claims[claim]
            for video in cited_videos:
                ref_claims_for_vid = REFERENCE_VIDEOS_TO_CLAIMS.get(video, [])
                claims_as_sent = ". ".join(ref_claims_for_vid)
                claims_as_sent = f"Claims from {video}: {claims_as_sent}."
                if claims_as_sent not in ref_claims_cited:
                    ref_claims_cited.append(claims_as_sent)

        reference_context = " ".join(ref_claims_cited)

        assert "The fire started on April 15." in reference_context
        assert "spire collapsed" in reference_context


# ---------------------------------------------------------------------------
# 4. Topic key mismatch (driver layer)
# ---------------------------------------------------------------------------

class TestTopicKeyMismatch:
    """Christian's prediction uses spaces in topic keys; the WikiVideo
    reference uses underscores.  Zero topics overlap."""

    CHRISTIAN_TOPICS = [
        "Canada convoy protest",
        "2018 lower Puna eruption",
        "Notre-Dame fire",
        "Hurricane Irma",
        "Launch and commissioning of the James Webb Space Telescope",
    ]

    REFERENCE_TOPICS = [
        "Launch_and_commissioning_of_the_James_Webb_Space_Telescope",
        "2018_lower_Puna_eruption",
        "Notre-Dame_fire",
        "Hurricane_Irma",
        "2018_Anchorage_earthquake",
    ]

    def test_no_topic_overlap_with_spaces(self):
        """Exact string match finds zero overlap."""
        overlap = set(self.CHRISTIAN_TOPICS) & set(self.REFERENCE_TOPICS)
        assert len(overlap) == 0, f"Expected 0 overlap, got {overlap}"

    def test_normalized_topics_do_overlap(self):
        """After replacing spaces with underscores, topics match."""
        normalized = {t.replace(" ", "_") for t in self.CHRISTIAN_TOPICS}
        overlap = normalized & set(self.REFERENCE_TOPICS)
        assert len(overlap) == 4, f"Expected 4 overlapping topics, got {overlap}"

    def test_generic_driver_skips_unmatched_topics(self):
        """The generic citef1.py driver skips prediction instances whose
        key is not in the reference (line 177-179).  With space-vs-underscore
        mismatch, every instance is skipped."""
        prediction_data = {
            "Notre-Dame fire": {"prediction": "...", "sentences": [], "claims": [], "citations": []},
        }
        reference_data = {
            "Notre-Dame_fire": {"article": "...", "claims": {"claim1": {"sources": ["v1"]}}},
        }

        evaluated = []
        for instance in prediction_data:
            if instance not in reference_data:
                continue  # this is what the generic driver does
            evaluated.append(instance)

        assert len(evaluated) == 0, "Should have skipped all topics due to key mismatch"


# ---------------------------------------------------------------------------
# 5. Generic driver _load_ref_claims: source ID format matters
# ---------------------------------------------------------------------------

class TestLoadRefClaims:
    """The generic driver's _load_ref_claims reads source IDs directly from
    the reference JSON.  If the reference uses bare IDs but predictions use
    full paths, the source→claims mapping won't line up."""

    def test_dict_format_with_sources(self):
        ref_instance = {
            "article": "...",
            "claims": {
                "Claim A": {"sources": ["abc123"]},
                "Claim B": {"sources": ["abc123", "def456"]},
            },
        }
        c2s, s2c = _load_ref_claims(ref_instance)

        assert c2s["Claim A"] == ["abc123"]
        assert set(s2c["abc123"]) == {"Claim A", "Claim B"}
        # These bare IDs won't match "/home/.../abc123.mp4"
        assert "/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4" not in s2c

    def test_wikivideo_format_with_supporting_videos(self):
        ref_instance = {
            "article": "...",
            "claims_to_supporting_videos": {
                "Claim A": {
                    "supporting_videos": ["abc123"],
                    "videos_modalities": {"abc123": ["video"]},
                },
            },
        }
        c2s, s2c = _load_ref_claims(ref_instance)

        assert c2s["Claim A"] == ["abc123"]
        assert s2c["abc123"] == ["Claim A"]

    def test_list_format_has_no_sources(self):
        """When reference claims are a plain list (no source mapping),
        sources_to_claims is empty → recall for citations is undefined."""
        ref_instance = {
            "article": "...",
            "claims": ["Claim A", "Claim B"],
        }
        c2s, s2c = _load_ref_claims(ref_instance)

        assert "Claim A" in c2s
        assert c2s["Claim A"] == []
        assert len(s2c) == 0


# ---------------------------------------------------------------------------
# 6. WikiVideo driver path construction
# ---------------------------------------------------------------------------

class TestWikiVideoPathConstruction:
    """The WikiVideo driver builds reference paths as
    os.path.join(video_dir, vid + '.mp4').  Christian's absolute citation
    paths only match if video_dir is set to the exact parent directory."""

    def test_default_video_dir_produces_relative_paths(self):
        video_dir = "videos"
        vid = "abc123"
        ref_path = os.path.join(video_dir, vid + ".mp4")
        christian_path = "/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4"

        assert ref_path == "videos/abc123.mp4"
        assert ref_path != christian_path

    def test_matching_video_dir_produces_matching_paths(self):
        video_dir = "/home/change1/ferraro_user/wikivideo/data/videos/en"
        vid = "abc123"
        ref_path = os.path.join(video_dir, vid + ".mp4")
        christian_path = "/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4"

        assert ref_path == christian_path

    def test_empty_video_dir_produces_bare_filename(self):
        """If --video_dir is not set, the reference path is just 'vid.mp4',
        which won't match any reasonable citation path."""
        video_dir = ""
        vid = "abc123"
        ref_path = os.path.join(video_dir, vid + ".mp4")

        assert ref_path == "abc123.mp4"
        assert ref_path != "videos/abc123.mp4"
        assert ref_path != "/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4"


# ---------------------------------------------------------------------------
# 7. End-to-end: Christian's exact format vs baseline format
# ---------------------------------------------------------------------------

class TestChristianVsBaselineFormat:
    """Side-by-side comparison of Christian's prediction format vs the
    working baseline format, showing exactly where things diverge."""

    def _build_pred_videos_to_sentences(self, sentences, citations):
        """Replicate the driver's loop for building pred_videos_to_sentences."""
        mapping = {}
        for i, sentence in enumerate(sentences):
            for citation in citations[i]:
                if citation not in mapping:
                    mapping[citation] = []
                mapping[citation].append(sentence)
        return mapping

    def test_baseline_format_matches_reference(self):
        """Baseline predictions use relative paths that match the reference."""
        sentences = [
            "The fire started on April 15.",
            "The spire collapsed.",
        ]
        citations = [
            ["videos/abc123.mp4"],
            ["videos/abc123.mp4", "videos/def456.mp4"],
        ]

        v2s = self._build_pred_videos_to_sentences(sentences, citations)

        # These keys match the reference video paths
        assert REF_VIDEO_A in v2s  # "videos/abc123.mp4"
        assert REF_VIDEO_B in v2s  # "videos/def456.mp4"
        assert len(v2s[REF_VIDEO_A]) == 2  # both sentences cite video A

    def test_christian_format_does_not_match_reference(self):
        """Christian's absolute paths don't match the reference paths."""
        sentences = [
            "The fire started on April 15.",
            "The spire collapsed.",
        ]
        citations = [
            ["/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4"],
            ["/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4",
             "/home/change1/ferraro_user/wikivideo/data/videos/en/def456.mp4"],
        ]

        v2s = self._build_pred_videos_to_sentences(sentences, citations)

        # These keys do NOT match the reference video paths
        assert REF_VIDEO_A not in v2s
        assert REF_VIDEO_B not in v2s
        # The data IS there, just under different keys
        assert "/home/change1/ferraro_user/wikivideo/data/videos/en/abc123.mp4" in v2s

    def test_singleton_claims_still_build_correct_v2s(self):
        """Christian's singleton claims (claim = full sentence) don't affect
        the videos_to_sentences mapping — that's built from sentences, not
        claims.  So singleton claims are NOT the cause of 0 recall."""
        sentences = ["Sentence one [1].", "Sentence two [1][2]."]
        # Singleton claims: each claim IS the sentence
        claims = [["Sentence one [1]."], ["Sentence two [1][2]."]]
        # Multi-claim decomposition (baseline style)
        claims_decomposed = [
            ["Sub-claim 1a.", "Sub-claim 1b."],
            ["Sub-claim 2a."],
        ]
        citations = [["videos/abc123.mp4"], ["videos/abc123.mp4", "videos/def456.mp4"]]

        # v2s is the same regardless of claim format
        v2s = self._build_pred_videos_to_sentences(sentences, citations)

        assert REF_VIDEO_A in v2s
        assert len(v2s[REF_VIDEO_A]) == 2
        # Claims don't participate in v2s construction at all
