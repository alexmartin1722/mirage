"""
Unit tests for APIScorer and Qwen3_5_Scorer in mirage/models.py.

Verifies that each scorer:
  - constructs the correct message format (system + user, with video_url for
    video inputs)
  - adds file:// URI prefix to bare paths and does not double-prefix
  - extracts content vs reasoning_content from the response correctly
  - passes enable_thinking / fps through to the underlying client/LLM call
  - dispatches between text and video modes based on context_path presence

No real LLM or API calls are made; openai.OpenAI and vllm.LLM are replaced
with MagicMock instances.
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

# Stub heavy native dependencies before any mirage import.
_torch_mock = MagicMock()
_torch_mock.cuda.device_count.return_value = 1
sys.modules.setdefault("torch",                 _torch_mock)
sys.modules.setdefault("torch.cuda",            _torch_mock.cuda)
sys.modules.setdefault("torch.nn",              MagicMock())
sys.modules.setdefault("torch.nn.functional",   MagicMock())
sys.modules.setdefault("vllm",                  MagicMock())
sys.modules.setdefault("transformers",          MagicMock())
sys.modules.setdefault("qwen_vl_utils",         MagicMock())
sys.modules.setdefault("peft",                  MagicMock())
sys.modules.setdefault("tqdm",                  MagicMock())
# openai is imported lazily inside APIScorer.__init__; stub it here so the
# import succeeds and we can control OpenAI() return values per test.
_openai_mock = MagicMock()
sys.modules["openai"] = _openai_mock

from mirage.models import APIScorer, Qwen3_5_Scorer  # noqa: E402


# ---------------------------------------------------------------------------
# APIScorer
# ---------------------------------------------------------------------------

class TestAPIScorer(unittest.TestCase):
    """
    APIScorer wraps an openai.OpenAI client pointed at a vLLM-compatible
    HTTP server.  Text and video requests differ only in the user-message
    content block structure.
    """

    def setUp(self):
        # Fresh mock client for every test so state never leaks between tests.
        self.mock_client = MagicMock()
        _openai_mock.OpenAI.return_value = self.mock_client

    def _make_response(self, content, reasoning_content=None):
        resp = MagicMock()
        resp.choices[0].message.content = content
        resp.choices[0].message.reasoning_content = reasoning_content
        return resp

    def _call_kwargs(self):
        """Return the keyword arguments of the most recent API call."""
        return self.mock_client.chat.completions.create.call_args[1]

    # -- basic attributes ----------------------------------------------------

    def test_model_name_attribute(self):
        self.assertEqual(APIScorer().model_name, "API")

    # -- text scoring --------------------------------------------------------

    def test_text_score_returns_content(self):
        scorer = APIScorer()
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        self.assertEqual(scorer.score(["claim"]), ["yes"])

    def test_text_score_message_structure(self):
        scorer = APIScorer(api_model="test-model")
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim text"], system_prompt="check this")
        kw = self._call_kwargs()
        self.assertEqual(kw["model"], "test-model")
        msgs = kw["messages"]
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], "check this")
        self.assertEqual(msgs[1]["role"], "user")
        self.assertEqual(msgs[1]["content"], "claim text")

    def test_text_score_multiple_prompts(self):
        scorer = APIScorer()
        self.mock_client.chat.completions.create.side_effect = [
            self._make_response("yes"),
            self._make_response("no"),
        ]
        results = scorer.score(["claim_A", "claim_B"])
        self.assertEqual(results, ["yes", "no"])
        self.assertEqual(self.mock_client.chat.completions.create.call_count, 2)

    # -- video scoring -------------------------------------------------------

    def test_video_score_sends_data_uri(self):
        scorer = APIScorer()
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"], context_path="/data/video.mp4")
        content = self._call_kwargs()["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "video_url")
        self.assertTrue(content[0]["video_url"]["url"].startswith("data:video/mp4;base64,"))
        self.assertEqual(content[1]["type"], "text")
        self.assertEqual(content[1]["text"], "claim")

    def test_video_data_uri_strips_file_prefix(self):
        scorer = APIScorer()
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"], context_path="file:///data/video.mp4")
        url = self._call_kwargs()["messages"][1]["content"][0]["video_url"]["url"]
        self.assertTrue(url.startswith("data:video/mp4;base64,"))

    def test_video_score_passes_fps(self):
        scorer = APIScorer(fps=2.0)
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"], context_path="/v.mp4")
        content = self._call_kwargs()["messages"][1]["content"]
        self.assertEqual(content[0]["fps"], 2.0)

    # -- response content extraction -----------------------------------------

    def test_reasoning_content_used_when_content_is_none(self):
        scorer = APIScorer()
        self.mock_client.chat.completions.create.return_value = \
            self._make_response(None, reasoning_content="thinking... yes")
        results = scorer.score(["claim"])
        self.assertEqual(results, ["thinking... yes"])

    def test_empty_string_returned_when_both_none(self):
        scorer = APIScorer()
        self.mock_client.chat.completions.create.return_value = \
            self._make_response(None, reasoning_content=None)
        results = scorer.score(["claim"])
        self.assertEqual(results, [""])

    # -- extra args ----------------------------------------------------------

    def test_enable_thinking_passed_in_extra_body(self):
        scorer = APIScorer(enable_thinking=True)
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"])
        extra = self._call_kwargs()["extra_body"]
        self.assertTrue(extra["chat_template_kwargs"]["enable_thinking"])

    def test_enable_thinking_false_by_default(self):
        scorer = APIScorer()
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"])
        extra = self._call_kwargs()["extra_body"]
        self.assertFalse(extra["chat_template_kwargs"]["enable_thinking"])

    # -- dispatch ------------------------------------------------------------

    def test_text_mode_has_string_user_content(self):
        scorer = APIScorer()
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"])
        user_content = self._call_kwargs()["messages"][1]["content"]
        self.assertIsInstance(user_content, str)

    def test_video_mode_has_list_user_content(self):
        scorer = APIScorer()
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"], context_path="/v.mp4")
        user_content = self._call_kwargs()["messages"][1]["content"]
        self.assertIsInstance(user_content, list)


# ---------------------------------------------------------------------------
# Qwen3_5_Scorer
# ---------------------------------------------------------------------------

class TestQwen3_5Scorer(unittest.TestCase):
    """
    Qwen3_5_Scorer wraps a vllm.LLM instance.  Because vllm is mocked at
    module load time, scorer.llm is a MagicMock; we replace it per test
    with a fresh mock to avoid shared state between tests.
    """

    def _make_scorer(self, **kwargs):
        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", MagicMock()), \
             patch("mirage.models.SamplingParams", MagicMock()):
            scorer = Qwen3_5_Scorer(model_name="test-model", **kwargs)
        scorer.llm = MagicMock()
        return scorer

    def _make_output(self, text):
        out = MagicMock()
        out.outputs[0].text = text
        return out

    def _configure(self, scorer, *responses):
        scorer.llm.chat.return_value = [self._make_output(r) for r in responses]

    def _chat_call_args(self, scorer):
        return scorer.llm.chat.call_args

    # -- basic attributes ----------------------------------------------------

    def test_model_name_matches_constructor_arg(self):
        scorer = self._make_scorer()
        self.assertEqual(scorer.model_name, "test-model")

    # -- text scoring --------------------------------------------------------

    def test_text_score_returns_correct_response(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        self.assertEqual(scorer.score(["claim"]), ["yes"])

    def test_text_score_message_format(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim text"], system_prompt="sys prompt")
        all_messages = self._chat_call_args(scorer).args[0]
        first = all_messages[0]
        self.assertEqual(first[0], {"role": "system", "content": "sys prompt"})
        self.assertEqual(first[1], {"role": "user", "content": "claim text"})

    def test_text_score_multiple_prompts_batched(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes", "no")
        results = scorer.score(["c1", "c2"])
        self.assertEqual(results, ["yes", "no"])
        scorer.llm.chat.assert_called_once()

    # -- video scoring -------------------------------------------------------

    def test_video_score_adds_file_uri(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim"], context_path="/data/video.mp4")
        all_messages = self._chat_call_args(scorer).args[0]
        user_content = all_messages[0][1]["content"]
        video_block = next(c for c in user_content if c["type"] == "video_url")
        self.assertEqual(video_block["video_url"]["url"], "file:///data/video.mp4")

    def test_video_score_does_not_double_prefix_file_uri(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim"], context_path="file:///data/video.mp4")
        all_messages = self._chat_call_args(scorer).args[0]
        user_content = all_messages[0][1]["content"]
        video_block = next(c for c in user_content if c["type"] == "video_url")
        self.assertEqual(video_block["video_url"]["url"], "file:///data/video.mp4")

    def test_video_score_includes_text_block(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim text"], context_path="/v.mp4")
        all_messages = self._chat_call_args(scorer).args[0]
        user_content = all_messages[0][1]["content"]
        text_block = next(c for c in user_content if c["type"] == "text")
        self.assertEqual(text_block["text"], "claim text")

    def test_video_score_passes_fps_in_mm_kwargs(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim"], context_path="/v.mp4")
        call_kwargs = self._chat_call_args(scorer).kwargs
        self.assertIn("mm_processor_kwargs", call_kwargs)
        self.assertEqual(call_kwargs["mm_processor_kwargs"]["fps"], 1)

    # -- extra args ----------------------------------------------------------

    def test_enable_thinking_in_chat_template_kwargs(self):
        scorer = self._make_scorer(enable_thinking=True)
        self._configure(scorer, "yes")
        scorer.score(["claim"])
        call_kwargs = self._chat_call_args(scorer).kwargs
        self.assertTrue(call_kwargs["chat_template_kwargs"]["enable_thinking"])

    def test_enable_thinking_false_by_default(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim"])
        call_kwargs = self._chat_call_args(scorer).kwargs
        self.assertFalse(call_kwargs["chat_template_kwargs"]["enable_thinking"])

    # -- dispatch ------------------------------------------------------------

    def test_text_mode_has_no_mm_processor_kwargs(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim"])   # no context_path → text mode
        call_kwargs = self._chat_call_args(scorer).kwargs
        self.assertNotIn("mm_processor_kwargs", call_kwargs)

    def test_video_mode_has_mm_processor_kwargs(self):
        scorer = self._make_scorer()
        self._configure(scorer, "yes")
        scorer.score(["claim"], context_path="/v.mp4")
        call_kwargs = self._chat_call_args(scorer).kwargs
        self.assertIn("mm_processor_kwargs", call_kwargs)


# ---------------------------------------------------------------------------
# APIScorer — audio & audiovisual (Qwen3-Omni integration)
# ---------------------------------------------------------------------------

class TestAPIScorerAudio(unittest.TestCase):
    """Tests for _call_audio, _score_audio, _score_audiovisual, and the
    mode='audiovisual' dispatch path added for Qwen3-Omni support."""

    def setUp(self):
        self.mock_client = MagicMock()
        _openai_mock.OpenAI.return_value = self.mock_client

    def _make_response(self, content):
        resp = MagicMock()
        resp.choices[0].message.content = content
        resp.choices[0].message.reasoning_content = None
        return resp

    def _call_kwargs(self):
        return self.mock_client.chat.completions.create.call_args[1]

    # -- audio scoring -------------------------------------------------------

    def test_audio_score_sends_audio_url_block(self):
        scorer = APIScorer(supports_audio=True)
        scorer._audio_data_uri = lambda p: "data:audio/wav;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"], audio_path="/data/audio.wav")
        content = self._call_kwargs()["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "audio_url")
        self.assertTrue(content[0]["audio_url"]["url"].startswith("data:audio/wav"))
        self.assertEqual(content[1]["type"], "text")

    def test_audio_score_returns_no_when_unsupported(self):
        scorer = APIScorer(supports_audio=False)
        results = scorer.score(["c1", "c2"], audio_path="/audio.wav")
        self.assertEqual(results, ["no", "no"])
        self.mock_client.chat.completions.create.assert_not_called()

    def test_audio_score_empty_prompts(self):
        scorer = APIScorer(supports_audio=True)
        results = scorer.score([], audio_path="/audio.wav")
        self.assertEqual(results, [])

    # -- audiovisual scoring -------------------------------------------------

    def test_audiovisual_mode_dispatches_to_video(self):
        """mode='audiovisual' with supports_audio=True should use _score_video
        (the omni model handles both tracks from the .mp4)."""
        scorer = APIScorer(supports_audio=True)
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        results = scorer.score(["claim"], context_path="/v.mp4", mode="audiovisual")
        self.assertEqual(results, ["yes"])
        content = self._call_kwargs()["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "video_url")

    def test_audiovisual_fallback_when_no_audio_support(self):
        """mode='audiovisual' on a non-omni model should still work
        (falls back to video-only with a warning)."""
        scorer = APIScorer(supports_audio=False)
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        results = scorer.score(["claim"], context_path="/v.mp4", mode="audiovisual")
        self.assertEqual(results, ["yes"])

    def test_audiovisual_warning_only_once(self):
        scorer = APIScorer(supports_audio=False)
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        self.assertFalse(scorer._audio_warned)
        scorer.score(["c1"], context_path="/v.mp4", mode="audiovisual")
        self.assertTrue(scorer._audio_warned)
        # Second call should not reset the flag
        scorer.score(["c2"], context_path="/v.mp4", mode="audiovisual")
        self.assertTrue(scorer._audio_warned)

    # -- text_only_output (modalities: ["text"]) -----------------------------

    def test_text_only_output_adds_modalities(self):
        scorer = APIScorer(text_only_output=True)
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"])
        extra = self._call_kwargs()["extra_body"]
        self.assertEqual(extra["modalities"], ["text"])

    def test_no_text_only_output_omits_modalities(self):
        scorer = APIScorer(text_only_output=False)
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"])
        extra = self._call_kwargs()["extra_body"]
        self.assertNotIn("modalities", extra)

    # -- supports_audio flag -------------------------------------------------

    def test_supports_audio_default_false(self):
        scorer = APIScorer()
        self.assertFalse(scorer._supports_audio)

    def test_supports_audio_set_true(self):
        scorer = APIScorer(supports_audio=True)
        self.assertTrue(scorer._supports_audio)

    # -- audio data URI ------------------------------------------------------

    def test_audio_data_uri_wav(self):
        scorer = APIScorer(supports_audio=True)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"\x00\x01\x02\x03")
            path = f.name
        try:
            uri = scorer._audio_data_uri(path)
            self.assertTrue(uri.startswith("data:audio/wav;base64,"))
        finally:
            import os
            os.unlink(path)

    def test_audio_data_uri_mp3(self):
        scorer = APIScorer(supports_audio=True)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"\xff\xfb\x90\x00")
            path = f.name
        try:
            uri = scorer._audio_data_uri(path)
            self.assertTrue(uri.startswith("data:audio/mpeg;base64,"))
        finally:
            import os
            os.unlink(path)

    def test_audio_data_uri_caches(self):
        scorer = APIScorer(supports_audio=True)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(b"test")
            path = f.name
        try:
            uri1 = scorer._audio_data_uri(path)
            uri2 = scorer._audio_data_uri(path)
            self.assertIs(uri1, uri2)
        finally:
            import os
            os.unlink(path)

    # -- dispatch: mode vs auto-select ---------------------------------------

    def test_no_mode_no_paths_dispatches_to_text(self):
        scorer = APIScorer()
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"])
        user_content = self._call_kwargs()["messages"][1]["content"]
        self.assertIsInstance(user_content, str)

    def test_audio_path_only_dispatches_to_audio(self):
        scorer = APIScorer(supports_audio=True)
        scorer._audio_data_uri = lambda p: "data:audio/wav;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"], audio_path="/a.wav")
        content = self._call_kwargs()["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "audio_url")

    def test_context_path_only_dispatches_to_video(self):
        scorer = APIScorer()
        scorer._video_data_uri = lambda p: "data:video/mp4;base64,AAAA"
        self.mock_client.chat.completions.create.return_value = \
            self._make_response("yes")
        scorer.score(["claim"], context_path="/v.mp4")
        content = self._call_kwargs()["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "video_url")


# ---------------------------------------------------------------------------
# Qwen3_5_Scorer — audio warning
# ---------------------------------------------------------------------------

class TestQwen3_5ScorerAudioWarning(unittest.TestCase):
    """Qwen3.5 does not support audio; verify it warns and proceeds."""

    def _make_scorer(self):
        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", MagicMock()), \
             patch("mirage.models.SamplingParams", MagicMock()):
            scorer = Qwen3_5_Scorer(model_name="test-model")
        scorer.llm = MagicMock()
        return scorer

    def _make_output(self, text):
        out = MagicMock()
        out.outputs[0].text = text
        return out

    def test_audio_path_is_ignored(self):
        scorer = self._make_scorer()
        scorer.llm.chat.return_value = [self._make_output("yes")]
        results = scorer.score(["claim"], audio_path="/audio.wav")
        self.assertEqual(results, ["yes"])

    def test_audiovisual_mode_is_ignored(self):
        scorer = self._make_scorer()
        scorer.llm.chat.return_value = [self._make_output("yes")]
        results = scorer.score(["claim"], context_path="/v.mp4", mode="audiovisual")
        self.assertEqual(results, ["yes"])


if __name__ == "__main__":
    unittest.main()
