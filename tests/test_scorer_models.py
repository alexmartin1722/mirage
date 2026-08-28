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
from types import SimpleNamespace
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

from mirage.models import (  # noqa: E402
    APIScorer,
    CLUEAPIScorer,
    CLUEScorer,
    Qwen3_5_Scorer,
    Text2TextVLLMScorer,
    Text2VideoVLLMScorer,
    _decision_from_logprobs,
    create_scorer,
)
from mirage.verdicts import BinaryDecisionError  # noqa: E402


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

    def test_audio_score_fails_closed_when_unsupported(self):
        scorer = APIScorer(supports_audio=False)
        with self.assertRaises(BinaryDecisionError):
            scorer.score(["c1", "c2"], audio_path="/audio.wav")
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


# ---------------------------------------------------------------------------
# Strict binary backend paths
# ---------------------------------------------------------------------------

def _local_output(text="", token_id=None, logprob=None):
    output = MagicMock()
    output.outputs[0].text = text
    if token_id is not None:
        output.outputs[0].logprobs = [
            {token_id: SimpleNamespace(logprob=logprob)}
        ]
    return output


class TestLocalBinaryBackends(unittest.TestCase):
    def test_text_generated_token_retries_only_malformed_items(self):
        llm = MagicMock()
        llm.generate.side_effect = [
            [_local_output("maybe"), _local_output("no")],
            [_local_output("yes")],
        ]
        processor = MagicMock()
        processor.apply_chat_template.side_effect = lambda messages, **_: str(messages)

        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", return_value=llm), \
             patch("mirage.models.AutoProcessor", SimpleNamespace(
                 from_pretrained=MagicMock(return_value=processor))), \
             patch("mirage.models.SamplingParams", side_effect=lambda **kw: SimpleNamespace(**kw)):
            scorer = Text2TextVLLMScorer(
                "test-model", verdict_method="generated_token", verdict_max_retries=1
            )
            decisions = scorer.score_binary(["a", "b"], system_prompt="system")

        self.assertEqual([item.supported for item in decisions], [True, False])
        self.assertEqual([item.attempts for item in decisions], [2, 1])
        self.assertEqual(llm.generate.call_count, 2)
        retry_prompts = llm.generate.call_args_list[1].args[0]
        self.assertEqual(len(retry_prompts), 1)
        params = llm.generate.call_args_list[0].kwargs["sampling_params"]
        self.assertEqual(params.max_tokens, 1)
        self.assertEqual(params.temperature, 0.0)

    def test_text_logits_uses_two_forced_raw_logprob_runs(self):
        llm = MagicMock()
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda label, **_: [11 if label == "yes" else 22]
        llm.get_tokenizer.return_value = tokenizer
        llm.generate.side_effect = [
            [_local_output("yes", 11, -0.2)],
            [_local_output("no", 22, -1.2)],
        ]
        processor = MagicMock()
        processor.apply_chat_template.return_value = "rendered"

        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", return_value=llm), \
             patch("mirage.models.AutoProcessor", SimpleNamespace(
                 from_pretrained=MagicMock(return_value=processor))), \
             patch("mirage.models.SamplingParams", side_effect=lambda **kw: SimpleNamespace(**kw)):
            scorer = Text2TextVLLMScorer("test-model", verdict_method="logits")
            decision = scorer.score_binary(["claim"])[0]

        self.assertTrue(decision.supported)
        self.assertAlmostEqual(decision.yes_logprob, -0.2)
        self.assertAlmostEqual(decision.no_logprob, -1.2)
        self.assertAlmostEqual(decision.logit_margin, 1.0)
        self.assertAlmostEqual(decision.probability_yes, 0.7310585786)
        self.assertEqual(decision.logits_mode, "forced_pair")
        self.assertEqual(llm.generate.call_count, 2)
        yes_params = llm.generate.call_args_list[0].kwargs["sampling_params"]
        no_params = llm.generate.call_args_list[1].kwargs["sampling_params"]
        self.assertEqual(yes_params.allowed_token_ids, [11])
        self.assertEqual(no_params.allowed_token_ids, [22])
        self.assertEqual(yes_params.logprobs, 1)

    def test_text_top_logprobs_uses_one_deterministic_run(self):
        llm = MagicMock()
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda label, **_: [11 if label == "yes" else 22]
        llm.get_tokenizer.return_value = tokenizer
        output = _local_output("yes")
        output.outputs[0].logprobs = [{
            11: SimpleNamespace(logprob=-0.2),
            22: SimpleNamespace(logprob=-1.2),
        }]
        llm.generate.return_value = [output]
        processor = MagicMock()
        processor.apply_chat_template.return_value = "rendered"

        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", return_value=llm), \
             patch("mirage.models.AutoProcessor", SimpleNamespace(
                 from_pretrained=MagicMock(return_value=processor))), \
             patch("mirage.models.SamplingParams", side_effect=lambda **kw: SimpleNamespace(**kw)):
            scorer = Text2TextVLLMScorer(
                "test-model",
                verdict_method="logits",
                verdict_logits_mode="top_logprobs",
            )
            decision = scorer.score_binary(["claim"])[0]

        self.assertTrue(decision.supported)
        self.assertEqual(decision.logits_mode, "top_logprobs")
        self.assertEqual(decision.raw_text, "yes")
        self.assertEqual(llm.generate.call_count, 1)
        params = llm.generate.call_args.kwargs["sampling_params"]
        self.assertEqual(params.logprobs, 20)
        self.assertFalse(hasattr(params, "allowed_token_ids"))

    def test_logits_rejects_multitoken_label(self):
        llm = MagicMock()
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda label, **_: [1, 2] if label == "yes" else [3]
        llm.get_tokenizer.return_value = tokenizer
        processor = MagicMock()
        processor.apply_chat_template.return_value = "rendered"

        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", return_value=llm), \
             patch("mirage.models.AutoProcessor", SimpleNamespace(
                 from_pretrained=MagicMock(return_value=processor))), \
             patch("mirage.models.SamplingParams", side_effect=lambda **kw: SimpleNamespace(**kw)):
            scorer = Text2TextVLLMScorer("test-model", verdict_method="logits")
            with self.assertRaises(BinaryDecisionError):
                scorer.score_binary(["claim"])

    def test_video_processing_failure_raises_instead_of_returning_no(self):
        processor = MagicMock()
        processor.apply_chat_template.return_value = "rendered"
        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", return_value=MagicMock()), \
             patch("mirage.models.AutoProcessor", SimpleNamespace(
                 from_pretrained=MagicMock(return_value=processor))), \
             patch("mirage.models.SamplingParams", side_effect=lambda **kw: SimpleNamespace(**kw)), \
             patch("mirage.models.process_vision_info", side_effect=RuntimeError("bad media")):
            scorer = Text2VideoVLLMScorer("test-model")
            with self.assertRaises(BinaryDecisionError):
                scorer.score_binary(["claim"], context_path="/bad.mp4")
            with self.assertRaises(BinaryDecisionError):
                scorer.score(["claim"], context_path="/bad.mp4")

    def test_qwen_binary_forces_thinking_off_and_rejects_audio(self):
        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", MagicMock()), \
             patch("mirage.models.SamplingParams", side_effect=lambda **kw: SimpleNamespace(**kw)):
            scorer = Qwen3_5_Scorer(
                "test-model", enable_thinking=True,
                verdict_method="generated_token",
            )
            scorer.llm = MagicMock()
            scorer.llm.chat.return_value = [_local_output("yes")]
            decision = scorer.score_binary(["claim"])[0]

        self.assertTrue(decision.supported)
        kwargs = scorer.llm.chat.call_args.kwargs
        self.assertFalse(kwargs["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(kwargs["sampling_params"].max_tokens, 1)
        with self.assertRaises(BinaryDecisionError):
            scorer.score_binary(["claim"], audio_path="/audio.wav")

    def test_qwen_logits_uses_two_forced_chat_calls(self):
        with patch("mirage.models.torch", _torch_mock), \
             patch("mirage.models.LLM", MagicMock()), \
             patch("mirage.models.SamplingParams", side_effect=lambda **kw: SimpleNamespace(**kw)):
            scorer = Qwen3_5_Scorer("test-model", verdict_method="logits")
            scorer.llm = MagicMock()
            tokenizer = MagicMock()
            tokenizer.encode.side_effect = lambda label, **_: [7 if label == "yes" else 8]
            scorer.llm.get_tokenizer.return_value = tokenizer
            scorer.llm.chat.side_effect = [
                [_local_output("yes", 7, -0.1)],
                [_local_output("no", 8, -2.1)],
            ]
            decision = scorer.score_binary(["claim"])[0]

        self.assertTrue(decision.supported)
        self.assertEqual(scorer.llm.chat.call_count, 2)
        for call in scorer.llm.chat.call_args_list:
            self.assertFalse(
                call.kwargs["chat_template_kwargs"]["enable_thinking"]
            )


class TestAPIBinaryBackend(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        _openai_mock.OpenAI.return_value = self.client

    @staticmethod
    def _response(label, logprob=None):
        response = MagicMock()
        choice = response.choices[0]
        choice.message.content = label
        choice.message.reasoning_content = None
        if logprob is not None:
            choice.logprobs.content = [SimpleNamespace(logprob=logprob)]
        return response

    @staticmethod
    def _top_response(label, candidates, *, selected_logprob=None, choices=1):
        if selected_logprob is None:
            target_bytes = list(label.encode("utf-8"))
            selected_logprob = next(
                (
                    candidate.logprob
                    for candidate in candidates
                    if getattr(candidate, "bytes", None) == target_bytes
                ),
                -0.1,
            )
        position = SimpleNamespace(
            token=label,
            bytes=list(label.encode("utf-8")),
            logprob=selected_logprob,
            top_logprobs=candidates,
        )
        choice = SimpleNamespace(
            message=SimpleNamespace(content=label, reasoning_content=None),
            logprobs=SimpleNamespace(content=[position]),
        )
        return SimpleNamespace(choices=[choice] * choices)

    def test_generated_token_retries_malformed_and_forces_binary_settings(self):
        scorer = APIScorer(
            verdict_method="generated_token",
            verdict_max_retries=1,
            enable_thinking=True,
            max_tokens=99,
        )
        self.client.chat.completions.create.side_effect = [
            self._response("maybe"),
            self._response("yes"),
        ]
        decision = scorer.score_binary(["claim"])[0]

        self.assertTrue(decision.supported)
        self.assertEqual(decision.attempts, 2)
        kwargs = self.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["max_tokens"], 1)
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertFalse(kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"])

    def test_persistent_content_filter_raises_instead_of_fabricating_no(self):
        scorer = APIScorer()
        failing_call = MagicMock(side_effect=RuntimeError("data_inspection"))
        with patch("mirage.models.time.sleep"):
            with self.assertRaises(RuntimeError):
                scorer._call_with_retry(failing_call, max_retries=1, base_delay=0)
        self.assertEqual(failing_call.call_count, 2)

    def test_logits_uses_separately_forced_raw_label_logprobs(self):
        scorer = APIScorer(verdict_method="logits")
        scorer._binary_token_ids = {"yes": 101, "no": 202}
        self.client.chat.completions.create.side_effect = [
            self._response("yes", -2.0),
            self._response("no", -0.5),
        ]
        decision = scorer.score_binary(["claim"])[0]

        self.assertFalse(decision.supported)
        self.assertAlmostEqual(decision.logit_margin, -1.5)
        self.assertAlmostEqual(decision.probability_yes, 0.1824255238)
        first = self.client.chat.completions.create.call_args_list[0].kwargs
        second = self.client.chat.completions.create.call_args_list[1].kwargs
        self.assertEqual(first["extra_body"]["allowed_token_ids"], [101])
        self.assertEqual(second["extra_body"]["allowed_token_ids"], [202])
        self.assertTrue(first["logprobs"])
        self.assertFalse(first["stream"])
        self.assertEqual(decision.logits_mode, "forced_pair")

    def test_top_logprobs_uses_one_call_and_exact_lowercase_candidates(self):
        scorer = APIScorer(
            verdict_method="logits",
            verdict_logits_mode="top_logprobs",
            verdict_token_ids={"yes": 101, "no": 202},
        )
        candidates = [
            SimpleNamespace(token="yes", bytes=[121, 101, 115], logprob=-0.25),
            SimpleNamespace(token="no", bytes=[110, 111], logprob=-1.25),
            SimpleNamespace(token=" yes", bytes=[32, 121, 101, 115], logprob=-0.01),
        ]
        self.client.chat.completions.create.return_value = self._top_response(
            "yes", candidates
        )

        with patch.object(
            scorer,
            "_remote_single_token_id",
            side_effect=AssertionError("explicit IDs must bypass /tokenize"),
        ):
            decision = scorer.score_binary(["claim"])[0]

        self.assertTrue(decision.supported)
        self.assertEqual(decision.logits_mode, "top_logprobs")
        self.assertEqual(decision.raw_text, "yes")
        self.assertAlmostEqual(decision.probability_yes, 0.7310585786)
        self.assertEqual(self.client.chat.completions.create.call_count, 1)
        kwargs = self.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(kwargs["max_tokens"], 1)
        self.assertEqual(kwargs["top_logprobs"], 20)
        self.assertTrue(kwargs["logprobs"])
        self.assertFalse(kwargs["stream"])
        self.assertEqual(
            kwargs["extra_body"]["allowed_token_ids"], [101, 202]
        )
        self.assertFalse(
            kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"]
        )

    def test_top_logprobs_fails_closed_on_alias_missing_or_duplicate(self):
        scorer = APIScorer(
            verdict_method="logits",
            verdict_logits_mode="top_logprobs",
            verdict_token_ids={"yes": 101, "no": 202},
        )
        valid_no = SimpleNamespace(token="no", bytes=[110, 111], logprob=-1.0)
        cases = [
            [
                SimpleNamespace(
                    token="yes", bytes=[32, 121, 101, 115], logprob=-0.1
                ),
                valid_no,
            ],
            [
                SimpleNamespace(token="yes", bytes=[121, 101, 115], logprob=-0.1),
                SimpleNamespace(token="yes", bytes=[121, 101, 115], logprob=-0.2),
                valid_no,
            ],
            [
                SimpleNamespace(token="yes", bytes=[121, 101, 115], logprob=-0.1),
                SimpleNamespace(token="no", bytes=[110, 111], logprob=float("nan")),
            ],
            [
                SimpleNamespace(token="YES", bytes=[121, 101, 115], logprob=-0.1),
                valid_no,
            ],
        ]
        for candidates in cases:
            with self.subTest(candidates=candidates):
                self.client.chat.completions.create.reset_mock()
                self.client.chat.completions.create.return_value = self._top_response(
                    "yes", candidates
                )
                with self.assertRaises(BinaryDecisionError):
                    scorer.score_binary(["claim"])

    def test_top_logprobs_discovers_ids_before_building_allowlist(self):
        scorer = APIScorer(
            verdict_method="logits",
            verdict_logits_mode="top_logprobs",
        )
        candidates = [
            SimpleNamespace(token="yes", bytes=[121, 101, 115], logprob=-0.2),
            SimpleNamespace(token="no", bytes=[110, 111], logprob=-1.2),
            SimpleNamespace(token="maybe", bytes=[109, 97, 121, 98, 101], logprob=-2.0),
        ]
        self.client.chat.completions.create.return_value = self._top_response(
            "yes", candidates
        )
        with patch.object(
            scorer,
            "_remote_single_token_id",
            side_effect=lambda label: 11 if label == "yes" else 22,
        ) as tokenize:
            scorer.score_binary(["claim"])

        self.assertEqual(tokenize.call_count, 2)
        kwargs = self.client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["extra_body"]["allowed_token_ids"], [11, 22])

    def test_top_logprobs_rejects_allowlist_processed_candidate_set(self):
        scorer = APIScorer(
            verdict_method="logits",
            verdict_logits_mode="top_logprobs",
            verdict_token_ids={"yes": 101, "no": 202},
        )
        candidates = [
            SimpleNamespace(token="yes", bytes=[121, 101, 115], logprob=-0.2),
            SimpleNamespace(token="no", bytes=[110, 111], logprob=-1.2),
        ]
        self.client.chat.completions.create.return_value = self._top_response(
            "yes", candidates
        )

        with self.assertRaisesRegex(BinaryDecisionError, "full-vocabulary"):
            scorer.score_binary(["claim"])

    def test_top_logprobs_validates_choice_output_and_selected_logprob(self):
        scorer = APIScorer(
            verdict_method="logits",
            verdict_logits_mode="top_logprobs",
            verdict_token_ids={"yes": 101, "no": 202},
        )
        candidates = [
            SimpleNamespace(token="yes", bytes=[121, 101, 115], logprob=-0.2),
            SimpleNamespace(token="no", bytes=[110, 111], logprob=-1.2),
            SimpleNamespace(token="maybe", bytes=[109, 97, 121, 98, 101], logprob=-2.0),
        ]
        invalid_responses = [
            self._top_response("yes", candidates, choices=2),
            self._top_response("Yes", candidates, selected_logprob=-0.2),
            self._top_response("yes", candidates, selected_logprob=-0.3),
        ]
        response_with_two_positions = self._top_response("yes", candidates)
        response_with_two_positions.choices[0].logprobs.content *= 2
        invalid_responses.append(response_with_two_positions)

        for response in invalid_responses:
            with self.subTest(response=response):
                self.client.chat.completions.create.reset_mock()
                self.client.chat.completions.create.return_value = response
                with self.assertRaises(BinaryDecisionError):
                    scorer.score_binary(["claim"])

    def test_explicit_logits_token_ids_bypass_remote_tokenize_discovery(self):
        scorer = APIScorer(
            verdict_method="logits",
            verdict_token_ids={"yes": 9405, "no": 2083},
        )
        self.client.chat.completions.create.side_effect = [
            self._response("yes", -0.25),
            self._response("no", -1.25),
        ]

        with patch.object(
            scorer,
            "_remote_single_token_id",
            side_effect=AssertionError("/tokenize discovery must not run"),
        ):
            decision = scorer.score_binary(["claim"])[0]

        self.assertTrue(decision.supported)
        calls = self.client.chat.completions.create.call_args_list
        self.assertEqual(
            calls[0].kwargs["extra_body"]["allowed_token_ids"], [9405]
        )
        self.assertEqual(
            calls[1].kwargs["extra_body"]["allowed_token_ids"], [2083]
        )

    def test_constructor_rejects_invalid_explicit_logits_token_ids(self):
        invalid_values = [
            {},
            {"yes": 1},
            {"yes": 1, "no": 2, "other": 3},
            {"yes": True, "no": 2},
            {"yes": -1, "no": 2},
            {"yes": 2, "no": 2},
        ]
        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(ValueError):
                APIScorer(verdict_method="logits", verdict_token_ids=value)

    def test_logits_tokenizes_labels_at_vllm_root_endpoint(self):
        scorer = APIScorer(
            api_base="http://judge.example/service/v1/",
            api_model="test-model",
            verdict_method="logits",
        )
        response = MagicMock()
        response.json.return_value = {"tokens": [123], "token_strs": ["yes"]}
        with patch("requests.post", return_value=response) as post:
            token_id = scorer._remote_single_token_id("yes")
        self.assertEqual(token_id, 123)
        self.assertEqual(
            post.call_args.args[0], "http://judge.example/service/tokenize"
        )
        self.assertFalse(post.call_args.kwargs["json"]["add_special_tokens"])

    def test_logits_rejects_streaming_and_processed_logprobs(self):
        streaming = APIScorer(verdict_method="logits", stream=True)
        with self.assertRaises(BinaryDecisionError):
            streaming.score_binary(["claim"])

        scorer = APIScorer(verdict_method="logits")
        scorer._binary_token_ids = {"yes": 101, "no": 202}
        self.client.chat.completions.create.side_effect = [
            self._response("yes", 0.0),
            self._response("no", 0.0),
        ]
        with self.assertRaises(BinaryDecisionError):
            scorer.score_binary(["claim"])

    def test_binary_audiovisual_without_audio_support_fails_closed(self):
        scorer = APIScorer(verdict_method="generated_token", supports_audio=False)
        with self.assertRaises(BinaryDecisionError):
            scorer.score_binary(
                ["claim"], context_path="/video.mp4", mode="audiovisual"
            )


class TestNativeAndFactoryBinaryBackends(unittest.TestCase):
    def test_clue_native_paths_validate_and_threshold_probabilities(self):
        local = CLUEScorer.__new__(CLUEScorer)
        local.score = MagicMock(return_value=[0.75, 0.25])
        decisions = local.score_binary(["a", "b"], ["ctx", "ctx"])
        self.assertEqual([item.supported for item in decisions], [True, False])
        self.assertEqual([item.method for item in decisions], ["native", "native"])

        remote = CLUEAPIScorer.__new__(CLUEAPIScorer)
        remote.score = MagicMock(return_value=[float("nan")])
        with self.assertRaises(BinaryDecisionError):
            remote.score_binary(["a"], ["ctx"])

        for invalid_score in (True, "0.9"):
            remote.score = MagicMock(return_value=[invalid_score])
            with self.assertRaises(BinaryDecisionError):
                remote.score_binary(["a"], ["ctx"])

    def test_positive_values_are_not_valid_logprobs(self):
        with self.assertRaises(BinaryDecisionError):
            _decision_from_logprobs(0.1, -0.2)

    def test_clue_rejects_explicit_generative_methods(self):
        with self.assertRaises(BinaryDecisionError):
            CLUEAPIScorer(verdict_method="generated_token")
        scorer = CLUEAPIScorer(verdict_method="native")
        self.assertEqual(scorer.verdict_method, "native")

    def test_factory_propagates_binary_options_without_leaking_api_kwargs(self):
        with patch("mirage.models.Text2TextVLLMScorer") as scorer_class:
            create_scorer(
                "some-local-model",
                api_config={
                    "api_base": "http://unused/v1",
                    "verdict_method": "logits",
                    "verdict_max_retries": 4,
                },
            )
        scorer_class.assert_called_once_with(
            model_name="some-local-model",
            verdict_method="logits",
            verdict_max_retries=4,
            verdict_logits_mode="forced_pair",
        )

    def test_factory_passes_explicit_token_ids_to_api_scorer(self):
        config = {
            "api_base": "http://judge.example/v1",
            "api_model": "Qwen/Qwen3.5-27B",
            "verdict_method": "logits",
            "verdict_max_retries": 2,
            "verdict_token_ids": {"yes": 9405, "no": 2083},
        }
        with patch("mirage.models.APIScorer") as scorer_class:
            create_scorer("API", api_config=config)

        scorer_class.assert_called_once_with(**config)


class TestLabelLogprobTiePolicy(unittest.TestCase):
    """An exact yes/no tie must be resolvable, and always recorded.

    bf16 logits put a genuinely undecided judgment on an exact tie often enough
    (~0.5% of decisions) that aborting makes the logits verdict method
    unrunnable over a full calibration pool -- which would remove the
    generated-token-versus-logprob comparison entirely.
    """

    def _tie(self, **kwargs):
        from mirage.models import _decision_from_logprobs

        tied = -0.6934841275215149
        return _decision_from_logprobs(tied, tied, **kwargs)

    def test_default_policy_still_refuses_to_invent_a_verdict(self):
        from mirage.verdicts import BinaryDecisionError

        with self.assertRaises(BinaryDecisionError):
            self._tie(logits_mode="top_logprobs")

    def test_conservative_negative_resolves_and_marks_the_tie(self):
        decision = self._tie(
            logits_mode="top_logprobs", tie_policy="conservative_negative"
        )
        self.assertFalse(decision.supported)
        self.assertEqual(decision.tie_resolution, "conservative_negative")
        self.assertEqual(decision.probability_yes, 0.5)
        self.assertEqual(decision.logit_margin, 0.0)
        # Must survive strict batch validation rather than read as malformed.
        self.assertEqual(decision.status, "ok")

    def test_an_untied_margin_is_never_marked_as_a_tie(self):
        from mirage.models import _decision_from_logprobs

        decision = _decision_from_logprobs(
            -0.63298, -0.75798, tie_policy="conservative_negative"
        )
        self.assertTrue(decision.supported)
        self.assertIsNone(decision.tie_resolution)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            self._tie(tie_policy="coin_flip")

    def test_resolved_ties_pass_strict_batch_validation(self):
        from mirage.verdicts import request_binary_decisions

        decision = self._tie(
            logits_mode="top_logprobs", tie_policy="conservative_negative"
        )
        scorer = SimpleNamespace(score_binary=lambda **_kwargs: [decision])
        results = request_binary_decisions(scorer, expected_count=1)
        self.assertEqual(results[0].tie_resolution, "conservative_negative")

    def test_a_tie_cannot_be_recorded_as_supported(self):
        from mirage.verdicts import BinaryDecision, BinaryDecisionError

        with self.assertRaises(BinaryDecisionError):
            BinaryDecision(
                supported=True,
                method="logits",
                tie_resolution="conservative_negative",
            )


if __name__ == "__main__":
    unittest.main()
