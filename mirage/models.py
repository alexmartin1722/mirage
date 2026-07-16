from typing import Any, Dict, List, Literal, Optional
from collections import OrderedDict
import base64
import getpass
import os
import sys
import time

from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT
)


import logging

logger = logging.getLogger(__name__)

try:
    import torch
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info
except ImportError:
    torch = None
    LLM = None
    SamplingParams = None
    AutoProcessor = None
    process_vision_info = None


class Text2TextVLLMScorer():
    def __init__(
        self,
        model_name: str,
        vlm_config: Optional[Dict] = None,
    ):
        self.model_name = model_name
        self.visible_devices = torch.cuda.device_count()
        self.llm = LLM(
            model=model_name,
            enable_prefix_caching=True,
            tensor_parallel_size=self.visible_devices,
            gpu_memory_utilization=0.9,
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=10,
        )

    def score(
        self,
        prompts: List[str],
        system_prompt: str = CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    ) -> List[str]:

        all_messages = []

        for prompt in prompts:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            all_messages.append(prompt)

        outputs = self.llm.generate(all_messages, sampling_params=self.sampling_params)
        return [output.outputs[0].text for output in outputs]


class Text2VideoVLLMScorer():
    def __init__(
        self,
        model_name: str,
        max_videos: int = 1,
        max_retries: int = 10,
    ):
        self.model_name = model_name
        self.max_videos = max_videos
        self.max_retries = max_retries
        self.visible_devices = torch.cuda.device_count()
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=self.visible_devices,
            gpu_memory_utilization=0.9,
            limit_mm_per_prompt={"video": max_videos},
        )
        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            use_fast=False
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=10,
        )

    def score_potential_oom(
        self,
        prompt: str,
        video_paths: List[str],
        system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    ) -> List[str]:
        assert len(video_paths) <= self.max_videos, \
            f"Number of videos {len(video_paths)} exceeds max_videos {self.max_videos}"

        fps = 1
        max_retries = self.max_retries
        while True:
            if max_retries <= 0:
                raise RuntimeError(f"Max retries exceeded for video fps reduction, lowest fps tried was {fps}")
            max_retries -= 1
            try:
                video_messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [
                        *[
                            {
                                "type": "video",
                                "video": video_path,
                                "fps": fps,
                            } for video_path in video_paths
                        ],
                        {"type": "text", "text": prompt},
                    ]}
                ]
                messages = video_messages
                prompt = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                image_inputs, video_inputs = process_vision_info(messages)
                mm_data = {}
                if video_inputs is not None:
                    mm_data["video"] = video_inputs
                llm_inputs = {
                    "prompt": prompt,
                    "multi_modal_data": mm_data,
                }
                outputs = self.llm.generate([llm_inputs], sampling_params=self.sampling_params)
                return [o.outputs[0].text for o in outputs]
            except Exception as e:
                logger.warning(f"Video processing failed with fps={fps}: {e}. Reducing fps and retrying...")
                fps = fps / 2



    def score(
        self,
        prompts: List[str],
        context_path: str,
        system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    ) -> List[str]:
        all_llm_inputs = []
        for prompt in prompts:
            video_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {
                        "type": "video",
                        "video": context_path,
                        "fps": 0.25
                    },
                    {"type": "text", "text": prompt},
                ]}
            ]
            messages = video_messages
            processed_prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            try:
                image_inputs, video_inputs = process_vision_info(messages)
            except Exception as e:
                logger.warning(f"process_vision_info failed for video {context_path}: {e}. Treating all {len(prompts)} claims as unsupported.")
                return ["no" for _ in prompts]
            mm_data = {}
            if video_inputs is not None:
                mm_data["video"] = video_inputs
            llm_inputs = {
                "prompt": processed_prompt,
                "multi_modal_data": mm_data,
            }
            all_llm_inputs.append(llm_inputs)
        outputs = self.llm.generate(all_llm_inputs, sampling_params=self.sampling_params)
        return [o.outputs[0].text for o in outputs]


class CLUEScorer():
    def __init__(self, unli_config: Dict[str, Any]):
        from transformers import Qwen2_5OmniProcessor
        from qwen_omni_utils import process_mm_info
        from peft import PeftModel

        self.model_name = "CLUE"
        self.modality = unli_config["modality"]
        if self.modality == "video":
            self.build_messages = PromptBuilder.build_messages_vl
        elif self.modality == "audio":
            self.build_messages = PromptBuilder.build_messages_audio
        elif self.modality == "text":
            self.build_messages = PromptBuilder.build_messages_text
        else:
            raise ValueError(f"Invalid modality: {self.modality}")

        from transformers import Qwen2_5OmniThinkerForConditionalGeneration
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            unli_config["model_path"], torch_dtype="auto",
            device_map="auto", attn_implementation="flash_attention_2",
        )
        self.unli_config = unli_config
        self.processor = Qwen2_5OmniProcessor.from_pretrained(unli_config["model_path"])
        self.process_mm_info = process_mm_info
        self.model = PeftModel.from_pretrained(self.model, unli_config["lora_path"])

    def process_data(self, llm_inputs: list[dict[str, any]]) -> list[dict[str, any]]:
        text = self.processor.apply_chat_template(llm_inputs, add_generation_prompt=True, tokenize=False)

        if self.modality == 'text':
            inputs = self.processor(text=text, return_tensors="pt", padding=True)
        elif self.modality == 'omni':
            try:
                audios, images, videos = self.process_mm_info(llm_inputs, use_audio_in_video=True)
                inputs = self.processor(text=text, audio=audios, images=images, videos=videos,
                                        return_tensors="pt", padding=True, use_audio_in_video=True)
            except Exception as e:
                logger.warning(f"Audio+video processing failed: {e}. Falling back to video-only mode.")
                audios, images, videos = self.process_mm_info(llm_inputs, use_audio_in_video=False)
                inputs = self.processor(text=text, audio=audios, images=images, videos=videos,
                                        return_tensors="pt", padding=True, use_audio_in_video=False)
        else:
            use_audio = self.modality == "audio"
            audios, images, videos = self.process_mm_info(llm_inputs, use_audio_in_video=use_audio)
            inputs = self.processor(text=text, audio=audios, images=images, videos=videos,
                                    return_tensors="pt", padding=True, use_audio_in_video=use_audio)

        inputs = inputs.to(self.model.device).to(self.model.dtype)
        outputs = self.model(**inputs)
        return outputs.logits

    def score(self, claims: List[str], contexts: List[str]) -> List[float]:
        from tqdm import tqdm
        from mirage.utils import extract_answer

        if len(contexts) == 1 and len(claims) > 1:
            contexts = contexts * len(claims)
        scores = []
        for claim, context in tqdm(zip(claims, contexts), desc=f"Processing {self.modality}"):
            llm_inputs = self.build_messages(claim, context)
            logits = self.process_data(llm_inputs)
            score = logits.detach().cpu()[0]
            scores.append(extract_answer(score, self.processor))
        return scores


class Qwen3_5_Scorer():
    """Unified text+video scorer for Qwen3.5 models.

    Pass context_path to score() for video inference; omit it for text-only.
    """

    def __init__(
        self,
        model_name: str,
        enable_thinking: bool = False,
        allowed_local_media_path: str = '/',
    ):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.visible_devices = torch.cuda.device_count()
        self.llm = LLM(
            model=model_name,
            enable_prefix_caching=True,
            tensor_parallel_size=self.visible_devices,
            gpu_memory_utilization=0.9,
            allowed_local_media_path=allowed_local_media_path,
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1000,
        )

    def score(
        self,
        prompts: List[str],
        context_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        mode: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> List[str]:
        if audio_path is not None or mode == "audiovisual":
            logger.warning("Qwen3.5 scorer does not support audio input; audio will be ignored")
        if context_path is not None:
            return self._score_video(
                prompts, context_path,
                system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
            )
        return self._score_text(
            prompts,
            system_prompt or CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
        )

    def _score_text(self, prompts: List[str], system_prompt: str) -> List[str]:
        all_messages = [
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": p}]
            for p in prompts
        ]
        outputs = self.llm.chat(
            all_messages,
            sampling_params=self.sampling_params,
            chat_template_kwargs={"enable_thinking": self.enable_thinking},
        )
        return [o.outputs[0].text for o in outputs]

    def _score_video(self, prompts: List[str], context_path: str, system_prompt: str) -> List[str]:
        if not context_path.startswith("file://"):
            context_path = f"file://{context_path}"
        all_messages = []
        for prompt in prompts:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": context_path}},
                    {"type": "text", "text": prompt},
                ]},
            ]
            all_messages.append(messages)
        outputs = self.llm.chat(
            all_messages,
            sampling_params=self.sampling_params,
            mm_processor_kwargs={"fps": 1},
            chat_template_kwargs={"enable_thinking": self.enable_thinking},
        )
        return [o.outputs[0].text for o in outputs]


class APIScorer():
    """Unified text+video scorer using a remote OpenAI-compatible API server.

    Pass context_path to score() for video inference; omit it for text-only.
    """

    def __init__(
        self,
        api_base: str = "http://localhost:8000/v1",
        api_model: str = None,
        api_key: str = "dummy",
        temperature: float = 0.0,
        max_tokens: int = 10,
        enable_thinking: bool = False,
        fps: float = 1.0,
        text_only_output: bool = False,
        supports_audio: bool = False,
        stream: bool = False,
        **kwargs,
    ):
        try:
            import openai
        except ImportError:
            logger.error("openai package not installed. Run: pip install openai")
            sys.exit(1)

        self.model_name = "API"
        self._client = openai.OpenAI(base_url=api_base, api_key=api_key)
        self._api_model = api_model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._enable_thinking = enable_thinking
        self._fps = fps
        self._text_only_output = text_only_output
        self._stream = stream
        self._supports_audio = supports_audio
        self._audio_warned = False
        self._user = os.environ.get("EVAL_API_USER") or os.environ.get("USER") or getpass.getuser()
        self._video_uri_cache: OrderedDict = OrderedDict()
        self._audio_uri_cache: OrderedDict = OrderedDict()
        self._uri_cache_max = 16

    def score(
        self,
        prompts: List[str],
        context_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        mode: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> List[str]:
        if mode == "audiovisual" and context_path is not None:
            return self._score_audiovisual(
                prompts, context_path,
                system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
            )
        if audio_path is not None:
            return self._score_audio(
                prompts, audio_path,
                system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
            )
        if context_path is not None:
            return self._score_video(
                prompts, context_path,
                system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
            )
        return self._score_text(
            prompts,
            system_prompt or CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
        )

    def _call_with_retry(self, fn, max_retries=5, base_delay=30):
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except Exception as e:
                err = str(e)
                is_rate_limit = "429" in err
                is_content_filter = "data_inspection" in err
                retryable = is_rate_limit or is_content_filter
                if not retryable:
                    raise
                if attempt == max_retries:
                    if is_content_filter:
                        logger.warning("Content filter persisted after %d retries, returning 'no': %s",
                                       max_retries, err[:200])
                        return "<response>no<response>"
                    raise
                delay = (5 * (2 ** attempt)) if is_content_filter else (base_delay * (2 ** attempt))
                label = "Content filter" if is_content_filter else "Rate limited"
                logger.warning("%s (attempt %d/%d), retrying in %ds: %s",
                               label, attempt + 1, max_retries, delay, e)
                time.sleep(delay)

    def _collect_stream(self, stream_iter) -> str:
        chunks = []
        for chunk in stream_iter:
            if chunk.choices and chunk.choices[0].delta.content:
                chunks.append(chunk.choices[0].delta.content)
        return "".join(chunks)

    def _build_extra_body(self):
        extra = {"chat_template_kwargs": {"enable_thinking": self._enable_thinking}}
        if self._text_only_output:
            extra["modalities"] = ["text"]
        return extra

    def _call_text(self, prompt: str, system_prompt: str) -> str:
        def _do():
            response = self._client.chat.completions.create(
                model=self._api_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                user=self._user,
                extra_body=self._build_extra_body(),
                stream=self._stream,
            )
            if self._stream:
                return self._collect_stream(response)
            msg = response.choices[0].message
            return msg.content or getattr(msg, "reasoning_content", None) or ""
        try:
            return self._call_with_retry(_do)
        except Exception as e:
            if "400" in str(e) or "data_inspection" in str(e):
                import json as _json
                _logfile = os.environ.get("CONTENT_FILTER_LOG")
                if _logfile:
                    with open(_logfile, "a") as _f:
                        _f.write(_json.dumps({
                            "error": str(e)[:500],
                            "system_prompt": system_prompt,
                            "user_prompt": prompt,
                        }) + "\n")
                    logger.warning("Content filter hit, logged to %s", _logfile)
            raise

    def _score_text(self, prompts: List[str], system_prompt: str) -> List[str]:
        if not prompts:
            logger.warning("_score_text called with empty prompts list, returning []")
            return []
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(32, len(prompts))) as pool:
            futures = {pool.submit(self._call_text, p, system_prompt): i for i, p in enumerate(prompts)}
            results = [None] * len(prompts)
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        return results

    def _video_data_uri(self, context_path: str) -> str:
        path = context_path[len("file://"):] if context_path.startswith("file://") else context_path
        cached = self._video_uri_cache.get(path)
        if cached is not None:
            self._video_uri_cache.move_to_end(path)
            return cached
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        cached = f"data:video/mp4;base64,{b64}"
        self._video_uri_cache[path] = cached
        if len(self._video_uri_cache) > self._uri_cache_max:
            self._video_uri_cache.popitem(last=False)
        return cached

    def _call_video(self, prompt: str, video_uri: str, system_prompt: str) -> str:
        def _do():
            response = self._client.chat.completions.create(
                model=self._api_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [
                        {"type": "video_url", "video_url": {"url": video_uri}, "fps": self._fps},
                        {"type": "text", "text": prompt},
                    ]},
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                user=self._user,
                extra_body=self._build_extra_body(),
                stream=self._stream,
            )
            if self._stream:
                return self._collect_stream(response)
            msg = response.choices[0].message
            return msg.content or getattr(msg, "reasoning_content", None) or ""
        return self._call_with_retry(_do)

    def _score_video(self, prompts: List[str], context_path: str, system_prompt: str) -> List[str]:
        if not prompts:
            logger.warning("_score_video called with empty prompts list for %s, returning []", context_path)
            return []
        video_uri = self._video_data_uri(context_path)
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(32, len(prompts))) as pool:
            futures = {pool.submit(self._call_video, p, video_uri, system_prompt): i for i, p in enumerate(prompts)}
            results = [None] * len(prompts)
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        return results

    def _audio_data_uri(self, audio_path: str) -> str:
        path = audio_path[len("file://"):] if audio_path.startswith("file://") else audio_path
        cached = self._audio_uri_cache.get(path)
        if cached is not None:
            self._audio_uri_cache.move_to_end(path)
            return cached
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        ext = os.path.splitext(path)[1].lstrip(".")
        mime = {
            "wav": "audio/wav", "mp3": "audio/mpeg",
            "ogg": "audio/ogg", "flac": "audio/flac", "m4a": "audio/mp4",
        }.get(ext, "audio/wav")
        cached = f"data:{mime};base64,{b64}"
        self._audio_uri_cache[path] = cached
        if len(self._audio_uri_cache) > self._uri_cache_max:
            self._audio_uri_cache.popitem(last=False)
        return cached

    def _call_audio(self, prompt: str, audio_uri: str, system_prompt: str) -> str:
        def _do():
            response = self._client.chat.completions.create(
                model=self._api_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [
                        {"type": "audio_url", "audio_url": {"url": audio_uri}},
                        {"type": "text", "text": prompt},
                    ]},
                ],
                temperature=self._temperature,
                max_tokens=self._max_tokens,
                user=self._user,
                extra_body=self._build_extra_body(),
                stream=self._stream,
            )
            if self._stream:
                return self._collect_stream(response)
            msg = response.choices[0].message
            return msg.content or getattr(msg, "reasoning_content", None) or ""
        return self._call_with_retry(_do)

    def _score_audio(self, prompts: List[str], audio_path: str, system_prompt: str) -> List[str]:
        if not prompts:
            logger.warning("_score_audio called with empty prompts list, returning []")
            return []
        if not self._supports_audio:
            logger.warning("Model does not support audio input; treating all %d claims as unsupported", len(prompts))
            return ["no" for _ in prompts]
        audio_uri = self._audio_data_uri(audio_path)
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(32, len(prompts))) as pool:
            futures = {pool.submit(self._call_audio, p, audio_uri, system_prompt): i for i, p in enumerate(prompts)}
            results = [None] * len(prompts)
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        return results

    def _score_audiovisual(self, prompts: List[str], context_path: str, system_prompt: str) -> List[str]:
        if not self._supports_audio:
            if not self._audio_warned:
                logger.warning("Model does not support audio input; audiovisual scoring will use video only")
                self._audio_warned = True
            return self._score_video(prompts, context_path, system_prompt)
        return self._score_video(prompts, context_path, system_prompt)


class CLUEAPIScorer():
    """Scorer that calls a remote CLUE FastAPI server."""

    def __init__(
        self,
        api_base: str = "http://localhost:8092",
        modality: str = "text",
    ):
        import requests as _requests
        self.model_name = "CLUE"
        self._api_base = api_base.rstrip("/")
        self._modality = modality
        self._session = _requests.Session()
        self._user = os.environ.get("EVAL_API_USER") or os.environ.get("USER") or getpass.getuser()
        self._media_uri_cache: Dict[str, str] = OrderedDict()
        self._media_uri_cache_max = 16

    def _encode_media(self, path: str) -> str:
        cached = self._media_uri_cache.get(path)
        if cached is not None:
            self._media_uri_cache.move_to_end(path)
            return cached
        ext = os.path.splitext(path)[1].lstrip(".")
        mime = {
            "mp4": "video/mp4", "mkv": "video/x-matroska",
            "wav": "audio/wav", "mp3": "audio/mpeg",
            "ogg": "audio/ogg", "flac": "audio/flac", "m4a": "audio/mp4",
        }.get(ext, "video/mp4")
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        cached = f"data:{mime};base64,{b64}"
        self._media_uri_cache[path] = cached
        if len(self._media_uri_cache) > self._media_uri_cache_max:
            self._media_uri_cache.popitem(last=False)
        return cached

    _BATCH_SIZE = 20
    _MAX_RETRIES = 5
    _TIMEOUT = 600

    def _post_score(self, claims: List[str], contexts: List[str]) -> List[float]:
        import requests as _requests
        last_exc = None
        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                resp = self._session.post(
                    f"{self._api_base}/score",
                    json={"claims": claims, "contexts": contexts, "modality": self._modality, "user": self._user},
                    timeout=self._TIMEOUT,
                )
                resp.raise_for_status()
                return resp.json()["scores"]
            except (
                _requests.exceptions.Timeout,
                _requests.exceptions.ConnectionError,
                _requests.exceptions.HTTPError,
            ) as e:
                if isinstance(e, _requests.exceptions.HTTPError) and e.response is not None:
                    sc = e.response.status_code
                    if sc != 429 and sc < 500:
                        raise
                last_exc = e
                wait = 2 ** attempt
                logger.warning("CLUE request failed (attempt %d/%d): %s. Retrying in %ds.",
                               attempt, self._MAX_RETRIES, e, wait)
                time.sleep(wait)
        raise last_exc

    def score(self, claims: List[str], contexts: List[str]) -> List[float]:
        if self._modality != "text":
            unique = list(dict.fromkeys(contexts))
            encoded = {ctx: self._encode_media(ctx) for ctx in unique}
            contexts = [encoded[ctx] for ctx in contexts]

        single_context = len(set(contexts)) == 1
        if single_context:
            shared = [contexts[0]]

        if len(claims) <= self._BATCH_SIZE:
            ctx = shared if single_context else contexts
            return self._post_score(claims, ctx)

        all_scores: List[float] = []
        for i in range(0, len(claims), self._BATCH_SIZE):
            batch_claims = claims[i : i + self._BATCH_SIZE]
            ctx = shared if single_context else contexts[i : i + self._BATCH_SIZE]
            all_scores.extend(self._post_score(batch_claims, ctx))
        return all_scores


Scorer = Text2TextVLLMScorer | Text2VideoVLLMScorer | CLUEScorer | CLUEAPIScorer | Qwen3_5_Scorer | APIScorer


def create_scorer(
    scorer_name: str,
    modality: Literal["text", "video", "audio"] = "text",
    api_config: Optional[Dict[str, Any]] = None,
    unli_config: Optional[Dict[str, Any]] = None,
) -> Scorer:
    """Create a scorer instance.

    CLUE, API, and Qwen3.5+ are omni scorers (handle both text and video).
    For VLLM-only models, modality selects the appropriate scorer class.
    """
    if scorer_name == 'CLUE':
        cfg = dict(unli_config or {})
        cfg['modality'] = modality
        return CLUEScorer(unli_config=cfg)
    if scorer_name == 'CLUE_API':
        cfg = api_config or {}
        api_base = cfg.get("api_base", "http://localhost:8092")
        collection_mod = cfg.get("collection_modality")
        effective_modality = collection_mod if (collection_mod and modality != "text") else modality
        return CLUEAPIScorer(api_base=api_base, modality=effective_modality)
    if scorer_name == 'API':
        return APIScorer(**(api_config or {}))
    if 'Qwen3.5' in scorer_name or 'Qwen3.6' in scorer_name:
        return Qwen3_5_Scorer(model_name=scorer_name)
    if modality == "video":
        return Text2VideoVLLMScorer(model_name=scorer_name)
    return Text2TextVLLMScorer(model_name=scorer_name)
