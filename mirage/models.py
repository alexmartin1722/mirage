from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence
from collections import OrderedDict
import base64
import getpass
import math
import os
import sys
import threading
import time
from urllib.parse import urlsplit, urlunsplit

try:  # concrete types make the connection check exact, not string-matched
    from openai import APIConnectionError as _OpenAIAPIConnectionError
    from openai import APITimeoutError as _OpenAIAPITimeoutError
    _API_CONNECTION_ERRORS = (_OpenAIAPIConnectionError, _OpenAIAPITimeoutError)
except Exception:  # openai absent or older layout; string matching still applies
    _API_CONNECTION_ERRORS = ()

from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT
)
from mirage.data_loader import VideoPreparationError, VideoStreamPreparer
from mirage.verdicts import (
    BinaryDecision,
    BinaryDecisionError,
    parse_generated_token,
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


_VERDICT_METHODS = {"auto", "generated_token", "logits", "native"}
_VERDICT_LOGITS_MODES = {"forced_pair", "top_logprobs"}
# What to do when the two label logprobs are bit-identical.  bf16 logits make
# this reachable for a genuinely undecided judgment, so `error` -- refusing to
# produce a verdict -- makes the logits methods unrunnable over a pool of
# thousands of cells.  `conservative_negative` records the tie explicitly and
# reads "the evidence did not tip the balance toward support" as not supported,
# which keeps the unit pool complete and every tie countable.
_VERDICT_TIE_POLICIES = {"error", "conservative_negative"}


class _VideoStreamPolicyMixin:
    """Shared local-container isolation for every video-capable scorer."""

    def _configure_video_stream_policy(
        self,
        *,
        video_stream_policy: str = "container",
        video_preparation_cache_dir: Optional[str] = None,
        video_ffmpeg_binary: str = "ffmpeg",
        video_ffprobe_binary: str = "ffprobe",
        video_preparation_timeout: int = 600,
        video_prepare_fps: Optional[float] = None,
        video_prepare_crf: int = 20,
    ) -> None:
        self.video_stream_policy = video_stream_policy
        self._video_stream_preparer = VideoStreamPreparer(
            video_stream_policy,
            cache_dir=video_preparation_cache_dir,
            ffmpeg_binary=video_ffmpeg_binary,
            ffprobe_binary=video_ffprobe_binary,
            timeout=video_preparation_timeout,
            prepare_fps=video_prepare_fps,
            prepare_crf=video_prepare_crf,
        )

    def _prepare_video_context(self, context_path: str) -> str:
        return self._video_stream_preparer.prepare(context_path)

    def _prepare_video_context_binary(self, context_path: str) -> str:
        """Prepare binary evidence while preserving the scorer error contract."""
        try:
            return self._prepare_video_context(context_path)
        except VideoPreparationError as exc:
            raise BinaryDecisionError(
                f"Video evidence preparation failed closed: {exc}"
            ) from exc

    @property
    def video_preparation_provenance(self) -> Dict[str, Dict[str, Any]]:
        """Source-to-derived-media records suitable for audit tooling."""
        return self._video_stream_preparer.provenance


def _validate_verdict_logits_mode(mode: str) -> str:
    """Validate how binary label logprobs are obtained."""
    if mode not in _VERDICT_LOGITS_MODES:
        raise ValueError(
            "verdict_logits_mode must be one of: forced_pair, top_logprobs"
        )
    return mode


def _validate_verdict_tie_policy(policy: str) -> str:
    """Validate how an exact label-logprob tie is resolved."""
    if policy not in _VERDICT_TIE_POLICIES:
        raise ValueError(
            "verdict_tie_policy must be one of: error, conservative_negative"
        )
    return policy


def _validate_verdict_options(
    method: str,
    max_retries: int,
    *,
    native: bool = False,
) -> str:
    """Validate and resolve a scorer's binary-verdict implementation."""
    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
    ):
        raise ValueError("verdict_max_retries must be a non-negative integer")
    if method not in _VERDICT_METHODS:
        raise ValueError(
            "verdict_method must be one of: auto, generated_token, logits, native"
        )
    if native:
        if method not in {"auto", "native"}:
            raise BinaryDecisionError(
                f"CLUE has a fixed native confidence-token scorer and does not "
                f"support verdict_method={method!r}"
            )
        return "native"
    if method == "native":
        raise BinaryDecisionError(
            "verdict_method='native' is only valid for CLUE scorers"
        )
    return "generated_token" if method == "auto" else method


def _require_cardinality(values: Sequence[Any], expected: int, *, operation: str) -> None:
    if len(values) != expected:
        raise BinaryDecisionError(
            f"{operation} returned {len(values)} result(s) for {expected} input(s)"
        )


def _parse_generated_with_retries(
    item_count: int,
    generate_pending: Callable[[List[int]], List[str]],
    *,
    max_retries: int,
) -> List[BinaryDecision]:
    """Generate strict one-token verdicts, retrying only malformed responses."""
    if item_count == 0:
        return []

    decisions: List[Optional[BinaryDecision]] = [None] * item_count
    pending = list(range(item_count))
    last_raw: Dict[int, str] = {}
    for attempt in range(1, max_retries + 2):
        raw_values = generate_pending(pending)
        _require_cardinality(
            raw_values, len(pending), operation="binary token generation"
        )
        retry: List[int] = []
        for original_index, raw_value in zip(pending, raw_values):
            raw_text = "" if raw_value is None else str(raw_value)
            last_raw[original_index] = raw_text
            try:
                decisions[original_index] = parse_generated_token(
                    raw_text,
                    attempts=attempt,
                    method="generated_token",
                )
            except BinaryDecisionError:
                retry.append(original_index)
        if not retry:
            return [decision for decision in decisions if decision is not None]
        pending = retry

    samples = ", ".join(
        f"#{index}={last_raw.get(index, '')!r}" for index in pending[:5]
    )
    raise BinaryDecisionError(
        "Malformed binary verdict response after "
        f"{max_retries + 1} attempt(s): {samples}"
    )


def _single_token_id(tokenizer: Any, label: str, *, backend: str) -> int:
    try:
        token_ids = tokenizer.encode(label, add_special_tokens=False)
    except Exception as exc:
        raise BinaryDecisionError(
            f"{backend} could not tokenize binary label {label!r}: {exc}"
        ) from exc
    if not isinstance(token_ids, (list, tuple)) or len(token_ids) != 1:
        raise BinaryDecisionError(
            f"{backend} logits mode requires {label!r} to be exactly one token; "
            f"got {token_ids!r}"
        )
    token_id = token_ids[0]
    if not isinstance(token_id, int):
        raise BinaryDecisionError(
            f"{backend} tokenizer returned a non-integer token id for {label!r}: "
            f"{token_id!r}"
        )
    return token_id


def _local_binary_token_ids(llm: Any, *, backend: str) -> Dict[str, int]:
    try:
        tokenizer = llm.get_tokenizer()
    except Exception as exc:
        raise BinaryDecisionError(
            f"{backend} logits mode could not access the model tokenizer: {exc}"
        ) from exc
    result = {
        "yes": _single_token_id(tokenizer, "yes", backend=backend),
        "no": _single_token_id(tokenizer, "no", backend=backend),
    }
    if result["yes"] == result["no"]:
        raise BinaryDecisionError(
            f"{backend} tokenizer maps 'yes' and 'no' to the same token id"
        )
    return result


def _explicit_binary_token_ids(
    value: Optional[Mapping[str, int]],
    *,
    backend: str,
) -> Optional[Dict[str, int]]:
    """Validate tokenizer IDs supplied directly to a scorer constructor."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"yes", "no"}:
        raise ValueError(
            f"{backend} verdict_token_ids must contain exactly 'yes' and 'no'"
        )
    result: Dict[str, int] = {}
    for label in ("yes", "no"):
        token_id = value[label]
        if (
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            or token_id < 0
        ):
            raise ValueError(
                f"{backend} verdict_token_ids[{label!r}] must be a "
                "nonnegative integer"
            )
        result[label] = token_id
    if result["yes"] == result["no"]:
        raise ValueError(
            f"{backend} verdict_token_ids must map 'yes' and 'no' to distinct IDs"
        )
    return result


def _local_logprobs_mode(llm: Any) -> Optional[str]:
    """Best-effort inspection of the vLLM engine's logprob semantics."""
    engine = getattr(llm, "llm_engine", None)
    model_config = getattr(engine, "model_config", None)
    mode = getattr(model_config, "logprobs_mode", None)
    return mode if isinstance(mode, str) else None


def _extract_forced_local_logprob(
    request_output: Any,
    token_id: int,
    *,
    backend: str,
    label: str,
) -> float:
    try:
        candidate = request_output.outputs[0]
        positions = candidate.logprobs
        if positions is None or len(positions) != 1:
            raise ValueError(f"expected one logprob position, got {positions!r}")
        entry = positions[0][token_id]
        value = entry.logprob if hasattr(entry, "logprob") else entry
        value = float(value)
    except Exception as exc:
        raise BinaryDecisionError(
            f"{backend} did not return the forced {label!r} token logprob: {exc}"
        ) from exc
    if not math.isfinite(value) or value > 1e-7:
        raise BinaryDecisionError(
            f"{backend} returned an invalid {label!r} token logprob: {value!r}"
        )
    return value


def _extract_top_local_logprobs(
    request_output: Any,
    token_ids: Mapping[str, int],
    *,
    backend: str,
) -> tuple[float, float, Optional[str]]:
    """Extract both exact label candidates from one local top-k response."""
    try:
        candidate = request_output.outputs[0]
        positions = candidate.logprobs
        if positions is None or len(positions) != 1:
            raise ValueError(f"expected one logprob position, got {positions!r}")
        candidates = positions[0]
        values: Dict[str, float] = {}
        for label in ("yes", "no"):
            token_id = token_ids[label]
            if token_id not in candidates:
                raise ValueError(
                    f"exact {label!r} token id {token_id} is absent from top logprobs"
                )
            entry = candidates[token_id]
            value = entry.logprob if hasattr(entry, "logprob") else entry
            values[label] = float(value)
        raw_text = getattr(candidate, "text", None)
        if raw_text is not None:
            raw_text = str(raw_text)
    except Exception as exc:
        raise BinaryDecisionError(
            f"{backend} did not return both exact binary labels in one "
            f"top-logprobs response: {exc}"
        ) from exc
    for label, value in values.items():
        if not math.isfinite(value) or value > 1e-7:
            raise BinaryDecisionError(
                f"{backend} returned an invalid {label!r} token logprob: {value!r}"
            )
    return values["yes"], values["no"], raw_text


def _api_candidate_exact_label(candidate: Any) -> Optional[str]:
    """Map one API top-logprob candidate to an exact lowercase label.

    Byte provenance is authoritative when the API supplies it.  This avoids
    accepting decoded aliases such as leading-space, uppercase, or otherwise
    normalized tokens.
    """
    raw_bytes = getattr(candidate, "bytes", None)
    if raw_bytes is None:
        return None
    try:
        candidate_bytes = (
            raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)
        )
    except Exception as exc:
        raise BinaryDecisionError(
            f"API returned malformed token bytes in top_logprobs: {raw_bytes!r}"
        ) from exc
    if candidate_bytes == b"yes":
        label = "yes"
    elif candidate_bytes == b"no":
        label = "no"
    else:
        return None
    token = getattr(candidate, "token", None)
    if token != label:
        raise BinaryDecisionError(
            "API top_logprobs candidate token text disagrees with its exact "
            f"{label!r} bytes: {token!r}"
        )
    return label


def _extract_api_top_logprobs(choice: Any) -> tuple[float, float, str]:
    """Extract exact ``yes`` and ``no`` candidates from one API response."""
    try:
        content = choice.logprobs.content
        if content is None or len(content) != 1:
            raise ValueError(f"expected one output logprob position, got {content!r}")
        position = content[0]
        candidates = position.top_logprobs
        if candidates is None:
            raise ValueError("top_logprobs is absent")
    except BinaryDecisionError:
        raise
    except Exception as exc:
        raise BinaryDecisionError(
            f"API did not return one top-logprobs position: {exc}"
        ) from exc

    raw_text = choice.message.content
    if raw_text not in {"yes", "no"}:
        raise BinaryDecisionError(
            "API top_logprobs response must emit exactly lowercase 'yes' or "
            f"'no'; got {raw_text!r}"
        )
    position_label = _api_candidate_exact_label(position)
    if position_label != raw_text:
        raise BinaryDecisionError(
            "API output-token bytes/text do not exactly match the emitted "
            f"label {raw_text!r}"
        )
    try:
        selected_logprob = float(position.logprob)
    except Exception as exc:
        raise BinaryDecisionError(
            "API returned a nonnumeric selected-token logprob"
        ) from exc
    if not math.isfinite(selected_logprob) or selected_logprob > 1e-7:
        raise BinaryDecisionError(
            "API returned an invalid selected-token logprob: "
            f"{selected_logprob!r}"
        )

    values: Dict[str, float] = {}
    has_full_vocabulary_candidate = False
    for candidate in candidates:
        label = _api_candidate_exact_label(candidate)
        try:
            value = float(candidate.logprob)
        except Exception as exc:
            raise BinaryDecisionError(
                "API returned a nonnumeric top-logprobs candidate"
            ) from exc
        if not math.isfinite(value) or value > 1e-7:
            raise BinaryDecisionError(
                "API returned an invalid top-logprobs candidate value: "
                f"{value!r}"
            )
        if label is None:
            has_full_vocabulary_candidate = True
            continue
        if label in values:
            raise BinaryDecisionError(
                f"API returned duplicate exact {label!r} candidates in top_logprobs"
            )
        values[label] = value

    if not has_full_vocabulary_candidate:
        raise BinaryDecisionError(
            "API top_logprobs exposed only the yes/no allowlist; raw "
            "full-vocabulary logprobs are required"
        )

    missing = [label for label in ("yes", "no") if label not in values]
    if missing:
        raise BinaryDecisionError(
            "API top_logprobs response omitted exact lowercase label candidate(s): "
            + ", ".join(missing)
        )
    matching_logprob = values[raw_text]
    if not math.isclose(
        selected_logprob,
        matching_logprob,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise BinaryDecisionError(
            "API selected-token logprob does not match its exact top_logprobs "
            f"candidate: {selected_logprob!r} != {matching_logprob!r}"
        )
    return values["yes"], values["no"], raw_text


def _decision_from_logprobs(
    yes_logprob: float,
    no_logprob: float,
    *,
    raw_text: Optional[str] = None,
    logits_mode: str = "forced_pair",
    tie_policy: str = "error",
) -> BinaryDecision:
    if (
        not math.isfinite(yes_logprob)
        or not math.isfinite(no_logprob)
        or yes_logprob > 1e-7
        or no_logprob > 1e-7
    ):
        raise BinaryDecisionError(
            "Binary label logprobs must be finite log-probabilities no greater than zero"
        )
    margin = yes_logprob - no_logprob
    if math.isclose(margin, 0.0, rel_tol=0.0, abs_tol=1e-12):
        if _validate_verdict_tie_policy(tie_policy) == "error":
            raise BinaryDecisionError(
                "Binary label logprobs are tied; refusing to default the verdict to 'no'"
            )
        # Recorded, never silent: `tie_resolution` marks the cell so ties can be
        # counted and the agreement can be recomputed with them flipped.
        return BinaryDecision(
            supported=False,
            method="logits",
            status="ok",
            raw_text=raw_text,
            yes_logprob=yes_logprob,
            no_logprob=no_logprob,
            probability_yes=0.5,
            logit_margin=0.0,
            logits_mode=_validate_verdict_logits_mode(logits_mode),
            attempts=1,
            tie_resolution="conservative_negative",
        )
    if margin >= 0:
        probability_yes = 1.0 / (1.0 + math.exp(-margin))
    else:
        exp_margin = math.exp(margin)
        probability_yes = exp_margin / (1.0 + exp_margin)
    return BinaryDecision(
        supported=margin > 0,
        method="logits",
        status="ok",
        raw_text=raw_text,
        yes_logprob=yes_logprob,
        no_logprob=no_logprob,
        probability_yes=probability_yes,
        logit_margin=margin,
        logits_mode=_validate_verdict_logits_mode(logits_mode),
        attempts=1,
    )


def _native_decisions(scores: Sequence[Any], expected: int) -> List[BinaryDecision]:
    _require_cardinality(scores, expected, operation="CLUE scoring")
    decisions = []
    for index, raw_score in enumerate(scores):
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            raise BinaryDecisionError(
                f"CLUE returned a non-numeric probability at index {index}: {raw_score!r}"
            )
        score = float(raw_score)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise BinaryDecisionError(
                f"CLUE returned an invalid probability at index {index}: {score!r}"
            )
        decisions.append(BinaryDecision(
            supported=score > 0.5,
            method="native",
            status="ok",
            probability_yes=score,
            attempts=1,
        ))
    return decisions


class Text2TextVLLMScorer():
    def __init__(
        self,
        model_name: str,
        vlm_config: Optional[Dict] = None,
        verdict_method: str = "auto",
        verdict_max_retries: int = 2,
        verdict_logits_mode: str = "forced_pair",
        verdict_tie_policy: str = "error",
    ):
        self.model_name = model_name
        self.verdict_method = _validate_verdict_options(
            verdict_method, verdict_max_retries
        )
        self.verdict_max_retries = verdict_max_retries
        self.verdict_logits_mode = _validate_verdict_logits_mode(
            verdict_logits_mode
        )
        self.verdict_tie_policy = _validate_verdict_tie_policy(
            verdict_tie_policy
        )
        self._binary_token_ids: Optional[Dict[str, int]] = None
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

    def _render_prompts(
        self,
        prompts: List[str],
        system_prompt: str,
    ) -> List[str]:
        all_messages = []
        for prompt in prompts:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            all_messages.append(self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            ))
        return all_messages

    def score(
        self,
        prompts: List[str],
        system_prompt: str = CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    ) -> List[str]:
        all_messages = self._render_prompts(prompts, system_prompt)
        outputs = self.llm.generate(all_messages, sampling_params=self.sampling_params)
        return [output.outputs[0].text for output in outputs]

    def score_binary(
        self,
        prompts: List[str],
        system_prompt: str = CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    ) -> List[BinaryDecision]:
        rendered = self._render_prompts(prompts, system_prompt)
        if self.verdict_method == "generated_token":
            params = SamplingParams(temperature=0.0, max_tokens=1)

            def generate_pending(indices: List[int]) -> List[str]:
                outputs = self.llm.generate(
                    [rendered[index] for index in indices],
                    sampling_params=params,
                )
                _require_cardinality(
                    outputs, len(indices), operation="text vLLM generation"
                )
                return [output.outputs[0].text for output in outputs]

            return _parse_generated_with_retries(
                len(rendered),
                generate_pending,
                max_retries=self.verdict_max_retries,
            )

        if not rendered:
            return []
        if self._binary_token_ids is None:
            self._binary_token_ids = _local_binary_token_ids(
                self.llm, backend=self.model_name
            )
        mode = _local_logprobs_mode(self.llm)
        if mode is not None and mode != "raw_logprobs":
            raise BinaryDecisionError(
                f"{self.model_name} logits mode requires vLLM raw_logprobs; "
                f"engine reports {mode!r}"
            )
        if self.verdict_logits_mode == "top_logprobs":
            params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=20,
            )
            outputs = self.llm.generate(rendered, sampling_params=params)
            _require_cardinality(
                outputs, len(rendered), operation="top-logprobs text vLLM scoring"
            )
            return [
                _decision_from_logprobs(
                    yes_lp,
                    no_lp,
                    raw_text=raw_text,
                    logits_mode="top_logprobs",
                    tie_policy=self.verdict_tie_policy,
                )
                for yes_lp, no_lp, raw_text in (
                    _extract_top_local_logprobs(
                        output,
                        self._binary_token_ids,
                        backend=self.model_name,
                    )
                    for output in outputs
                )
            ]
        label_logprobs: Dict[str, List[float]] = {}
        for label in ("yes", "no"):
            token_id = self._binary_token_ids[label]
            params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                allowed_token_ids=[token_id],
                logprobs=1,
            )
            outputs = self.llm.generate(rendered, sampling_params=params)
            _require_cardinality(
                outputs, len(rendered), operation=f"forced-{label} text vLLM scoring"
            )
            label_logprobs[label] = [
                _extract_forced_local_logprob(
                    output,
                    token_id,
                    backend=self.model_name,
                    label=label,
                )
                for output in outputs
            ]
        return [
            _decision_from_logprobs(
                yes_lp, no_lp, tie_policy=self.verdict_tie_policy
            )
            for yes_lp, no_lp in zip(
                label_logprobs["yes"], label_logprobs["no"]
            )
        ]


class Text2VideoVLLMScorer(_VideoStreamPolicyMixin):
    def __init__(
        self,
        model_name: str,
        max_videos: int = 1,
        max_retries: int = 10,
        verdict_method: str = "auto",
        verdict_max_retries: int = 2,
        verdict_logits_mode: str = "forced_pair",
        verdict_tie_policy: str = "error",
        fps: float = 0.25,
        video_stream_policy: str = "container",
        video_preparation_cache_dir: Optional[str] = None,
        video_ffmpeg_binary: str = "ffmpeg",
        video_ffprobe_binary: str = "ffprobe",
        video_preparation_timeout: int = 600,
        video_prepare_fps: Optional[float] = None,
        video_prepare_crf: int = 20,
    ):
        self.model_name = model_name
        self.max_videos = max_videos
        self.max_retries = max_retries
        self.verdict_method = _validate_verdict_options(
            verdict_method, verdict_max_retries
        )
        self.verdict_max_retries = verdict_max_retries
        self.verdict_logits_mode = _validate_verdict_logits_mode(
            verdict_logits_mode
        )
        self.verdict_tie_policy = _validate_verdict_tie_policy(
            verdict_tie_policy
        )
        self._fps = fps
        self._configure_video_stream_policy(
            video_stream_policy=video_stream_policy,
            video_preparation_cache_dir=video_preparation_cache_dir,
            video_ffmpeg_binary=video_ffmpeg_binary,
            video_ffprobe_binary=video_ffprobe_binary,
            video_preparation_timeout=video_preparation_timeout,
            video_prepare_fps=video_prepare_fps,
            video_prepare_crf=video_prepare_crf,
        )
        self._binary_token_ids: Optional[Dict[str, int]] = None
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

    def _build_video_inputs(
        self,
        prompts: List[str],
        context_path: str,
        system_prompt: str,
        *,
        binary: bool = False,
    ) -> List[Dict[str, Any]]:
        context_path = (
            self._prepare_video_context_binary(context_path)
            if binary
            else self._prepare_video_context(context_path)
        )
        all_llm_inputs = []
        for prompt in prompts:
            video_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {
                        "type": "video",
                        "video": context_path,
                        "fps": self._fps,
                    },
                    {"type": "text", "text": prompt},
                ]},
            ]
            processed_prompt = self.processor.apply_chat_template(
                video_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            try:
                _image_inputs, video_inputs = process_vision_info(video_messages)
            except Exception as exc:
                raise BinaryDecisionError(
                    f"Could not process video {context_path!r} for verification: {exc}"
                ) from exc
            mm_data = {}
            if video_inputs is not None:
                mm_data["video"] = video_inputs
            all_llm_inputs.append({
                "prompt": processed_prompt,
                "multi_modal_data": mm_data,
            })
        return all_llm_inputs

    def score_potential_oom(
        self,
        prompt: str,
        video_paths: List[str],
        system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    ) -> List[str]:
        assert len(video_paths) <= self.max_videos, \
            f"Number of videos {len(video_paths)} exceeds max_videos {self.max_videos}"

        video_paths = [self._prepare_video_context(path) for path in video_paths]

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
        all_llm_inputs = self._build_video_inputs(
            prompts, context_path, system_prompt, binary=True
        )
        outputs = self.llm.generate(all_llm_inputs, sampling_params=self.sampling_params)
        return [o.outputs[0].text for o in outputs]

    def score_binary(
        self,
        prompts: List[str],
        context_path: str,
        system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    ) -> List[BinaryDecision]:
        all_llm_inputs = self._build_video_inputs(
            prompts, context_path, system_prompt
        )
        if self.verdict_method == "generated_token":
            params = SamplingParams(temperature=0.0, max_tokens=1)

            def generate_pending(indices: List[int]) -> List[str]:
                outputs = self.llm.generate(
                    [all_llm_inputs[index] for index in indices],
                    sampling_params=params,
                )
                _require_cardinality(
                    outputs, len(indices), operation="video vLLM generation"
                )
                return [output.outputs[0].text for output in outputs]

            return _parse_generated_with_retries(
                len(all_llm_inputs),
                generate_pending,
                max_retries=self.verdict_max_retries,
            )

        if not all_llm_inputs:
            return []
        if self._binary_token_ids is None:
            # Use the engine tokenizer, not the historically hard-coded
            # Qwen2.5-VL-3B processor above.  Label IDs must match the model.
            self._binary_token_ids = _local_binary_token_ids(
                self.llm, backend=self.model_name
            )
        mode = _local_logprobs_mode(self.llm)
        if mode is not None and mode != "raw_logprobs":
            raise BinaryDecisionError(
                f"{self.model_name} logits mode requires vLLM raw_logprobs; "
                f"engine reports {mode!r}"
            )
        if self.verdict_logits_mode == "top_logprobs":
            params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=20,
            )
            outputs = self.llm.generate(all_llm_inputs, sampling_params=params)
            _require_cardinality(
                outputs,
                len(all_llm_inputs),
                operation="top-logprobs video vLLM scoring",
            )
            return [
                _decision_from_logprobs(
                    yes_lp,
                    no_lp,
                    raw_text=raw_text,
                    logits_mode="top_logprobs",
                    tie_policy=self.verdict_tie_policy,
                )
                for yes_lp, no_lp, raw_text in (
                    _extract_top_local_logprobs(
                        output,
                        self._binary_token_ids,
                        backend=self.model_name,
                    )
                    for output in outputs
                )
            ]
        label_logprobs: Dict[str, List[float]] = {}
        for label in ("yes", "no"):
            token_id = self._binary_token_ids[label]
            params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                allowed_token_ids=[token_id],
                logprobs=1,
            )
            outputs = self.llm.generate(all_llm_inputs, sampling_params=params)
            _require_cardinality(
                outputs, len(all_llm_inputs),
                operation=f"forced-{label} video vLLM scoring",
            )
            label_logprobs[label] = [
                _extract_forced_local_logprob(
                    output,
                    token_id,
                    backend=self.model_name,
                    label=label,
                )
                for output in outputs
            ]
        return [
            _decision_from_logprobs(
                yes_lp, no_lp, tie_policy=self.verdict_tie_policy
            )
            for yes_lp, no_lp in zip(
                label_logprobs["yes"], label_logprobs["no"]
            )
        ]


class CLUEScorer(_VideoStreamPolicyMixin):
    def __init__(
        self,
        unli_config: Dict[str, Any],
        verdict_method: str = "auto",
        verdict_max_retries: int = 2,
    ):
        from mirage.utils import PromptBuilder
        from transformers import Qwen2_5OmniProcessor
        from qwen_omni_utils import process_mm_info
        from peft import PeftModel

        self.model_name = "CLUE"
        self.verdict_method = _validate_verdict_options(
            verdict_method, verdict_max_retries, native=True
        )
        self.verdict_max_retries = verdict_max_retries
        self.modality = unli_config["modality"]
        self._configure_video_stream_policy(
            video_stream_policy=unli_config.pop("video_stream_policy", "container"),
            video_preparation_cache_dir=unli_config.pop(
                "video_preparation_cache_dir", None
            ),
            video_ffmpeg_binary=unli_config.pop("video_ffmpeg_binary", "ffmpeg"),
            video_ffprobe_binary=unli_config.pop("video_ffprobe_binary", "ffprobe"),
            video_preparation_timeout=unli_config.pop(
                "video_preparation_timeout", 600
            ),
        )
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
        if self.modality == "video":
            prepared = {
                context: self._prepare_video_context(context)
                for context in dict.fromkeys(contexts)
            }
            contexts = [prepared[context] for context in contexts]
        scores = []
        for claim, context in tqdm(zip(claims, contexts), desc=f"Processing {self.modality}"):
            llm_inputs = self.build_messages(claim, context)
            logits = self.process_data(llm_inputs)
            score = logits.detach().cpu()[0]
            scores.append(extract_answer(score, self.processor))
        return scores

    def score_binary(
        self,
        claims: List[str],
        contexts: List[str],
    ) -> List[BinaryDecision]:
        try:
            scores = self.score(claims, contexts)
        except VideoPreparationError as exc:
            raise BinaryDecisionError(
                f"Video evidence preparation failed closed: {exc}"
            ) from exc
        return _native_decisions(scores, len(claims))


class Qwen3_5_Scorer(_VideoStreamPolicyMixin):
    """Unified text+video scorer for Qwen3.5 models.

    Pass context_path to score() for video inference; omit it for text-only.
    """

    def __init__(
        self,
        model_name: str,
        enable_thinking: bool = False,
        allowed_local_media_path: str = '/',
        verdict_method: str = "auto",
        verdict_max_retries: int = 2,
        verdict_logits_mode: str = "forced_pair",
        verdict_tie_policy: str = "error",
        fps: float = 1.0,
        video_stream_policy: str = "container",
        video_preparation_cache_dir: Optional[str] = None,
        video_ffmpeg_binary: str = "ffmpeg",
        video_ffprobe_binary: str = "ffprobe",
        video_preparation_timeout: int = 600,
        video_prepare_fps: Optional[float] = None,
        video_prepare_crf: int = 20,
    ):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.verdict_method = _validate_verdict_options(
            verdict_method, verdict_max_retries
        )
        self.verdict_max_retries = verdict_max_retries
        self.verdict_logits_mode = _validate_verdict_logits_mode(
            verdict_logits_mode
        )
        self.verdict_tie_policy = _validate_verdict_tie_policy(
            verdict_tie_policy
        )
        self._fps = fps
        self._configure_video_stream_policy(
            video_stream_policy=video_stream_policy,
            video_preparation_cache_dir=video_preparation_cache_dir,
            video_ffmpeg_binary=video_ffmpeg_binary,
            video_ffprobe_binary=video_ffprobe_binary,
            video_preparation_timeout=video_preparation_timeout,
            video_prepare_fps=video_prepare_fps,
            video_prepare_crf=video_prepare_crf,
        )
        self._binary_token_ids: Optional[Dict[str, int]] = None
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

    def score_binary(
        self,
        prompts: List[str],
        context_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        mode: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> List[BinaryDecision]:
        if audio_path is not None or mode == "audiovisual":
            raise BinaryDecisionError(
                "Qwen3.5 binary verification does not support audio or "
                "audiovisual input; use a scorer with explicit audio support"
            )
        if context_path is not None:
            return self._score_binary_video(
                prompts,
                context_path,
                system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
            )
        return self._score_binary_text(
            prompts,
            system_prompt or CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
        )

    def _binary_sampling_params(self, label: Optional[str] = None):
        if label is None:
            return SamplingParams(temperature=0.0, max_tokens=1)
        if self._binary_token_ids is None:
            self._binary_token_ids = _local_binary_token_ids(
                self.llm, backend=self.model_name
            )
        return SamplingParams(
            temperature=0.0,
            max_tokens=1,
            allowed_token_ids=[self._binary_token_ids[label]],
            logprobs=1,
        )

    def _score_binary_messages(
        self,
        all_messages: List[List[Dict[str, Any]]],
        *,
        mm_processor_kwargs: Optional[Dict[str, Any]] = None,
    ) -> List[BinaryDecision]:
        common_kwargs: Dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if mm_processor_kwargs is not None:
            common_kwargs["mm_processor_kwargs"] = mm_processor_kwargs

        if self.verdict_method == "generated_token":
            params = self._binary_sampling_params()

            def generate_pending(indices: List[int]) -> List[str]:
                outputs = self.llm.chat(
                    [all_messages[index] for index in indices],
                    sampling_params=params,
                    **common_kwargs,
                )
                _require_cardinality(
                    outputs, len(indices), operation="Qwen3.5 binary generation"
                )
                return [output.outputs[0].text for output in outputs]

            return _parse_generated_with_retries(
                len(all_messages),
                generate_pending,
                max_retries=self.verdict_max_retries,
            )

        if not all_messages:
            return []
        mode = _local_logprobs_mode(self.llm)
        if mode is not None and mode != "raw_logprobs":
            raise BinaryDecisionError(
                f"{self.model_name} logits mode requires vLLM raw_logprobs; "
                f"engine reports {mode!r}"
            )
        if self.verdict_logits_mode == "top_logprobs":
            if self._binary_token_ids is None:
                self._binary_token_ids = _local_binary_token_ids(
                    self.llm, backend=self.model_name
                )
            params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                logprobs=20,
            )
            outputs = self.llm.chat(
                all_messages,
                sampling_params=params,
                **common_kwargs,
            )
            _require_cardinality(
                outputs,
                len(all_messages),
                operation="top-logprobs Qwen3.5 scoring",
            )
            return [
                _decision_from_logprobs(
                    yes_lp,
                    no_lp,
                    raw_text=raw_text,
                    logits_mode="top_logprobs",
                    tie_policy=self.verdict_tie_policy,
                )
                for yes_lp, no_lp, raw_text in (
                    _extract_top_local_logprobs(
                        output,
                        self._binary_token_ids,
                        backend=self.model_name,
                    )
                    for output in outputs
                )
            ]
        label_logprobs: Dict[str, List[float]] = {}
        for label in ("yes", "no"):
            params = self._binary_sampling_params(label)
            token_id = self._binary_token_ids[label]
            outputs = self.llm.chat(
                all_messages,
                sampling_params=params,
                **common_kwargs,
            )
            _require_cardinality(
                outputs, len(all_messages),
                operation=f"forced-{label} Qwen3.5 scoring",
            )
            label_logprobs[label] = [
                _extract_forced_local_logprob(
                    output,
                    token_id,
                    backend=self.model_name,
                    label=label,
                )
                for output in outputs
            ]
        return [
            _decision_from_logprobs(
                yes_lp, no_lp, tie_policy=self.verdict_tie_policy
            )
            for yes_lp, no_lp in zip(
                label_logprobs["yes"], label_logprobs["no"]
            )
        ]

    def _score_binary_text(
        self,
        prompts: List[str],
        system_prompt: str,
    ) -> List[BinaryDecision]:
        messages = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]
            for prompt in prompts
        ]
        return self._score_binary_messages(messages)

    def _score_binary_video(
        self,
        prompts: List[str],
        context_path: str,
        system_prompt: str,
    ) -> List[BinaryDecision]:
        context_path = self._prepare_video_context_binary(context_path)
        if not context_path.startswith("file://"):
            context_path = f"file://{context_path}"
        messages = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "video_url", "video_url": {"url": context_path}},
                    {"type": "text", "text": prompt},
                ]},
            ]
            for prompt in prompts
        ]
        return self._score_binary_messages(
            messages, mm_processor_kwargs={"fps": self._fps}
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
        context_path = self._prepare_video_context(context_path)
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
            mm_processor_kwargs={"fps": self._fps},
            chat_template_kwargs={"enable_thinking": self.enable_thinking},
        )
        return [o.outputs[0].text for o in outputs]


class APIScorer(_VideoStreamPolicyMixin):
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
        verdict_method: str = "auto",
        verdict_max_retries: int = 2,
        verdict_token_ids: Optional[Mapping[str, int]] = None,
        verdict_logits_mode: str = "forced_pair",
        verdict_tie_policy: str = "error",
        video_stream_policy: str = "container",
        video_preparation_cache_dir: Optional[str] = None,
        video_ffmpeg_binary: str = "ffmpeg",
        video_ffprobe_binary: str = "ffprobe",
        video_preparation_timeout: int = 600,
        video_prepare_fps: Optional[float] = None,
        video_prepare_crf: int = 20,
        api_timeout: Optional[float] = None,
        **kwargs,
    ):
        try:
            import openai
        except ImportError:
            logger.error("openai package not installed. Run: pip install openai")
            sys.exit(1)

        self.model_name = "API"
        # A long video prefill can outlast the SDK's 600s default and surface as
        # APITimeoutError hours into a collection run. None keeps the default,
        # so only runs that ask for a longer budget change behavior.
        client_kwargs = {"base_url": api_base, "api_key": api_key}
        if api_timeout is not None:
            client_kwargs["timeout"] = api_timeout
        self._client = openai.OpenAI(**client_kwargs)
        self.verdict_method = _validate_verdict_options(
            verdict_method, verdict_max_retries
        )
        self.verdict_max_retries = verdict_max_retries
        self.verdict_logits_mode = _validate_verdict_logits_mode(
            verdict_logits_mode
        )
        self.verdict_tie_policy = _validate_verdict_tie_policy(
            verdict_tie_policy
        )
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key
        self._api_model = api_model
        # Endpoint failover. A collection cell is one long serial stream bound
        # to a single endpoint; if that endpoint dies the driver raises and the
        # worker discards hours of work. MIRAGE_API_BASE_POOL names a file
        # listing live endpoints (kept current by the fleet manager), so a
        # connection failure can move to a healthy peer instead of failing.
        # Explicit env var wins; otherwise fall back to the repo's standard
        # endpoint list if it exists, so a driver launched by an already
        # running worker gains failover without needing the worker restarted.
        self._api_base_pool_path = os.environ.get("MIRAGE_API_BASE_POOL")
        if not self._api_base_pool_path:
            default_pool = os.path.join(
                ".scripts_internal", "runtime", "multivent_endpoints", "qwen.txt")
            if os.path.isfile(default_pool):
                self._api_base_pool_path = default_pool
        self._api_client_kwargs = dict(client_kwargs)
        self._failed_endpoints = set()
        self._failover_count = 0
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._enable_thinking = enable_thinking
        self._fps = fps
        self._text_only_output = text_only_output
        self._stream = stream
        self._supports_audio = supports_audio
        self._configure_video_stream_policy(
            video_stream_policy=video_stream_policy,
            video_preparation_cache_dir=video_preparation_cache_dir,
            video_ffmpeg_binary=video_ffmpeg_binary,
            video_ffprobe_binary=video_ffprobe_binary,
            video_preparation_timeout=video_preparation_timeout,
            video_prepare_fps=video_prepare_fps,
            video_prepare_crf=video_prepare_crf,
        )
        self._audio_warned = False
        self._user = os.environ.get("EVAL_API_USER") or os.environ.get("USER") or getpass.getuser()
        self._video_uri_cache: OrderedDict = OrderedDict()
        self._audio_uri_cache: OrderedDict = OrderedDict()
        self._uri_cache_max = 16
        self._binary_token_ids = _explicit_binary_token_ids(
            verdict_token_ids, backend="APIScorer"
        )
        self._binary_token_lock = threading.Lock()

    def score(
        self,
        prompts: List[str],
        context_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        mode: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> List[str]:
        if mode == "audiovisual" and context_path is not None:
            if self.video_stream_policy == "visual_only":
                raise VideoPreparationError(
                    "video_stream_policy='visual_only' cannot be combined with "
                    "audiovisual scoring; use policy='container' for AV evidence"
                )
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

    def score_binary(
        self,
        prompts: List[str],
        context_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        mode: Optional[str] = None,
        system_prompt: Optional[str] = None,
    ) -> List[BinaryDecision]:
        """Return strict binary decisions without changing raw ``score()``.

        ``generated_token`` requests a single deterministic token and retries
        only responses that fail strict parsing. ``logits`` either makes two
        separately forced requests (``forced_pair``) or requires both exact
        labels in one deterministic top-20 response (``top_logprobs``).
        """
        if mode == "audiovisual" and context_path is not None:
            if self.video_stream_policy == "visual_only":
                raise BinaryDecisionError(
                    "video_stream_policy='visual_only' cannot be combined with "
                    "audiovisual scoring; use policy='container' for AV evidence"
                )
            if not self._supports_audio:
                raise BinaryDecisionError(
                    "The configured API model does not support audiovisual "
                    "verification; refusing to silently use video-only evidence"
                )
            video_uri = self._video_data_uri(context_path, binary=True)
            messages = [
                self._binary_api_messages(
                    prompt, system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
                    media_type="video", media_uri=video_uri,
                )
                for prompt in prompts
            ]
        elif audio_path is not None:
            if not self._supports_audio:
                raise BinaryDecisionError(
                    "The configured API model does not support audio input"
                )
            audio_uri = self._audio_data_uri(audio_path)
            messages = [
                self._binary_api_messages(
                    prompt, system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
                    media_type="audio", media_uri=audio_uri,
                )
                for prompt in prompts
            ]
        elif context_path is not None:
            video_uri = self._video_data_uri(context_path, binary=True)
            messages = [
                self._binary_api_messages(
                    prompt, system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
                    media_type="video", media_uri=video_uri,
                )
                for prompt in prompts
            ]
        else:
            messages = [
                self._binary_api_messages(
                    prompt, system_prompt or CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
                )
                for prompt in prompts
            ]

        if self.verdict_method == "generated_token":
            def generate_pending(indices: List[int]) -> List[str]:
                selected = [messages[index] for index in indices]
                return self._parallel_binary_api_calls(
                    selected, self._call_binary_generated_api
                )

            return _parse_generated_with_retries(
                len(messages),
                generate_pending,
                max_retries=self.verdict_max_retries,
            )

        if self._stream:
            raise BinaryDecisionError(
                "APIScorer logits mode does not support stream=True because "
                "the current streaming path does not preserve token logprobs"
            )
        if not messages:
            return []
        if self.verdict_logits_mode == "top_logprobs":
            token_ids = self._ensure_remote_binary_token_ids()

            def top_logprobs_call(message):
                return self._call_binary_top_logprobs_api(message, token_ids)

            triples = self._parallel_binary_api_calls(
                messages, top_logprobs_call
            )
            return [
                _decision_from_logprobs(
                    yes_lp,
                    no_lp,
                    raw_text=raw_text,
                    logits_mode="top_logprobs",
                    tie_policy=self.verdict_tie_policy,
                )
                for yes_lp, no_lp, raw_text in triples
            ]
        token_ids = self._ensure_remote_binary_token_ids()
        label_logprobs: Dict[str, List[float]] = {}
        for label in ("yes", "no"):
            token_id = token_ids[label]

            def forced_call(message, label=label, token_id=token_id):
                return self._call_binary_forced_api(message, label, token_id)

            label_logprobs[label] = self._parallel_binary_api_calls(
                messages, forced_call
            )
        decisions = []
        for yes_lp, no_lp in zip(
            label_logprobs["yes"], label_logprobs["no"]
        ):
            if math.isclose(yes_lp, 0.0, abs_tol=1e-12) and math.isclose(
                no_lp, 0.0, abs_tol=1e-12
            ):
                raise BinaryDecisionError(
                    "The API returned zero for both separately forced label "
                    "logprobs. This normally means the server is using "
                    "processed_logprobs; logits mode requires vLLM "
                    "raw_logprobs."
                )
            decisions.append(
                _decision_from_logprobs(
                    yes_lp,
                    no_lp,
                    logits_mode="forced_pair",
                    tie_policy=self.verdict_tie_policy,
                )
            )
        return decisions

    def _binary_api_messages(
        self,
        prompt: str,
        system_prompt: str,
        *,
        media_type: Optional[str] = None,
        media_uri: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if media_type is None:
            user_content: Any = prompt
        elif media_type == "video":
            user_content = [
                {
                    "type": "video_url",
                    "video_url": {"url": media_uri},
                    "fps": self._fps,
                },
                {"type": "text", "text": prompt},
            ]
        elif media_type == "audio":
            user_content = [
                {"type": "audio_url", "audio_url": {"url": media_uri}},
                {"type": "text", "text": prompt},
            ]
        else:
            raise BinaryDecisionError(f"Unknown API media type: {media_type!r}")
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _binary_extra_body(self, **updates) -> Dict[str, Any]:
        extra = self._build_extra_body()
        extra["chat_template_kwargs"] = {"enable_thinking": False}
        extra.update(updates)
        return extra

    def _call_binary_generated_api(self, messages: List[Dict[str, Any]]) -> str:
        def _do():
            response = self._client.chat.completions.create(
                model=self._api_model,
                messages=messages,
                temperature=0.0,
                max_tokens=1,
                user=self._user,
                extra_body=self._binary_extra_body(),
                stream=self._stream,
            )
            if self._stream:
                return self._collect_stream(response)
            return response.choices[0].message.content or ""

        return self._call_with_retry(_do)

    def _parallel_binary_api_calls(
        self,
        messages: List[List[Dict[str, Any]]],
        call: Callable[[List[Dict[str, Any]]], Any],
    ) -> List[Any]:
        if not messages:
            return []
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(32, len(messages))) as pool:
            futures = {
                pool.submit(call, message): index
                for index, message in enumerate(messages)
            }
            results: List[Any] = [None] * len(messages)
            for future in as_completed(futures):
                results[futures[future]] = future.result()
        _require_cardinality(results, len(messages), operation="binary API scoring")
        return results

    def _tokenize_endpoint(self) -> str:
        parsed = urlsplit(self._api_base)
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        path = f"{path}/tokenize" if path else "/tokenize"
        return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))

    def _remote_single_token_id(self, label: str) -> int:
        try:
            import requests
            headers = {"Authorization": f"Bearer {self._api_key}"}
            response = requests.post(
                self._tokenize_endpoint(),
                json={
                    "model": self._api_model,
                    "prompt": label,
                    "add_special_tokens": False,
                    "return_token_strs": True,
                },
                headers=headers,
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            token_ids = payload.get("tokens")
        except Exception as exc:
            raise BinaryDecisionError(
                "APIScorer logits mode requires a vLLM-compatible /tokenize "
                f"endpoint; tokenizing {label!r} failed: {exc}"
            ) from exc
        if not isinstance(token_ids, list) or len(token_ids) != 1:
            raise BinaryDecisionError(
                "APIScorer logits mode requires each lowercase label to be one "
                f"token; {label!r} produced {token_ids!r}"
            )
        token_id = token_ids[0]
        if (
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            or token_id < 0
        ):
            raise BinaryDecisionError(
                f"The /tokenize endpoint returned an invalid id for {label!r}: "
                f"{token_id!r}"
            )
        return token_id

    def _ensure_remote_binary_token_ids(self) -> Dict[str, int]:
        if self._binary_token_ids is not None:
            return self._binary_token_ids
        with self._binary_token_lock:
            if self._binary_token_ids is None:
                token_ids = {
                    "yes": self._remote_single_token_id("yes"),
                    "no": self._remote_single_token_id("no"),
                }
                if token_ids["yes"] == token_ids["no"]:
                    raise BinaryDecisionError(
                        "The API tokenizer maps 'yes' and 'no' to the same id"
                    )
                self._binary_token_ids = token_ids
        return self._binary_token_ids

    def _call_binary_forced_api(
        self,
        messages: List[Dict[str, Any]],
        label: str,
        token_id: int,
    ) -> float:
        def _do():
            return self._client.chat.completions.create(
                model=self._api_model,
                messages=messages,
                temperature=0.0,
                max_tokens=1,
                user=self._user,
                logprobs=True,
                top_logprobs=1,
                extra_body=self._binary_extra_body(
                    allowed_token_ids=[token_id]
                ),
                stream=False,
            )

        try:
            response = self._call_with_retry(_do)
            choice = response.choices[0]
            raw_text = choice.message.content or ""
            parsed = parse_generated_token(raw_text, method="logits")
            if parsed.supported != (label == "yes"):
                raise ValueError(
                    f"forced {label!r} request generated {raw_text!r}"
                )
            content = choice.logprobs.content
            if content is None or len(content) != 1:
                raise ValueError(
                    f"expected one output-token logprob, got {content!r}"
                )
            value = float(content[0].logprob)
        except BinaryDecisionError:
            raise
        except Exception as exc:
            raise BinaryDecisionError(
                "APIScorer logits mode requires vLLM allowed_token_ids and "
                f"chat logprobs; forced {label!r} request failed: {exc}"
            ) from exc
        if not math.isfinite(value) or value > 1e-7:
            raise BinaryDecisionError(
                "The API did not return a valid raw log-probability for "
                f"{label!r}: {value!r}. Ensure vLLM uses raw_logprobs rather "
                "than a raw/processed logits mode."
            )
        return value

    def _call_binary_top_logprobs_api(
        self,
        messages: List[Dict[str, Any]],
        token_ids: Mapping[str, int],
    ) -> tuple[float, float, str]:
        """Get both exact lowercase labels from one deterministic API call."""
        def _do():
            return self._client.chat.completions.create(
                model=self._api_model,
                messages=messages,
                temperature=0.0,
                max_tokens=1,
                user=self._user,
                logprobs=True,
                top_logprobs=20,
                extra_body=self._binary_extra_body(
                    allowed_token_ids=[token_ids["yes"], token_ids["no"]]
                ),
                stream=False,
            )

        try:
            response = self._call_with_retry(_do)
            if len(response.choices) != 1:
                raise BinaryDecisionError(
                    "API top_logprobs response must contain exactly one choice; "
                    f"got {len(response.choices)}"
                )
            return _extract_api_top_logprobs(response.choices[0])
        except BinaryDecisionError:
            raise
        except Exception as exc:
            raise BinaryDecisionError(
                "APIScorer top_logprobs mode requires chat logprobs with both "
                f"exact lowercase labels in the top 20 candidates: {exc}"
            ) from exc

    def _endpoint_pool(self):
        """Live endpoints from the pool file, current one and known-bad excluded."""
        if not self._api_base_pool_path:
            return []
        try:
            with open(self._api_base_pool_path) as fh:
                candidates = [l.strip().rstrip("/") for l in fh if l.strip()]
        except OSError:
            return []
        return [c for c in candidates
                if c != self._api_base and c not in self._failed_endpoints]

    def _failover(self):
        """Repoint this scorer at a healthy peer. True if it moved."""
        import urllib.request
        pool = self._endpoint_pool()
        if not pool:
            # Nothing else known. Clear the blocklist so an endpoint that has
            # since recovered can be tried again rather than failing outright.
            self._failed_endpoints.clear()
            pool = self._endpoint_pool()
            if not pool:
                return False
        self._failed_endpoints.add(self._api_base)
        for cand in pool:
            try:
                with urllib.request.urlopen(
                        cand.rsplit("/v1", 1)[0] + "/health", timeout=10) as r:
                    if r.status != 200:
                        continue
            except Exception:
                continue
            try:
                import openai
                kwargs = dict(self._api_client_kwargs)
                kwargs["base_url"] = cand
                self._client = openai.OpenAI(**kwargs)
            except Exception:
                continue
            previous = self._api_base
            self._api_base = cand
            self._failover_count += 1
            logger.warning("endpoint failover %d: %s -> %s",
                           self._failover_count, previous, cand)
            return True
        return False

    def _call_with_retry(self, fn, max_retries=5, base_delay=30):
        for attempt in range(max_retries + 1):
            try:
                return fn()
            except Exception as e:
                err = str(e)
                is_rate_limit = "429" in err
                is_content_filter = "data_inspection" in err
                # Connection/timeout failures usually mean the endpoint died,
                # not that the request is bad. Retrying the same dead address
                # cannot succeed, so move to a healthy peer first.
                is_connection = isinstance(e, _API_CONNECTION_ERRORS) or any(
                    t in err for t in ("Connection error", "Connection reset",
                                       "Remote end closed", "Max retries exceeded"))
                retryable = is_rate_limit or is_content_filter or is_connection
                if not retryable:
                    raise
                if is_connection and self._failover():
                    # New endpoint: retry immediately, and do not let endpoint
                    # churn consume the budget meant for genuine rate limits.
                    continue
                if attempt == max_retries:
                    raise
                if is_connection:
                    delay = min(60 * (2 ** attempt), 600)
                    logger.warning("Connection error (attempt %d/%d), no healthy "
                                   "peer; retrying %s in %ds: %s",
                                   attempt + 1, max_retries, self._api_base, delay, e)
                    time.sleep(delay)
                    continue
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

    def _video_data_uri(self, context_path: str, *, binary: bool = False) -> str:
        path = (
            self._prepare_video_context_binary(context_path)
            if binary
            else self._prepare_video_context(context_path)
        )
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
            raise BinaryDecisionError(
                "The configured API model does not support audio input; refusing "
                "to convert an unavailable judgment into an unsupported verdict"
            )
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


class CLUEAPIScorer(_VideoStreamPolicyMixin):
    """Scorer that calls a remote CLUE FastAPI server."""

    def __init__(
        self,
        api_base: str = "http://localhost:8092",
        modality: str = "text",
        verdict_method: str = "auto",
        verdict_max_retries: int = 2,
        video_stream_policy: str = "container",
        video_preparation_cache_dir: Optional[str] = None,
        video_ffmpeg_binary: str = "ffmpeg",
        video_ffprobe_binary: str = "ffprobe",
        video_preparation_timeout: int = 600,
        video_prepare_fps: Optional[float] = None,
        video_prepare_crf: int = 20,
    ):
        import requests as _requests
        self.model_name = "CLUE"
        self.verdict_method = _validate_verdict_options(
            verdict_method, verdict_max_retries, native=True
        )
        self.verdict_max_retries = verdict_max_retries
        self._api_base = api_base.rstrip("/")
        self._modality = modality
        if modality == "av" and video_stream_policy == "visual_only":
            raise VideoPreparationError(
                "video_stream_policy='visual_only' cannot be combined with "
                "CLUE audiovisual scoring"
            )
        self._configure_video_stream_policy(
            video_stream_policy=video_stream_policy,
            video_preparation_cache_dir=video_preparation_cache_dir,
            video_ffmpeg_binary=video_ffmpeg_binary,
            video_ffprobe_binary=video_ffprobe_binary,
            video_preparation_timeout=video_preparation_timeout,
            video_prepare_fps=video_prepare_fps,
            video_prepare_crf=video_prepare_crf,
        )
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
            if self._modality == "video":
                prepared = {
                    ctx: self._prepare_video_context(ctx) for ctx in unique
                }
            else:
                prepared = {ctx: ctx for ctx in unique}
            encoded = {
                ctx: self._encode_media(prepared[ctx]) for ctx in unique
            }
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

    def score_binary(
        self,
        claims: List[str],
        contexts: List[str],
    ) -> List[BinaryDecision]:
        try:
            scores = self.score(claims, contexts)
        except VideoPreparationError as exc:
            raise BinaryDecisionError(
                f"Video evidence preparation failed closed: {exc}"
            ) from exc
        return _native_decisions(scores, len(claims))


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
    api_cfg = dict(api_config or {})
    unli_cfg = dict(unli_config or {})
    verdict_method = api_cfg.get(
        "verdict_method", unli_cfg.get("verdict_method", "auto")
    )
    verdict_max_retries = api_cfg.get(
        "verdict_max_retries", unli_cfg.get("verdict_max_retries", 2)
    )
    verdict_logits_mode = api_cfg.get("verdict_logits_mode", "forced_pair")
    video_options = {
        key: api_cfg[key]
        for key in (
            "video_stream_policy",
            "video_preparation_cache_dir",
            "video_ffmpeg_binary",
            "video_ffprobe_binary",
            "video_preparation_timeout",
            "video_prepare_fps",
            "video_prepare_crf",
        )
        if key in api_cfg
    }
    if scorer_name == 'CLUE':
        cfg = unli_cfg
        cfg.pop("verdict_method", None)
        cfg.pop("verdict_max_retries", None)
        cfg['modality'] = modality
        for key, value in video_options.items():
            cfg.setdefault(key, value)
        return CLUEScorer(
            unli_config=cfg,
            verdict_method=verdict_method,
            verdict_max_retries=verdict_max_retries,
        )
    if scorer_name == 'CLUE_API':
        api_base = api_cfg.get("api_base", "http://localhost:8092")
        collection_mod = api_cfg.get("collection_modality")
        effective_modality = collection_mod if (collection_mod and modality != "text") else modality
        return CLUEAPIScorer(
            api_base=api_base,
            modality=effective_modality,
            verdict_method=verdict_method,
            verdict_max_retries=verdict_max_retries,
            **video_options,
        )
    if scorer_name == 'API':
        return APIScorer(**api_cfg)
    if 'Qwen3.5' in scorer_name or 'Qwen3.6' in scorer_name:
        return Qwen3_5_Scorer(
            model_name=scorer_name,
            verdict_method=verdict_method,
            verdict_max_retries=verdict_max_retries,
            verdict_logits_mode=verdict_logits_mode,
            fps=api_cfg.get("fps", 1.0),
            **video_options,
        )
    if modality == "video":
        return Text2VideoVLLMScorer(
            model_name=scorer_name,
            verdict_method=verdict_method,
            verdict_max_retries=verdict_max_retries,
            verdict_logits_mode=verdict_logits_mode,
            fps=api_cfg.get("fps", 0.25),
            **video_options,
        )
    return Text2TextVLLMScorer(
        model_name=scorer_name,
        verdict_method=verdict_method,
        verdict_max_retries=verdict_max_retries,
        verdict_logits_mode=verdict_logits_mode,
    )
