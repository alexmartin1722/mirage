"""FastAPI server for CLUE (Calibrated Latent Uncertainty Estimation) inference.

Loads the Qwen2.5-Omni-3B + LoRA model once at startup and exposes a
POST /score endpoint that accepts claims + contexts for text, audio, or video
modalities and returns probability scores.

Environment variables:
    CLUE_PATH       Path to the CLUE repo (added to sys.path)
    CLUE_MODEL_PATH Path to the base Qwen2.5-Omni model
    CLUE_LORA_PATH  Path to the CLUE LoRA adapter weights
    CLUE_CACHE_DIR  Directory for caching decoded media files (default: /tmp/clue_cache)

Usage:
    # Set environment variables first:
    export CLUE_PATH=/path/to/CLUE
    export CLUE_MODEL_PATH=/path/to/CLUE/model
    export CLUE_LORA_PATH=/path/to/CLUE/lora

    # Start the server:
    uvicorn scripts.servers.serve_clue:app --host 0.0.0.0 --port 8092

    # Or via the sbatch wrapper:
    sbatch scripts/servers/serve_clue.sh

    # Then run evaluation against it:
    python infof1_wikivideo.py \\
        --model_name clue_api \\
        --api_base http://<hostname>:8092 \\
        --prediction data/wikivideo/model_preds/qwen_72b_cag_relevant_citations.json \\
        --reference data/wikivideo/human_eval_subset.json
"""

import sys
import os
import base64
import copy
import hashlib
import logging
import math
import pathlib
import pickle
import re
import threading

sys.path.insert(0, os.environ.get("CLUE_PATH", ""))

import torch
from collections import OrderedDict
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

from utils import PromptBuilder, extract_answer
from prompt import NLI_PROMPT, NLI_SYSTEM_PROMPT, NLI_SYSTEM_PROMPT_AUDIO, NLI_PROMPT_AUDIO
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from peft import PeftModel
from qwen_omni_utils import process_mm_info

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_PATH = os.environ["CLUE_MODEL_PATH"]
LORA_PATH = os.environ["CLUE_LORA_PATH"]

MEDIA_CACHE_DIR = pathlib.Path(os.environ.get("CLUE_CACHE_DIR", "/tmp/clue_cache"))
KV_CACHE_MAX_ENTRIES = int(os.environ.get("CLUE_KV_CACHE_MAX", "4"))
KV_CACHE_ENABLED = os.environ.get("CLUE_KV_CACHE_ENABLED", "0") == "1"

CLAIM_MARKER = "<<__CLUE_CLAIM_SPLIT__>>"

NLI_SYSTEM_PROMPT_AV = """
You are a probability estimation model.
Analyze the video and audio and the claim.
Output ONLY one single probability token representing the likelihood that the claim is true.
Do not output any other text or explanation.
"""

# ---------------------------------------------------------------------------
# Global state (set at startup)
# ---------------------------------------------------------------------------

model = None
processor = None
_base_thinker = None
_kv_prefix_cache: OrderedDict = OrderedDict()
_inference_lock = threading.Lock()

# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor, _base_thinker
    if not MODEL_PATH:
        raise RuntimeError("CLUE_MODEL_PATH environment variable is not set")
    if not LORA_PATH:
        raise RuntimeError("CLUE_LORA_PATH environment variable is not set")
    logger.info("Loading CLUE model from %s with LoRA from %s", MODEL_PATH, LORA_PATH)
    processor = Qwen2_5OmniProcessor.from_pretrained(MODEL_PATH)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="flash_attention_2",
    )
    model = PeftModel.from_pretrained(model, LORA_PATH)
    model.eval()
    _base_thinker = model.base_model.model
    logger.info("CLUE model loaded (base_thinker type: %s)", type(_base_thinker).__name__)
    MEDIA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(lifespan=lifespan)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class ScoreRequest(BaseModel):
    claims: List[str]
    contexts: List[str]
    modality: str = "text"
    user: str = "unknown"


class ScoreResponse(BaseModel):
    scores: List[float]


# ---------------------------------------------------------------------------
# Media-first message builders (for KV-prefix caching)
# ---------------------------------------------------------------------------


def _build_marker_messages_video(context: str) -> list:
    return [
        {"role": "system", "content": [{"type": "text", "text": NLI_SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "video": context, "resized_height": 256, "resized_width": 256, "fps": 0.5},
            {"type": "text", "text": CLAIM_MARKER},
        ]},
    ]


def _build_marker_messages_audio(context: str) -> list:
    return [
        {"role": "system", "content": [{"type": "text", "text": NLI_SYSTEM_PROMPT_AUDIO}]},
        {"role": "user", "content": [
            {"type": "audio", "audio": context},
            {"type": "text", "text": CLAIM_MARKER},
        ]},
    ]


def _build_marker_messages_av(context: str) -> list:
    return [
        {"role": "system", "content": [{"type": "text", "text": NLI_SYSTEM_PROMPT_AV}]},
        {"role": "user", "content": [
            {"type": "video", "video": context, "resized_height": 256, "resized_width": 256, "fps": 0.5},
            {"type": "text", "text": CLAIM_MARKER},
        ]},
    ]


MARKER_BUILDERS = {
    "video": _build_marker_messages_video,
    "audio": _build_marker_messages_audio,
    "av": _build_marker_messages_av,
}


def build_messages_av(claim: str, video_path: str) -> list:
    return [
        {"role": "system", "content": [{"type": "text", "text": NLI_SYSTEM_PROMPT_AV}]},
        {"role": "user", "content": [
            {"type": "text", "text": NLI_PROMPT.format(text=claim)},
            {"type": "video", "video": video_path, "resized_height": 256, "resized_width": 256, "fps": 0.5},
        ]},
    ]


# ---------------------------------------------------------------------------
# Level 1: Disk-based media preprocessing cache
# ---------------------------------------------------------------------------


def _media_cache_path(file_path: str, modality: str, use_audio: bool) -> pathlib.Path:
    key = f"{file_path}|{modality}|{use_audio}"
    h = hashlib.sha256(key.encode()).hexdigest()[:24]
    return MEDIA_CACHE_DIR / f"media_{h}.pkl"


def _get_or_process_media(messages: list, modality: str, use_audio: bool, file_path: str):
    cache_file = _media_cache_path(file_path, modality, use_audio)

    if cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                audios, images, videos = pickle.load(f)
            logger.debug("Media cache HIT: %s", cache_file.name)
            return audios, images, videos
        except Exception as e:
            logger.warning("Media cache load failed (%s): %s", cache_file.name, e)

    audios, images, videos = process_mm_info(messages, use_audio_in_video=use_audio)
    logger.debug("Media cache MISS: %s", cache_file.name)

    try:
        tmp = cache_file.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump((audios, images, videos), f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.rename(cache_file)
    except Exception as e:
        logger.warning("Media cache write failed: %s", e)

    return audios, images, videos


# ---------------------------------------------------------------------------
# Data-URI decoding (client sends base64-encoded media inline)
# ---------------------------------------------------------------------------

_MIME_TO_EXT = {
    "video/mp4": "mp4", "video/x-matroska": "mkv",
    "audio/wav": "wav", "audio/mpeg": "mp3",
    "audio/ogg": "ogg", "audio/flac": "flac", "audio/mp4": "m4a",
}


def _resolve_context(context: str) -> str:
    if not context.startswith("data:"):
        return context

    header, b64_data = context.split(",", 1)
    mime = header.split(":")[1].split(";")[0]
    ext = _MIME_TO_EXT.get(mime, "mp4")

    content_hash = hashlib.sha256(b64_data.encode()).hexdigest()[:24]
    cache_path = MEDIA_CACHE_DIR / f"decoded_{content_hash}.{ext}"

    if not cache_path.exists():
        raw = base64.b64decode(b64_data)
        tmp = cache_path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(raw)
        tmp.rename(cache_path)
        logger.info("Decoded data URI to %s (%d bytes)", cache_path.name, len(raw))

    return str(cache_path)


# ---------------------------------------------------------------------------
# Level 3: In-memory KV-prefix cache
# ---------------------------------------------------------------------------


def _compute_and_cache_prefix(context: str, modality: str) -> dict:
    builder = MARKER_BUILDERS[modality]
    messages = builder(context)

    full_text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if CLAIM_MARKER not in full_text:
        raise ValueError(f"Marker not found in template output for modality={modality}")
    prefix_text, suffix_template = full_text.split(CLAIM_MARKER, 1)

    use_audio = modality in ("audio", "av")
    audios, images, videos = _get_or_process_media(messages, modality, use_audio, context)

    inputs = processor(
        text=prefix_text, audio=audios, images=images, videos=videos,
        return_tensors="pt", padding=True, use_audio_in_video=use_audio,
    )
    inputs = inputs.to(model.device).to(model.dtype)

    with torch.no_grad():
        outputs = model(**inputs, use_cache=True)

    prefix_len = inputs["input_ids"].shape[1]
    rope_deltas = _base_thinker.rope_deltas.clone() if _base_thinker.rope_deltas is not None else None

    state = {
        "kv_cache": outputs.past_key_values,
        "prefix_len": prefix_len,
        "suffix_template": suffix_template,
        "rope_deltas": rope_deltas,
    }

    logger.info("KV prefix cached: context=%s modality=%s prefix_len=%d", context[-40:], modality, prefix_len)
    return state


def _forward_with_cached_prefix(claim: str, prefix_state: dict) -> float:
    suffix_template = prefix_state["suffix_template"]
    prefix_len = prefix_state["prefix_len"]

    suffix_text = NLI_PROMPT.format(text=claim) + suffix_template
    suffix_tokens = processor.tokenizer(suffix_text, add_special_tokens=False, return_tensors="pt")
    suffix_ids = suffix_tokens["input_ids"].to(model.device)
    suffix_len = suffix_ids.shape[1]

    cloned_kv = copy.deepcopy(prefix_state["kv_cache"])

    if prefix_state["rope_deltas"] is not None:
        _base_thinker.rope_deltas = prefix_state["rope_deltas"].clone()

    full_mask = torch.ones(1, prefix_len + suffix_len, device=model.device, dtype=torch.long)
    cache_position = torch.arange(prefix_len, prefix_len + suffix_len, device=model.device)

    with torch.no_grad():
        outputs = model(
            input_ids=suffix_ids,
            attention_mask=full_mask,
            past_key_values=cloned_kv,
            use_cache=False,
            cache_position=cache_position,
        )

    logits = outputs.logits.detach()
    return _parse_answer(extract_answer(logits, processor))


def _infer_batch_cached(claims: list, context: str, modality: str) -> list:
    cache_key = (context, modality)

    if cache_key not in _kv_prefix_cache:
        if len(_kv_prefix_cache) >= KV_CACHE_MAX_ENTRIES:
            evicted = _kv_prefix_cache.popitem(last=False)
            logger.info("KV cache evicted: %s", evicted[0])
        _kv_prefix_cache[cache_key] = _compute_and_cache_prefix(context, modality)
    else:
        _kv_prefix_cache.move_to_end(cache_key)

    prefix_state = _kv_prefix_cache[cache_key]

    scores = []
    for i, claim in enumerate(claims):
        try:
            score = _forward_with_cached_prefix(claim, prefix_state)
        except Exception as e:
            logger.warning("KV-cached forward failed for claim %d: %s. Falling back.", i, e, exc_info=True)
            score = _infer_single(claim, context, modality)
        scores.append(score)
    return scores


# ---------------------------------------------------------------------------
# Original single-claim inference (with Level 1 media cache)
# ---------------------------------------------------------------------------


def _parse_answer(answer_value) -> float:
    """Validate CLUE's numeric confidence without converting failures to zero."""
    if isinstance(answer_value, bool):
        raise ValueError("CLUE score cannot be Boolean")
    if isinstance(answer_value, (int, float)):
        score = float(answer_value)
    elif isinstance(answer_value, str):
        text = answer_value.strip()
        tagged = re.fullmatch(r"<answer>\s*([^<>]+?)\s*</answer>", text)
        numeric_text = tagged.group(1) if tagged else text
        try:
            score = float(numeric_text)
        except ValueError as exc:
            raise ValueError(
                "Malformed CLUE output; expected a bare numeric probability or "
                f"one numeric <answer>...</answer> value, got {answer_value!r}"
            ) from exc
    else:
        raise ValueError(
            f"Malformed CLUE output; expected a numeric probability, got {type(answer_value).__name__}"
        )
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"CLUE score must be finite and in [0, 1], got {score!r}")
    return score


def _infer_single(claim: str, context: str, modality: str) -> float:
    if modality == "text":
        messages = PromptBuilder.build_messages_text(claim=claim, sentence=context)
    elif modality == "audio":
        messages = PromptBuilder.build_messages_audio(claim=claim, audio_path=context)
    elif modality == "video":
        messages = PromptBuilder.build_messages_vl(claim=claim, video_path=context)
    elif modality == "av":
        messages = build_messages_av(claim=claim, video_path=context)
    else:
        raise ValueError(f"Unknown modality: {modality}")

    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    if modality == "text":
        inputs = processor(text=text, return_tensors="pt", padding=True)
    else:
        use_audio = modality in ("audio", "av")
        try:
            audios, images, videos = _get_or_process_media(messages, modality, use_audio, context)
            inputs = processor(
                text=text, audio=audios, images=images, videos=videos,
                return_tensors="pt", padding=True, use_audio_in_video=use_audio,
            )
        except Exception as e:
            if modality in ("video", "av"):
                logger.warning("Audio+video processing failed: %s. Falling back to video-only.", e)
                try:
                    audios, images, videos = _get_or_process_media(messages, modality, False, context)
                    inputs = processor(
                        text=text, audio=audios, images=images, videos=videos,
                        return_tensors="pt", padding=True, use_audio_in_video=False,
                    )
                except Exception as e2:
                    raise RuntimeError(
                        "Both audio/video preprocessing and the video-only fallback failed"
                    ) from e2
            else:
                raise RuntimeError(f"Media preprocessing failed for modality={modality}") from e

    inputs = inputs.to(model.device).to(model.dtype)
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits.detach()
    return _parse_answer(extract_answer(logits, processor))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/score", response_model=ScoreResponse)
def score_claims(request: ScoreRequest):
    logger.info("score request: user=%s modality=%s claims=%d contexts=%d",
                request.user, request.modality, len(request.claims), len(request.contexts))
    contexts = [_resolve_context(ctx) for ctx in request.contexts]
    if len(contexts) == 1 and len(request.claims) > 1:
        contexts = contexts * len(request.claims)

    with _inference_lock:
        unique_contexts = set(contexts)
        use_kv = (
            KV_CACHE_ENABLED
            and len(unique_contexts) == 1
            and len(request.claims) > 1
            and request.modality in ("video", "audio", "av")
        )

        if use_kv:
            context = contexts[0]
            try:
                scores = _infer_batch_cached(request.claims, context, request.modality)
            except Exception as e:
                logger.warning("Batch cached inference failed: %s. Falling back to per-claim.", e, exc_info=True)
                scores = [_infer_single(c, ctx, request.modality) for c, ctx in zip(request.claims, contexts)]
        else:
            scores = []
            for claim, context in zip(request.claims, contexts):
                scores.append(_infer_single(claim, context, request.modality))

    return ScoreResponse(scores=scores)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "kv_cache_enabled": KV_CACHE_ENABLED,
        "kv_cache_entries": len(_kv_prefix_cache),
        "media_cache_dir": str(MEDIA_CACHE_DIR),
    }
