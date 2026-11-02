"""Shared utilities for the evaluation driver scripts.

Consolidates model-config resolution, argparse setup, dedup reporting,
and output writing that was previously duplicated across driver scripts.
"""

import argparse
import hashlib
import logging
import os
import json
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple, Union

logger = logging.getLogger(__name__)


# Source identifiers in WikiVideo and MAGMaR occur as bare dataset IDs,
# filenames, submitter-local paths, and YouTube URLs.  Keep this list explicit:
# stripping an arbitrary suffix (or repeatedly stripping suffixes) can silently
# turn an unknown citation into a different, valid source.
MEDIA_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"})


class SourceIdResolutionError(ValueError):
    """Raised when a source alias or evaluator-local media path is ambiguous."""


def _youtube_source_id(value: str) -> Optional[str]:
    """Extract an ID from the YouTube forms present in the public datasets."""
    candidate = value.strip()
    lowered = candidate.lower()

    if lowered.startswith("watch?"):
        values = parse_qs(candidate.partition("?")[2]).get("v", [])
        if values and values[0].strip():
            return values[0].strip()
        raise SourceIdResolutionError(f"Invalid YouTube watch source ID: {value!r}")

    # urlsplit treats a URL without a scheme as a path.  Add a scheme only for
    # recognizable YouTube host forms; ordinary dataset IDs remain untouched.
    url_candidate = candidate
    if lowered.startswith(("youtube.com/", "www.youtube.com/", "youtu.be/", "www.youtu.be/")):
        url_candidate = "https://" + candidate
    parsed = urlsplit(url_candidate)
    hostname = (parsed.hostname or "").lower()
    if hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parsed.path.rstrip("/") == "/watch":
            values = parse_qs(parsed.query).get("v", [])
            if values and values[0].strip():
                return values[0].strip()
            raise SourceIdResolutionError(f"Invalid YouTube watch source ID: {value!r}")
    if hostname in {"youtu.be", "www.youtu.be"}:
        video_id = unquote(parsed.path).strip("/").split("/", 1)[0]
        if video_id:
            return video_id
        raise SourceIdResolutionError(f"Invalid youtu.be source ID: {value!r}")
    return None


def _canonical_source_syntax(value: str) -> str:
    """Return a path-independent, case-preserving source identifier.

    This is deliberately syntactic: explicit dataset aliases are applied by
    :class:`SourceIdResolver`, never guessed here.  Exactly one recognized
    media suffix is removed, so ``video_0.mp4`` remains ``video_0``.
    """
    if not isinstance(value, str):
        raise SourceIdResolutionError(
            f"Source identifiers must be strings, got {type(value).__name__}."
        )
    source = value.strip()
    if not source:
        raise SourceIdResolutionError("Source identifiers cannot be empty.")

    youtube_id = _youtube_source_id(source)
    if youtube_id is not None:
        return youtube_id

    parsed = urlsplit(source)
    is_file_uri = parsed.scheme.lower() == "file"
    is_remote_uri = parsed.scheme.lower() in {"http", "https"}
    if is_file_uri or is_remote_uri:
        source = unquote(parsed.path)

    # Normalize Windows paths on every platform.  Query strings and fragments
    # are removed only for a recognizable media filename; otherwise they may
    # be a meaningful part of a non-path dataset identifier.
    source = source.replace("\\", "/")
    path_before_query = source.split("?", 1)[0].split("#", 1)[0]
    query_suffix = Path(path_before_query.rsplit("/", 1)[-1]).suffix.lower()
    if is_file_uri or is_remote_uri or query_suffix in MEDIA_EXTENSIONS:
        source = path_before_query

    source = source.rstrip("/")
    basename = source.rsplit("/", 1)[-1]
    if not basename or basename in {".", ".."}:
        raise SourceIdResolutionError(f"Could not derive a source ID from {value!r}.")

    suffix = Path(basename).suffix
    if suffix.lower() in MEDIA_EXTENSIONS:
        basename = basename[:-len(suffix)]
    if not basename:
        raise SourceIdResolutionError(f"Could not derive a source ID from {value!r}.")
    return basename


class SourceIdResolver:
    """Canonicalize dataset source IDs and resolve evaluator-local media.

    ``reference_ids`` defines the known source namespace.  Path aliases are
    reduced to their basename/stem only when that is unambiguous.  Unknown
    submitted IDs are retained in canonical syntactic form so core CiteF1 can
    score them as unavailable rather than aborting an entire evaluation.

    ``aliases`` is an explicit alias-to-canonical mapping for verified dataset
    corrections.  It is intentionally the only mechanism that can map two
    different bare identifiers (for example a documented legacy ID).
    """

    def __init__(
        self,
        reference_ids: Iterable[str],
        *,
        video_dir: Optional[Union[str, os.PathLike]] = None,
        aliases: Optional[Mapping[str, str]] = None,
    ) -> None:
        if isinstance(reference_ids, (str, bytes)):
            raise SourceIdResolutionError(
                "reference_ids must be an iterable of source identifiers, not a string."
            )

        registrations: Dict[str, List[str]] = {}
        canonical_order: List[str] = []
        for raw_source in reference_ids:
            canonical = _canonical_source_syntax(raw_source)
            raw_clean = raw_source.strip()
            raw_forms = registrations.setdefault(canonical, [])
            if raw_clean not in raw_forms:
                raw_forms.append(raw_clean)
            if canonical not in canonical_order:
                canonical_order.append(canonical)

        # Two path-qualified references with the same stem are not safely
        # interchangeable.  A bare canonical registration, when present,
        # explicitly identifies the other spelling(s) as aliases of that ID.
        for canonical, raw_forms in registrations.items():
            if len(raw_forms) <= 1:
                continue
            if canonical not in raw_forms:
                joined = ", ".join(repr(form) for form in raw_forms)
                raise SourceIdResolutionError(
                    f"ambiguous source basename/stem {canonical!r}: {joined}"
                )

        self.canonical_ids = tuple(canonical_order)
        self._known_ids = set(canonical_order)
        self.video_dir = Path(video_dir) if video_dir is not None else None
        self.aliases: Dict[str, str] = {}

        for raw_alias, raw_target in (aliases or {}).items():
            alias = _canonical_source_syntax(raw_alias)
            target = _canonical_source_syntax(raw_target)
            if target not in self._known_ids:
                raise SourceIdResolutionError(
                    f"Explicit source alias {raw_alias!r} targets unknown canonical "
                    f"source {raw_target!r} ({target!r})."
                )
            if alias in self._known_ids and alias != target:
                raise SourceIdResolutionError(
                    f"Explicit source alias {raw_alias!r} conflicts with registered "
                    f"canonical source {alias!r}."
                )
            existing = self.aliases.get(alias)
            if existing is not None and existing != target:
                raise SourceIdResolutionError(
                    f"ambiguous explicit source alias {alias!r}: "
                    f"targets both {existing!r} and {target!r}."
                )
            self.aliases[alias] = target

        self._media_index: Optional[Dict[str, str]] = None

    def canonicalize(self, source: str) -> str:
        """Return the stable dataset ID for any supported citation spelling."""
        canonical = _canonical_source_syntax(source)
        return self.aliases.get(canonical, canonical)

    def normalize_citations(self, citations: Sequence[str]) -> List[str]:
        """Canonicalize and ordered-deduplicate a citation sequence."""
        if isinstance(citations, str):
            citations = [citations]
        if not isinstance(citations, Sequence):
            raise SourceIdResolutionError("Citations must be a sequence of source IDs.")
        normalized: List[str] = []
        for citation in citations:
            canonical = self.canonicalize(citation)
            if canonical not in normalized:
                normalized.append(canonical)
        return normalized

    def _build_media_index(self) -> Dict[str, str]:
        if self.video_dir is None:
            raise SourceIdResolutionError(
                "A video_dir is required to resolve collection media paths."
            )
        root = self.video_dir.resolve()
        if not root.is_dir():
            raise SourceIdResolutionError(
                f"Collection media directory does not exist or is not a directory: {root}"
            )

        candidates: Dict[str, List[str]] = {}
        for path in sorted(self.video_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in MEDIA_EXTENSIONS:
                continue
            resolved = path.resolve()
            try:
                relative = resolved.relative_to(root)
            except ValueError:
                # Never follow a media symlink outside the evaluator-controlled
                # collection root merely because a submission names it.
                continue
            canonical = self.canonicalize(relative.as_posix())
            paths = candidates.setdefault(canonical, [])
            resolved_text = str(resolved)
            if resolved_text not in paths:
                paths.append(resolved_text)

        ambiguous = {
            source: paths for source, paths in candidates.items() if len(paths) > 1
        }
        if ambiguous:
            details = "; ".join(
                f"{source!r}: {paths}" for source, paths in sorted(ambiguous.items())
            )
            raise SourceIdResolutionError(
                f"ambiguous collection media paths after source-ID normalization: {details}"
            )
        return {source: paths[0] for source, paths in candidates.items()}

    def media_path(self, source: str) -> str:
        """Return the unique existing media path beneath ``video_dir``.

        The supplied value is used only as an identifier.  Absolute and
        ``file://`` submission paths are never trusted as evaluator paths.
        """
        canonical = self.canonicalize(source)
        if self._media_index is None:
            self._media_index = self._build_media_index()
        path = self._media_index.get(canonical)
        if path is None:
            raise SourceIdResolutionError(
                f"No collection media file found for source {source!r} "
                f"(canonical ID {canonical!r}) beneath {self.video_dir}."
            )
        return path

    def media_paths(self) -> Dict[str, str]:
        """Return a copy of the canonical-ID to local-media index.

        This includes valid collection files outside a topic's authored
        reference-support map, allowing Cite Collection precision to evaluate
        any actually cited local source while keeping reference matching
        source-local.
        """
        if self._media_index is None:
            self._media_index = self._build_media_index()
        return dict(self._media_index)


def _reference_collection_ids(reference_instance: Mapping[str, Any]) -> List[str]:
    """Read the authoritative task collection IDs from a reference entry."""
    raw_videos = reference_instance.get("videos")
    if isinstance(raw_videos, Mapping):
        raw_ids = list(raw_videos.keys())
    elif isinstance(raw_videos, Sequence) and not isinstance(raw_videos, (str, bytes)):
        raw_ids = list(raw_videos)
    else:
        raise SourceIdResolutionError(
            "Reference entry 'videos' must be a list of source IDs or a mapping "
            "keyed by source ID."
        )
    for source in raw_ids:
        if not isinstance(source, str) or not source.strip():
            raise SourceIdResolutionError(
                "Reference collection source IDs must be nonempty strings."
            )
    return raw_ids


def _reference_support_ids(reference_instance: Mapping[str, Any]) -> List[str]:
    """Read source IDs used by the entry's claim-support annotations."""
    raw_mapping = reference_instance.get("claims_to_supporting_videos")
    if not isinstance(raw_mapping, Mapping):
        raise SourceIdResolutionError(
            "Reference entry 'claims_to_supporting_videos' must be a mapping."
        )
    raw_ids: List[str] = []
    for claim, metadata in raw_mapping.items():
        if not isinstance(claim, str):
            raise SourceIdResolutionError("Reference claim keys must be strings.")
        if not isinstance(metadata, Mapping):
            raise SourceIdResolutionError(
                f"Reference support metadata for claim {claim!r} must be a mapping."
            )
        sources = metadata.get("supporting_videos", [])
        if not isinstance(sources, Sequence) or isinstance(sources, (str, bytes)):
            raise SourceIdResolutionError(
                f"supporting_videos for claim {claim!r} must be a list of source IDs."
            )
        raw_ids.extend(sources)
    return raw_ids


def build_task_source_resolver(
    reference_data: Mapping[str, Mapping[str, Any]],
    *,
    video_dir: Optional[Union[str, os.PathLike]] = None,
    aliases: Optional[Mapping[str, str]] = None,
) -> SourceIdResolver:
    """Build one collision-checked resolver for a WikiVideo/MAGMaR run."""
    raw_ids: List[str] = []
    for instance_id, reference_instance in reference_data.items():
        if not isinstance(reference_instance, Mapping):
            raise SourceIdResolutionError(
                f"Reference entry {instance_id!r} must be a mapping."
            )
        raw_ids.extend(_reference_collection_ids(reference_instance))
        raw_ids.extend(_reference_support_ids(reference_instance))
    return SourceIdResolver(raw_ids, video_dir=video_dir, aliases=aliases)


def prepare_reference_source_mappings(
    reference_instance: Mapping[str, Any],
    resolver: SourceIdResolver,
    *,
    instance_id: str,
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], List[str]]:
    """Canonicalize one task reference and enforce support-pool consistency.

    Returns ``(claim_to_sources, source_to_claims, collection_ids)``. Claims
    without an attesting source retain the task's established behavior and are
    omitted from the supported-reference evaluation set.
    """
    collection_ids = resolver.normalize_citations(
        _reference_collection_ids(reference_instance)
    )
    collection_set = set(collection_ids)
    raw_mapping = reference_instance["claims_to_supporting_videos"]
    claim_to_sources: Dict[str, List[str]] = {}
    source_to_claims: Dict[str, List[str]] = {}
    out_of_pool: Set[str] = set()

    for claim, metadata in raw_mapping.items():
        sources = resolver.normalize_citations(metadata.get("supporting_videos", []))
        if not sources:
            continue
        claim_to_sources[claim] = sources
        for source in sources:
            if source not in collection_set:
                out_of_pool.add(source)
            claims = source_to_claims.setdefault(source, [])
            if claim not in claims:
                claims.append(claim)

    if out_of_pool:
        title = reference_instance.get("title")
        label = f"{instance_id!r}" + (f" ({title})" if title else "")
        examples = ", ".join(repr(source) for source in sorted(out_of_pool)[:10])
        remainder = len(out_of_pool) - min(len(out_of_pool), 10)
        suffix = f" (and {remainder} more)" if remainder else ""
        raise SourceIdResolutionError(
            f"Reference entry {label} has {len(out_of_pool)} supporting source "
            f"ID(s) outside its authoritative 'videos' collection: "
            f"{examples}{suffix}. The reference annotations and collection "
            "must come from the same dataset version."
        )

    return claim_to_sources, source_to_claims, collection_ids


def _nonnegative_int(value: str) -> int:
    """Argparse type for integer settings that cannot be negative."""
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _source_id_alias_mapping(value: Any) -> Dict[str, str]:
    """Parse and validate an explicit alias-to-canonical source-ID mapping."""
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(
                "must be a JSON object mapping source aliases to canonical IDs"
            ) from exc
    if not isinstance(value, Mapping):
        raise argparse.ArgumentTypeError(
            "must be a JSON object mapping source aliases to canonical IDs"
        )
    aliases: Dict[str, str] = {}
    for raw_alias, raw_target in value.items():
        if not isinstance(raw_alias, str) or not raw_alias.strip():
            raise argparse.ArgumentTypeError(
                "source alias keys must be nonempty strings"
            )
        if not isinstance(raw_target, str) or not raw_target.strip():
            raise argparse.ArgumentTypeError(
                "source alias targets must be nonempty strings"
            )
        aliases[raw_alias] = raw_target
    return aliases


def _verdict_token_id_mapping(value: Any) -> Optional[Dict[str, int]]:
    """Parse an exact ``yes``/``no`` tokenizer-ID mapping.

    Remote vLLM deployments do not always expose ``/tokenize`` through their
    OpenAI-compatible proxy.  Callers may therefore supply IDs obtained from
    the *same model tokenizer*.  Keep this deliberately strict: accepting a
    misspelled label, boolean-as-integer, duplicate ID, or negative ID would
    silently compare the wrong first-token probabilities.
    """
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(
                'must be a JSON object with exactly integer "yes" and "no" IDs'
            ) from exc
    if not isinstance(value, Mapping):
        raise argparse.ArgumentTypeError(
            'must be a JSON object with exactly integer "yes" and "no" IDs'
        )
    if set(value) != {"yes", "no"}:
        raise argparse.ArgumentTypeError(
            'must contain exactly the keys "yes" and "no"'
        )
    token_ids: Dict[str, int] = {}
    for label in ("yes", "no"):
        token_id = value[label]
        if (
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            or token_id < 0
        ):
            raise argparse.ArgumentTypeError(
                f'"{label}" token ID must be a nonnegative integer'
            )
        token_ids[label] = token_id
    if token_ids["yes"] == token_ids["no"]:
        raise argparse.ArgumentTypeError(
            '"yes" and "no" token IDs must be distinct'
        )
    return token_ids


def resolve_verdict_token_ids(
    args: argparse.Namespace,
) -> Optional[Dict[str, int]]:
    """Return a validated copy of optional explicit binary-label token IDs."""
    value = getattr(args, "verdict_token_ids", None)
    try:
        resolved = _verdict_token_id_mapping(value)
    except argparse.ArgumentTypeError as exc:
        raise ValueError(f"Invalid verdict_token_ids: {exc}") from exc
    return dict(resolved) if resolved is not None else None


def resolve_verdict_method(args: argparse.Namespace) -> str:
    """Resolve the public verdict setting to a concrete scorer method.

    CLUE already exposes its own calibrated/native verdict, while the prompt
    scorers use strict yes/no generation unless the caller explicitly selects
    logits.
    """
    requested = getattr(args, "verdict_method", "auto") or "auto"
    if requested not in {"auto", "generated_token", "logits"}:
        raise ValueError(f"Unsupported verdict method: {requested}")
    if requested != "auto":
        return requested
    model_name = str(getattr(args, "model_name", "")).lower()
    if model_name in {"clue", "clue_api"}:
        return "native"
    return "generated_token"


def resolve_verdict_logits_mode(args: argparse.Namespace) -> str:
    """Resolve the binary-only logprob extraction strategy."""
    requested = getattr(args, "verdict_logits_mode", "forced_pair")
    requested = requested or "forced_pair"
    if requested not in {"forced_pair", "top_logprobs"}:
        raise ValueError(f"Unsupported verdict logits mode: {requested}")
    return requested


def verdict_output_flags(args: argparse.Namespace) -> Dict[str, Any]:
    """Return resolved verdict settings for config and output provenance."""
    flags: Dict[str, Any] = {
        "verdict_method": resolve_verdict_method(args),
        "verdict_max_retries": getattr(args, "verdict_max_retries", 2),
        "verdict_logits_mode": resolve_verdict_logits_mode(args),
    }
    token_ids = resolve_verdict_token_ids(args)
    if token_ids is not None:
        # A compact stable tag distinguishes runs without embedding a Python
        # dict (including braces, spaces, and ordering) in every filename.
        flags["verdict_token_ids"] = (
            f"yes{token_ids['yes']}-no{token_ids['no']}"
        )
    return flags


_VIDEO_VERIFICATION_POLICIES = {"default", "strict_visual"}


def resolve_video_stream_policy(args: argparse.Namespace) -> str:
    """Resolve how a video container is isolated before judge inference."""
    from mirage.data_loader import validate_video_stream_policy

    return validate_video_stream_policy(
        getattr(args, "video_stream_policy", "container") or "container"
    )


def resolve_video_verification_policy(args: argparse.Namespace) -> str:
    """Resolve the binary visual-evidence prompt policy."""
    policy = (
        getattr(args, "video_verification_policy", "default") or "default"
    )
    if policy not in _VIDEO_VERIFICATION_POLICIES:
        raise ValueError(
            "video_verification_policy must be one of: default, strict_visual"
        )
    return policy


def video_policy_output_flags(args: argparse.Namespace) -> Dict[str, str]:
    """Return non-default video policy settings for output provenance."""
    flags: Dict[str, str] = {}
    stream_policy = resolve_video_stream_policy(args)
    verification_policy = resolve_video_verification_policy(args)
    if stream_policy != "container":
        flags["video_stream_policy"] = stream_policy
    if verification_policy != "default":
        flags["video_verification_policy"] = verification_policy
    return flags


def resolve_model_config(
    args: argparse.Namespace,
) -> Tuple[str, str, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Map ``args.model_name`` to verifier strings and optional config dicts.

    Returns ``(text_verifier, video_verifier, api_config, unli_config)``.
    """
    # Keep verdict behavior available to every scorer constructor, including
    # local backends. Backend-specific fields are layered onto this base.
    api_config: Dict[str, Any] = {
        "verdict_method": resolve_verdict_method(args),
        "verdict_max_retries": getattr(args, "verdict_max_retries", 2),
        "verdict_logits_mode": resolve_verdict_logits_mode(args),
        "video_stream_policy": resolve_video_stream_policy(args),
        "video_preparation_cache_dir": getattr(
            args, "video_preparation_cache_dir", None
        ),
        "video_ffmpeg_binary": getattr(args, "video_ffmpeg_binary", "ffmpeg"),
        "video_ffprobe_binary": getattr(args, "video_ffprobe_binary", "ffprobe"),
        "video_preparation_timeout": getattr(
            args, "video_preparation_timeout", 600
        ),
        "api_timeout": getattr(args, "api_timeout", None),
    }
    verdict_token_ids = resolve_verdict_token_ids(args)
    if verdict_token_ids is not None:
        # Scorers receive the structured mapping; output flags use a compact
        # string representation solely for provenance and filenames.
        api_config["verdict_token_ids"] = verdict_token_ids
    unli_config: Optional[Dict[str, Any]] = None
    name = args.model_name
    if (
        getattr(args, "eval_type", None) == "collection"
        and resolve_video_verification_policy(args) == "strict_visual"
        and str(name).lower() in {"clue", "clue_api"}
    ):
        raise ValueError(
            "video_verification_policy='strict_visual' requires a prompt-based "
            "video scorer; CLUE's native claim/media interface cannot consume "
            "the strict visual-evidence prompt"
        )

    if name == "qwen_72b":
        text_verifier = "Qwen/Qwen2.5-72B-Instruct"
        video_verifier = "Qwen/Qwen2.5-VL-72B-Instruct"
    elif name == "qwen_7b":
        text_verifier = "Qwen/Qwen2.5-7B-Instruct"
        video_verifier = "Qwen/Qwen2.5-VL-7B-Instruct"
    elif name == "qwen_3_5":
        text_verifier = "Qwen/Qwen3.5-9B"
        video_verifier = "Qwen/Qwen3.5-9B"
    elif name.lower() == "clue":
        text_verifier = video_verifier = "CLUE"
        unli_config = {
            "model_path": args.model_path,
            "lora_path": args.lora_path,
            "verdict_method": resolve_verdict_method(args),
            "verdict_max_retries": getattr(args, "verdict_max_retries", 2),
        }
    elif name.lower() == "clue_api":
        text_verifier = video_verifier = "CLUE_API"
        api_config.update({"api_base": args.api_base})
        collection_mod = getattr(args, "collection_modality", None)
        if collection_mod and collection_mod != "all":
            api_config["collection_modality"] = collection_mod
    elif name.lower() == "qwen3_omni":
        text_verifier = video_verifier = "API"
        api_config.update({
            "api_base": args.api_base,
            "api_model": getattr(args, "api_model", None) or "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            "api_key": args.api_key,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "enable_thinking": args.enable_thinking,
            "fps": args.fps,
            "text_only_output": True,
            "supports_audio": True,
            "stream": getattr(args, "stream", False),
        })
    elif name.lower() == "api":
        text_verifier = video_verifier = "API"
        api_config.update({
            "api_base": args.api_base,
            "api_model": args.api_model,
            "api_key": args.api_key,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "enable_thinking": args.enable_thinking,
            "fps": args.fps,
            "stream": getattr(args, "stream", False),
        })
    else:
        text_verifier = "Qwen/Qwen2.5-3B-Instruct"
        video_verifier = "Qwen/Qwen2.5-VL-3B-Instruct"

    return text_verifier, video_verifier, api_config, unli_config


def load_config(path: str) -> dict:
    """Load a JSON eval config and return it as a flat dict of CLI-style keys."""
    with open(path) as f:
        return json.load(f)


# Verification prompts a config may replace.  Each driver maps these onto the
# prompts it already threads into its scoring calls, so a prompt sweep does not
# require editing mirage/prompts.py or the driver.
PROMPT_ROLES = (
    "precision_system",
    "precision_user",
    "recall_system",
    "recall_user",
)
# User prompts substitute by sentinel, not str.format; see
# mirage/scoring_functions.py.  A replacement must keep every sentinel the
# prompt it replaces used, or the claim/evidence would silently never be
# inserted and every verdict would be made on an empty prompt.
PROMPT_SENTINELS = (
    "[PUT_CONTEXT_HERE]",
    "[PUT_CLAIM_HERE]",
    "[PUT_VERIFICATION_CONTEXT_HERE]",
)


def resolve_prompt_overrides(args: argparse.Namespace) -> dict:
    """Validate `prompts` config/CLI overrides into role -> text with provenance.

    Accepts either literal text or ``{"path": ...}`` per role. The resolved text
    and its SHA-256 are retained so a sweep result records the exact prompt.
    """
    raw = getattr(args, "prompts", None)
    if raw is None or raw == "":
        args.prompt_overrides = {}
        return args.prompt_overrides
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--prompts must be a JSON object: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("--prompts must be a JSON object mapping role to prompt")

    resolved: dict = {}
    for role, value in raw.items():
        if role not in PROMPT_ROLES:
            raise ValueError(
                f"unknown prompt role {role!r}; expected one of: "
                + ", ".join(PROMPT_ROLES)
            )
        origin = None
        if isinstance(value, dict):
            path = value.get("path")
            if not path or set(value) - {"path"}:
                raise ValueError(
                    f"prompt role {role!r} must be text or {{'path': ...}}"
                )
            try:
                text = Path(path).read_text(encoding="utf-8")
            except OSError as exc:
                raise ValueError(
                    f"could not read prompt for role {role!r}: {exc}"
                ) from exc
            origin = str(Path(path).resolve())
        elif isinstance(value, str):
            text = value
        else:
            raise ValueError(f"prompt role {role!r} must be a string or object")
        text = text.strip("\n")
        if not text.strip():
            raise ValueError(f"prompt role {role!r} is empty")
        resolved[role] = {
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "origin": origin,
        }
    args.prompt_overrides = resolved
    return resolved


def override_prompt(
    overrides: Mapping[str, Any] | None, role: str, default_text: str
) -> str:
    """Return the override for ``role``, or ``default_text`` when unset.

    A replacement user prompt must retain every sentinel its default used, so a
    prompt that would drop the claim or the evidence is rejected up front rather
    than producing confidently empty verdicts.
    """
    if role not in PROMPT_ROLES:
        raise ValueError(f"unknown prompt role: {role!r}")
    if not overrides or role not in overrides:
        return default_text
    text = overrides[role]["text"]
    required = [s for s in PROMPT_SENTINELS if s in default_text]
    missing = [s for s in required if s not in text]
    if missing:
        raise ValueError(
            f"prompt override {role!r} is missing required sentinel(s) "
            + ", ".join(missing)
        )
    return text


def parse_args_with_config(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Parse CLI args with optional --config file support.

    Does a two-pass parse: first extracts --config to load defaults,
    then reparses so CLI args override config values. Config values
    satisfy ``required=True`` and are validated against ``choices``.
    """
    # Temporarily suppress required checks so the first pass can succeed
    # even when required args are only provided via config.
    required_actions = []
    for action in parser._actions:
        if action.required:
            required_actions.append(action)
            action.required = False

    preliminary, _ = parser.parse_known_args()

    # Restore required flags — config loading may clear some of them below.
    for action in required_actions:
        action.required = True

    raw_config = {}
    if getattr(preliminary, "config", None):
        config = load_config(preliminary.config)
        raw_config = config
        dest_to_action = {a.dest: a for a in parser._actions}
        valid_config = {}
        nested_keys = set()
        unknown_keys = []
        # Keys renamed 2026-09-28: *_verification_strategy -> *_verification_context,
        # to match *_claim_context and the <verification_context> prompt slot.
        # Accept the old spelling rather than letting it fall through to
        # unknown_keys, where it would be warned about and then ignored,
        # silently reverting the run to the full_text default.
        renamed = {
            "verification_strategy": "verification_context",
            "precision_verification_strategy": "precision_verification_context",
            "recall_verification_strategy": "recall_verification_context",
        }
        for stale, current in renamed.items():
            if stale in config and current not in config:
                config[current] = config.pop(stale)
                logger.warning(
                    "config key '%s' is deprecated; use '%s'", stale, current
                )
        for k, v in config.items():
            if k in dest_to_action:
                valid_config[k] = v
            elif isinstance(v, dict):
                nested_keys.add(k)
            else:
                unknown_keys.append(k)
        if unknown_keys:
            logger.warning("Config keys not recognized (ignored): %s", ", ".join(unknown_keys))
        for k, v in valid_config.items():
            action = dest_to_action[k]
            if action.choices is not None and v not in action.choices:
                parser.error(f"config key '{k}' has invalid value '{v}' (choices: {action.choices})")
            if action.required:
                action.required = False
        parser.set_defaults(**valid_config)
    args = parser.parse_args()
    retries = getattr(args, "verdict_max_retries", 2)
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        parser.error("--verdict_max_retries must be a nonnegative integer")
    try:
        args.source_id_aliases = _source_id_alias_mapping(
            getattr(args, "source_id_aliases", None)
        )
    except argparse.ArgumentTypeError as exc:
        parser.error(f"--source_id_aliases {exc}")
    try:
        args.verdict_token_ids = _verdict_token_id_mapping(
            getattr(args, "verdict_token_ids", None)
        )
    except argparse.ArgumentTypeError as exc:
        parser.error(f"--verdict_token_ids {exc}")
    preparation_timeout = getattr(args, "video_preparation_timeout", 600)
    if (
        isinstance(preparation_timeout, bool)
        or not isinstance(preparation_timeout, int)
        or preparation_timeout <= 0
    ):
        parser.error("--video_preparation_timeout must be a positive integer")
    try:
        resolve_video_stream_policy(args)
        resolve_video_verification_policy(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        resolve_prompt_overrides(args)
    except ValueError as exc:
        parser.error(f"--prompts {exc}")
    args._raw_config = raw_config
    return args


def add_common_args(parser: argparse.ArgumentParser, model_name_default: str = "qwen_7b") -> None:
    """Add CLI arguments shared by all evaluation drivers."""
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a JSON config file. Keys match CLI arg names (without --). "
             "CLI args override config values.",
    )
    parser.add_argument(
        "--eval_type",
        choices=["reference", "collection"],
        default="reference",
        help="Reference evaluates against the reference text. "
             "Collection evaluates against the video collection.",
    )
    parser.add_argument("--model_name", type=str, default=model_name_default)
    parser.add_argument(
        "--prompts",
        default=None,
        help="JSON object mapping prompt role to replacement text or "
             '{"path": ...}. Roles: ' + ", ".join(PROMPT_ROLES) + ". Usually "
             "supplied as a config section; a replacement user prompt must keep "
             "the sentinels its default used.",
    )
    parser.add_argument(
        "--verdict_method",
        choices=["auto", "generated_token", "logits"],
        default="auto",
        help="How binary support verdicts are obtained. 'auto' uses CLUE's "
             "native score for clue/clue_api and strict yes/no generation for "
             "other backends. 'logits' requires a compatible local or "
             "API-backed vLLM scorer.",
    )
    parser.add_argument(
        "--verdict_max_retries",
        type=_nonnegative_int,
        default=2,
        help="Retries after a malformed generated yes/no verdict (default: 2).",
    )
    parser.add_argument(
        "--verdict_logits_mode",
        choices=["forced_pair", "top_logprobs"],
        default="forced_pair",
        help="How logits verdicts obtain yes/no logprobs. 'forced_pair' uses "
             "two separately forced raw-logprob requests; 'top_logprobs' uses "
             "one deterministic request and fails unless both exact lowercase "
             "labels appear in the returned top 20 candidates.",
    )
    parser.add_argument(
        "--verdict_token_ids",
        type=_verdict_token_id_mapping,
        default=None,
        metavar="JSON",
        help='Optional tokenizer-specific JSON mapping such as '
             '\'{"yes": 9405, "no": 2083}\'. In API logits mode this '
             "bypasses remote /tokenize discovery; the IDs must come from "
             "the exact tokenizer served by the endpoint.",
    )
    parser.add_argument("--model_path", type=str, default=None, help="Path to the model for CLUE")
    parser.add_argument("--lora_path", type=str, default=None, help="Path to the lora for CLUE")
    parser.add_argument("--api_base", type=str, default="http://localhost:8000/v1",
                        help="Base URL of the remote vLLM server (used when --model_name api)")
    parser.add_argument("--api_model", type=str, default=None,
                        help="Model ID on the remote server (used when --model_name api)")
    parser.add_argument(
        "--api_timeout", type=float, default=None,
        help="Per-request timeout in seconds for the API scorer. Default None "
             "keeps the OpenAI SDK's own default; raise it when long video "
             "prefills time out during collection evaluation.")
    parser.add_argument("--api_key", type=str, default="dummy",
                        help="API key for the remote server (used when --model_name api)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (used when --model_name api)")
    parser.add_argument("--max_tokens", type=int, default=10,
                        help="Max tokens to generate (used when --model_name api)")
    parser.add_argument("--enable_thinking", action="store_true", default=False,
                        help="Enable chain-of-thought thinking mode (used when --model_name api)")
    parser.add_argument("--fps", type=float, default=1.0,
                        help="Frames per second for video sampling (used when --model_name api)")
    parser.add_argument(
        "--video_stream_policy",
        choices=["container", "visual_only"],
        default="container",
        help=(
            "Media-container policy for video evidence. 'container' passes the "
            "original file for compatibility. 'visual_only' creates and probes "
            "a content-addressed one-video-stream MP4 with audio, subtitle, data, "
            "attachment, metadata, and hidden H.264/HEVC caption units removed; "
            "preparation errors fail closed."
        ),
    )
    parser.add_argument(
        "--video_verification_policy",
        choices=["default", "strict_visual"],
        default="default",
        help=(
            "Binary prompt policy for collection video support. "
            "'strict_visual' permits only visible sampled frames and rendered "
            "on-screen text as evidence and requires every material claim element."
        ),
    )
    parser.add_argument(
        "--video_preparation_cache_dir",
        default=None,
        help=(
            "Cache directory for visual-only MP4s and provenance sidecars. "
            "Defaults to a per-user directory under the system temporary directory."
        ),
    )
    parser.add_argument(
        "--video_ffmpeg_binary",
        default="ffmpeg",
        help="ffmpeg executable used by video_stream_policy=visual_only.",
    )
    parser.add_argument(
        "--video_ffprobe_binary",
        default="ffprobe",
        help="ffprobe executable used by video_stream_policy=visual_only.",
    )
    parser.add_argument(
        "--video_preparation_timeout",
        type=int,
        default=600,
        help="Timeout in seconds for each visual-only ffmpeg/ffprobe command.",
    )
    parser.add_argument("--stream", action="store_true", default=False,
                        help="Use streaming mode for API calls (required by some proxy endpoints)")
    parser.add_argument("--dump_claim_verdicts", action="store_true", default=False,
                        help="Write per-claim verification verdicts to a separate JSON file")
    parser.add_argument(
        "--dump_decompositions", action="store_true", default=False,
        help="Write a sentence-level claim decomposition/decontextualization "
             "audit to a separate *_decomp_report.json file",
    )
    parser.add_argument(
        "--collection_modality",
        choices=["video", "audio", "av", "all"],
        default=None,
        help="Override the modality used for collection scoring (e.g. 'audio' to "
             "verify claims against the audio track instead of video frames). "
             "'all' runs video, audio, and av sequentially in one invocation. "
             "Only affects CLUE_API scorer.",
    )
    parser.add_argument(
        "--precision_only", action="store_true", default=False,
        help="Skip recall computation (collection eval only). Recall is copied "
             "from the reference score file (--ref_scores) so the output still has P/R/F1.",
    )
    parser.add_argument(
        "--ref_scores", type=str, default=None,
        help="Path to reference score JSON (used with --precision_only to copy recall values).",
    )
    parser.add_argument(
        "--claim_context",
        choices=["full", "sentence", "none", "decontextualize"],
        default="none",
        help="How much context accompanies each claim during verification. "
             '"none" (default) omits claim context entirely. '
             '"full" passes the entire source text. '
             '"sentence" passes only the source sentence the claim came from. '
             '"decontextualize" resolves coreferences during decomposition '
             "(implies --decompose_claims) and then verifies without context.",
    )
    parser.add_argument(
        "--decontextualize_reference", dest="decontextualize_reference",
        action="store_true", default=True,
        help="Decontextualize reference claims before recall matching "
             "(default). Turn off when the reference is already authored as "
             "standalone atomic facts.",
    )
    parser.add_argument(
        "--no_decontextualize_reference", dest="decontextualize_reference",
        action="store_false",
        help="Leave reference claims as authored. multivent-raw's reference is "
             "written as standalone facts about the video -- 98.2%% need no "
             "resolution, and the rest are video-deictic (\"This event is "
             "outdoors\"), which text context cannot resolve anyway.",
    )
    parser.add_argument(
        "--precision_claim_context",
        choices=["full", "sentence", "none", "decontextualize"],
        default=None,
        help="Override --claim_context for the precision direction only.",
    )
    parser.add_argument(
        "--recall_claim_context",
        choices=["full", "sentence", "none", "decontextualize"],
        default=None,
        help="Override --claim_context for the recall direction only.",
    )
    parser.add_argument(
        "--verification_context", "--verification_strategy",
        choices=["full_text", "paired", "claim_window", "sentence_window"],
        default="full_text",
        help="How to structure the verification context when it exceeds model "
             "limits. 'full_text' (default) passes the entire reference/prediction "
             "text. 'paired' verifies claim-to-claim (supported if ANY single "
             "claim matches). 'claim_window' groups claims into windows of "
             "--window_size and checks each. 'sentence_window' groups sentences "
             "into windows of --window_size.",
    )
    parser.add_argument(
        "--precision_verification_context", "--precision_verification_strategy",
        choices=["full_text", "paired", "claim_window", "sentence_window"],
        default=None,
        help="Override --verification_context for the precision direction only.",
    )
    parser.add_argument(
        "--recall_verification_context", "--recall_verification_strategy",
        choices=["full_text", "paired", "claim_window", "sentence_window"],
        default=None,
        help="Override --verification_context for the recall direction only.",
    )
    parser.add_argument(
        "--window_size", type=int, default=100,
        help="Number of claims or sentences per window for claim_window / "
             "sentence_window verification strategies (default: 100).",
    )
    parser.add_argument(
        "--decompose_claims", action=argparse.BooleanOptionalAction, default=False,
        help="Decompose predicted sentences into atomic claims before scoring. "
             "Uses the Qwen API (--api_base / --api_model). Predictions that "
             'already include a "claims" field per sentence are left as-is. '
             "Use --no-decompose_claims to override a config that enables it.",
    )
    parser.add_argument(
        "--decomposition_cache", type=str, default=None,
        help="Path to a prediction decomposition artifact built by "
             "scripts/build_decomposition_cache.py. Sentences found in "
             "it are not decomposed again, so every metric and eval_type "
             "consumes byte-identical claims.",
    )
    parser.add_argument(
        "--allow_uncached_decompositions", action="store_true", default=False,
        help="With --decomposition_cache, decompose a missing sentence live "
             "instead of failing. Off by default: a partial cache would mean "
             "some claims came from the artifact and some from a fresh call.",
    )
    parser.add_argument(
        "--decomp_concurrency", type=int, default=32,
        help="Parallel API requests for claim decomposition (default: 32).",
    )
    parser.add_argument(
        "--decomp_max_tokens", type=int, default=1024,
        help="Max tokens for decomposition / decontextualization LLM calls (default: 1024).",
    )
    parser.add_argument(
        "--deduplicate_claims",
        choices=["none", "exact", "semantic"],
        default="none",
        help='Deduplication mode for predicted claims. '
             '"none" keeps all claims (default). '
             '"exact" removes claims with identical text. '
             '"semantic" uses the scorer LLM to detect paraphrased duplicates.',
    )
    parser.add_argument(
        "--citation_evidence_mode",
        choices=["independent", "joint"],
        default="independent",
        help="How CiteF1 evaluates multiple citations attached to one sentence. "
             '"independent" (default) verifies each cited source separately and '
             'uses binary OR. "joint" verifies one clearly separated text context '
             "containing all cited sources. Joint raw-media collection evaluation "
             "is not supported; the RAGTIME text-collection driver supports bounded "
             "source-separated joint contexts.",
    )
    parser.add_argument(
        "--source_id_aliases",
        type=_source_id_alias_mapping,
        default=None,
        metavar="JSON",
        help="Explicit JSON object mapping verified submitted/local source IDs "
             "to canonical reference IDs. No fuzzy aliases are inferred.",
    )
    parser.add_argument(
        "--max_claims", type=int, default=None,
        help="Truncate predicted and reference claims to at most N per query (gist mode).",
    )
    parser.add_argument(
        "--query_shard", type=str, default=None,
        help="Score only a deterministic subset of queries, as 'INDEX/COUNT' "
             "(0-based, e.g. '2/4'). A cell is one serial request stream, so a "
             "large cell cannot be parallelised except by splitting its "
             "queries; shards are disjoint and exhaustive and their score "
             "files merge by key. Queries are assigned round-robin over the "
             "sorted id list so every shard gets a mix of large and small "
             "ones. Each shard must write to its own --output_dir, since the "
             "output filename is derived from the config flags and would "
             "otherwise collide.",
    )
    parser.add_argument(
        "--max_precision_claims", type=int, default=None,
        help="Score precision on a random sample of at most N predicted claims per "
             "query, leaving recall on the full prediction. Unlike --max_claims this "
             "touches precision only, so recall stays comparable with unsampled runs. "
             "The sample is seeded by query id, so it is reproducible and identical "
             "across metrics and judges. A gist setting: it trades a little precision "
             "variance for wall-clock.",
    )


COLLECTION_MODALITIES = ["video", "audio", "av"]


def resolve_claim_context_modes(args: argparse.Namespace) -> Tuple[str, str]:
    """Return effective ``(precision, recall)`` claim-context modes.

    Direction-specific values take precedence over the shared value.  ``none``
    is the final fallback so programmatic callers using a partial Namespace get
    the same safe default as the CLI.
    """
    shared = getattr(args, "claim_context", None) or "none"
    precision = getattr(args, "precision_claim_context", None) or shared
    recall = getattr(args, "recall_claim_context", None) or shared
    return precision, recall


def resolve_verification_contexts(args: argparse.Namespace) -> Tuple[str, str]:
    """Return effective ``(precision, recall)`` verification strategies."""
    shared = getattr(args, "verification_context", None) or "full_text"
    precision = getattr(args, "precision_verification_context", None) or shared
    recall = getattr(args, "recall_verification_context", None) or shared
    return precision, recall


def claim_context_output_flags(args: argparse.Namespace) -> Dict[str, str]:
    """Return explicit effective context modes for output provenance."""
    precision, recall = resolve_claim_context_modes(args)
    return {
        "precision_claim_context": precision,
        "recall_claim_context": recall,
    }


def verification_context_output_flags(args: argparse.Namespace) -> Dict[str, Any]:
    """Return non-default effective verification settings for filenames."""
    precision, recall = resolve_verification_contexts(args)
    flags: Dict[str, Any] = {}
    if precision != "full_text":
        flags["precision_verification_context"] = precision
    if recall != "full_text":
        flags["recall_verification_context"] = recall
    if (precision != "full_text" or recall != "full_text"):
        window_size = getattr(args, "window_size", 100)
        if window_size != 100:
            flags["window_size"] = window_size
    return flags


def claim_verification_prompts(
    mode: str,
    video_verification_policy: str = "default",
):
    """Return text/video prompts for the context and visual-evidence policy.

    ``strict_visual`` affects only the video pair.  Text verification retains
    its existing prompts, so enabling the policy cannot alter reference-mode
    judgments or collection recall.
    """
    from mirage.prompts import (
        CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_TEXT_USER_PROMPT,
        CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
        CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
        CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT,
        STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT,
        STRICT_VISUAL_VERIFICATION_USER_PROMPT,
        STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT,
    )

    if video_verification_policy not in _VIDEO_VERIFICATION_POLICIES:
        raise ValueError(
            "video_verification_policy must be one of: default, strict_visual"
        )

    no_context = mode in {"none", "decontextualize"}
    if video_verification_policy == "strict_visual":
        video_system = STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT
        video_user = (
            STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT
            if no_context
            else STRICT_VISUAL_VERIFICATION_USER_PROMPT
        )
    elif no_context:
        video_system = CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT
        video_user = CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT
    else:
        video_system = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT
        video_user = CLAIM_VERIFICATION_VIDEOS_USER_PROMPT

    if no_context:
        return (
            CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
            CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
            video_system,
            video_user,
        )
    return (
        CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_TEXT_USER_PROMPT,
        video_system,
        video_user,
    )


def build_claim_contexts(
    mode: str,
    claims: List[str],
    full_context: str,
    claim_sentences: Optional[List[str]] = None,
) -> Union[str, List[str]]:
    """Materialize the hypothesis context consumed by InfoF1 scoring.

    ``decontextualize`` deliberately has the same *verification* context as
    ``none``; callers are responsible for transforming claims before invoking
    this helper.
    """
    if mode in {"none", "decontextualize"}:
        return ""
    if mode == "full":
        return full_context
    if mode == "sentence":
        if claim_sentences is None:
            raise ValueError("sentence claim context requires one source sentence per claim")
        if len(claim_sentences) != len(claims):
            raise ValueError(
                "sentence claim context must align with claims "
                f"({len(claim_sentences)} contexts for {len(claims)} claims)"
            )
        return claim_sentences
    raise ValueError(f"Unsupported claim context mode: {mode}")


def flatten_claims_with_sentences(
    sentences: List[str],
    claims_per_sentence: List[List[Any]],
    *,
    require_sentences: bool = False,
) -> Tuple[List[str], List[str]]:
    """Flatten claims while retaining the sentence for every occurrence."""
    if require_sentences and len(sentences) < len(claims_per_sentence):
        raise ValueError(
            "sentence claim context requires an originating sentence for every claim group"
        )
    claims: List[str] = []
    claim_sentences: List[str] = []
    for sentence_index, raw_claims in enumerate(claims_per_sentence):
        sentence = sentences[sentence_index] if sentence_index < len(sentences) else ""
        for raw_claim in raw_claims:
            if isinstance(raw_claim, dict):
                claim = raw_claim.get("decontextualized_claim", raw_claim.get("claim", ""))
            else:
                claim = raw_claim
            claims.append(str(claim))
            claim_sentences.append(sentence)
    return claims, claim_sentences


def align_claim_sentences(
    retained_claims: List[str],
    original_claims: List[str],
    original_sentences: List[str],
) -> List[str]:
    """Align retained/deduplicated claims to their first available occurrence."""
    if len(original_claims) != len(original_sentences):
        raise ValueError("original claims and sentence contexts must have equal lengths")
    queues: Dict[str, List[str]] = {}
    for claim, sentence in zip(original_claims, original_sentences):
        queues.setdefault(claim, []).append(sentence)
    used: Counter = Counter()
    aligned = []
    for claim in retained_claims:
        choices = queues.get(claim, [])
        occurrence_index = used[claim]
        if occurrence_index >= len(choices):
            raise ValueError(f"Could not recover an originating sentence for claim {claim!r}")
        aligned.append(choices[occurrence_index])
        used[claim] += 1
    return aligned



_DECOMPOSITION_CACHE_SCHEMA = "mirage-prediction-decomposition-cache-v1"
_DECOMPOSITION_CACHES: Dict[str, Dict[str, Any]] = {}


def apply_query_shard(prediction_json, spec):
    """Return the subset of ``prediction_json`` belonging to one shard.

    ``spec`` is "INDEX/COUNT". Assignment is round-robin over sorted query ids,
    so shards are disjoint, exhaustive, and each gets a mix of cheap and
    expensive queries rather than one shard inheriting all the big ones.
    """
    if not spec:
        return prediction_json
    try:
        index_text, count_text = str(spec).split("/", 1)
        index, count = int(index_text), int(count_text)
    except (TypeError, ValueError):
        raise SystemExit(f"--query_shard must look like 'INDEX/COUNT', got {spec!r}")
    if count < 1 or not (0 <= index < count):
        raise SystemExit(
            f"--query_shard index must satisfy 0 <= INDEX < COUNT, got {spec!r}")
    ordered = sorted(prediction_json)
    selected = {q: prediction_json[q] for n, q in enumerate(ordered)
                if n % count == index}
    logger.info("query shard %d/%d: scoring %d of %d queries",
                index, count, len(selected), len(ordered))
    return selected


def load_decomposition_cache(path: str) -> Dict[str, Any]:
    """Load and validate a shared prediction decomposition artifact."""
    resolved = str(Path(path).resolve())
    cached = _DECOMPOSITION_CACHES.get(resolved)
    if cached is not None:
        return cached
    try:
        payload = json.loads(Path(resolved).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read decomposition cache {path}: {error}") from error
    if payload.get("schema_version") != _DECOMPOSITION_CACHE_SCHEMA:
        raise ValueError(
            f"decomposition cache must use {_DECOMPOSITION_CACHE_SCHEMA}"
        )
    if payload.get("status") != "complete":
        raise ValueError("decomposition cache is not complete")
    configuration = payload.get("configuration") or {}
    decontextualized = bool(configuration.get("decontextualize"))
    keyed_by = configuration.get("keyed_by")
    if decontextualized and keyed_by != "sha256_of_sentence_nul_report":
        raise ValueError(
            "a decontextualized decomposition cache must be keyed by "
            "(sentence, report); a decontextualized claim depends on the "
            f"report it came from, but this artifact is keyed by {keyed_by!r}"
        )
    if not decontextualized and keyed_by not in (None, "sha256_of_exact_sentence_text"):
        raise ValueError(f"unexpected decomposition cache key scheme {keyed_by!r}")
    entries = payload.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("decomposition cache has no entries")
    by_text: Dict[str, List[str]] = {}
    for digest, entry in entries.items():
        sentence = entry.get("sentence")
        claims = entry.get("claims")
        if not isinstance(sentence, str) or not isinstance(claims, list) or not claims:
            raise ValueError(f"decomposition cache entry {digest} is malformed")
        if decontextualized:
            # Index by the stored digest and let the caller recompute it from
            # (sentence, report). The artifact records the sentence but not the
            # report it was decontextualized against -- the report is
            # recoverable from the prediction being scored, so storing it per
            # entry would duplicate a ~2.5k-word context a million times. The
            # key-matches-entry check is therefore not possible here; a wrong
            # key surfaces instead as a lookup miss, which
            # allow_uncached_decompositions=false turns into a hard failure.
            key = digest
        else:
            if hashlib.sha256(sentence.encode("utf-8")).hexdigest() != digest:
                raise ValueError(
                    f"decomposition cache entry {digest} does not match its key"
                )
            key = sentence
        by_text[key] = [str(claim) for claim in claims]
    record = {
        "path": resolved,
        "sha256": hashlib.sha256(Path(resolved).read_bytes()).hexdigest(),
        "configuration": configuration,
        "decontextualized": decontextualized,
        "by_text": by_text,
    }
    _DECOMPOSITION_CACHES[resolved] = record
    return record


def decomposition_cache_metadata(
    sentence_index: int,
    input_claims: List[str],
    output_claims: Optional[List[str]],
    sentence: str,
    cache_sha256: str,
    *,
    empty_input: bool = False,
) -> Dict[str, Any]:
    """Provenance for claims served from the shared artifact.

    Mirrors the per-sentence ``{"sentence_index", "calls": [...]}`` shape the
    live decomposition path emits, so the decomposition report resolves it
    instead of recording ``metadata_unavailable``.  ``api_called`` is False
    because no request was made: the audit trail should say the claims were
    reused, not invent a successful call that never happened.
    """
    if output_claims is None:
        status = "skipped_empty_input" if empty_input else "skipped_predecomposed"
        calls = [
            {
                "claim_index": index,
                "input_claim": claim,
                "api_called": False,
                "status": status,
                "parse_attempted": False,
                "parse_success": None,
                "attempts": 0,
                "identity_output": True,
                "identity_fallback": False,
                "output_claims": [claim],
            }
            for index, claim in enumerate(input_claims)
        ]
    else:
        calls = [{
            "claim_index": 0,
            "input_claim": sentence,
            "api_called": False,
            "status": "decomposition_cache_hit",
            "parse_attempted": False,
            "parse_success": True,
            "attempts": 0,
            "identity_output": list(output_claims) == [sentence],
            "identity_fallback": False,
            "output_claims": list(output_claims),
            "decomposition_cache_sha256": cache_sha256,
        }]
    return {"sentence_index": sentence_index, "calls": calls}


def transform_claims_per_sentence(
    args: argparse.Namespace,
    sentences: List[str],
    claims_per_sentence: List[List[Any]],
    full_context: str,
    *,
    decontextualize: bool,
    preserve_predecomposed: bool = True,
    predecomposed_indices: Optional[Set[int]] = None,
    return_metadata: bool = False,
) -> Union[List[List[str]], Tuple[List[List[str]], Optional[List[Dict[str, Any]]]]]:
    """Run the configured decomposition/decontextualization API.

    Decontextualization always processes the supplied claims, including claims
    that were already decomposed, because merely dropping their context would
    not implement the requested mode. Plain decomposition preserves explicit
    pre-decomposed claim lists.
    """
    api_model = getattr(args, "api_model", None)
    if not api_model:
        action = "decontextualization" if decontextualize else "claim decomposition"
        raise ValueError(f"--api_model is required for {action}")

    normalized: List[List[str]] = []
    for raw_claims in claims_per_sentence:
        normalized.append([
            str(raw.get("claim", "")) if isinstance(raw, dict) else str(raw)
            for raw in raw_claims
        ])

    predecomposed = set(predecomposed_indices or set())
    if preserve_predecomposed and not decontextualize:
        for index, sentence_claims in enumerate(normalized):
            if len(sentence_claims) != 1 or not sentences or index >= len(sentences):
                predecomposed.add(index)
            elif sentence_claims[0].strip() != sentences[index].strip():
                predecomposed.add(index)

    # Serve whatever the shared artifact already has, so CiteF1/InfoF1 and the
    # reference/collection settings all verify byte-identical claims instead of
    # each re-decomposing and drifting.
    cache_path = getattr(args, "decomposition_cache", None)
    if cache_path:
        cache = load_decomposition_cache(cache_path)
        by_text = cache["by_text"]
        cache_decon = cache.get("decontextualized", False)
        if not cache_decon and decontextualize:
            raise ValueError(
                f"decomposition cache at {cache_path} holds plain "
                "decompositions, but this run decontextualizes. The two "
                "produce different claims, so mixing them would compare runs "
                "that did not verify the same text."
            )
        # A decontextualized artifact serves the evidence view as well as the
        # precision view. The reference claims are themselves decontextualized
        # atomic facts, so leaving a prediction claim unresolved would
        # under-credit it: "He later warned ..." should not have to match
        # "Hinton later warned ...". Both sides are therefore compared in
        # resolved form, and the separate decontextualization stage becomes a
        # no-op rather than a second rewrite.
        # A decontextualized claim depends on the report it came from, so the
        # key covers both. The report must be assembled exactly as the builder
        # did -- this record's non-empty sentences, in order -- or every lookup
        # misses.
        report_context = (
            " ".join(t for t in sentences if t.strip()) if cache_decon else ""
        )

        def _cache_key(text: str) -> str:
            if not cache_decon:
                return text
            return hashlib.sha256(
                f"{text}\x00{report_context}".encode("utf-8")
            ).hexdigest()
        hit_claims: Dict[int, List[str]] = {}
        empty_inputs: Set[int] = set()
        for index, sentence in enumerate(sentences):
            if index in predecomposed:
                continue
            if not sentence.strip():
                # An empty sentence has no proposition to split, so it is never
                # sent to a model and needs no artifact entry.  9 of the 17,317
                # RAGTIME prediction sentences are empty.
                empty_inputs.add(index)
                continue
            claims = by_text.get(_cache_key(sentence))
            if claims is not None:
                hit_claims[index] = list(claims)
        misses = [
            index for index, _ in enumerate(sentences)
            if index not in predecomposed
            and index not in hit_claims
            and index not in empty_inputs
        ]
        if misses and not getattr(args, "allow_uncached_decompositions", False):
            example = sentences[misses[0]][:120]
            raise ValueError(
                f"{len(misses)} sentence(s) are absent from the decomposition "
                f"cache {cache_path}; first: {example!r}. Rebuild the artifact or "
                "pass --allow_uncached_decompositions to decompose them live."
            )
        if (hit_claims or empty_inputs) and not misses:
            transformed = [
                hit_claims.get(index, normalized[index])
                for index in range(len(sentences))
            ]
            if not return_metadata:
                return transformed
            metadata = [
                decomposition_cache_metadata(
                    index,
                    normalized[index],
                    None if index in predecomposed or index in empty_inputs
                    else hit_claims[index],
                    sentences[index],
                    cache["sha256"],
                    empty_input=index in empty_inputs,
                )
                for index in range(len(sentences))
            ]
            return transformed, metadata
        if hit_claims:
            # Partial hit with misses explicitly allowed: pin the hits so the
            # live call only covers what the artifact lacks.
            predecomposed = set(predecomposed) | set(hit_claims)
            normalized = [
                list(hit_claims[index]) if index in hit_claims else normalized[index]
                for index in range(len(sentences))
            ]

    from mirage.decomposition import decompose_claims_per_sentence
    result = decompose_claims_per_sentence(
        sentences,
        normalized,
        api_base=getattr(args, "api_base", "http://localhost:8000/v1"),
        api_model=api_model,
        temperature=getattr(args, "temperature", 0.0),
        max_tokens=getattr(args, "decomp_max_tokens", 1024),
        concurrency=getattr(args, "decomp_concurrency", 32),
        pre_decomposed_indices=predecomposed,
        decontextualize=decontextualize,
        prediction_text=full_context,
        return_metadata=return_metadata,
    )
    if not return_metadata:
        return result[0] if decontextualize else result

    # A custom/older decomposition implementation may not provide metadata.
    # Preserve its claims, but report provenance as unavailable instead of
    # incorrectly describing an identity output as a successful parse.
    if decontextualize:
        if isinstance(result, tuple) and len(result) == 3:
            transformed, _, metadata = result
            return transformed, metadata
        transformed = result[0] if isinstance(result, tuple) else result
        return transformed, None
    if isinstance(result, tuple) and len(result) == 2:
        transformed, metadata = result
        return transformed, metadata
    return result, None


DECOMPOSITION_REPORT_SCHEMA_VERSION = 1


def new_decomposition_report() -> Dict[str, Any]:
    """Create the persisted decomposition-audit envelope."""
    return {
        "schema_version": DECOMPOSITION_REPORT_SCHEMA_VERSION,
        "report_type": "prediction_claim_decomposition",
        "instances": {},
    }


def add_decomposition_report_entry(
    report: Dict[str, Any], entry: Dict[str, Any],
) -> None:
    """Add one instance entry to a decomposition-audit envelope."""
    instances = report.setdefault("instances", {})
    instance_id = entry["instance"]
    existing = instances.get(instance_id)
    if isinstance(existing, dict) and "reference_decontextualization" in existing:
        entry = dict(entry)
        entry["reference_decontextualization"] = existing[
            "reference_decontextualization"
        ]
    instances[instance_id] = entry


def add_reference_decontextualization_report(
    report: Dict[str, Any], instance_id: str, entry: Dict[str, Any],
) -> None:
    """Attach reference-hypothesis provenance without replacing prediction audit.

    The reference block is additive to the version-1 report schema.  This
    helper also supports drivers that prepare reference mappings before they
    prepare prediction claims: a later :func:`add_decomposition_report_entry`
    call preserves the block.
    """
    instances = report.setdefault("instances", {})
    instance_key = str(instance_id)
    instance = instances.setdefault(instance_key, {"instance": instance_key})
    instance["reference_decontextualization"] = entry


def _input_is_predecomposed(sentence: str, claims: List[str]) -> bool:
    return bool(claims) and (
        len(claims) != 1 or claims[0].strip() != sentence.strip()
    )


def _operation_audit(
    *,
    requested: bool,
    metadata: Optional[List[Dict[str, Any]]],
    sentence_index: int,
    identity_output: bool,
) -> Dict[str, Any]:
    """Summarize one sentence's decomposition API operation honestly."""
    if not requested:
        return {
            "requested": False,
            "api_called": False,
            "status": "not_requested",
            "parse_attempted": False,
            "parse_success": None,
            "identity_output": identity_output,
            "identity_fallback": False,
            "calls": [],
        }

    if metadata is None:
        return {
            "requested": True,
            "api_called": None,
            "status": "metadata_unavailable",
            "parse_attempted": None,
            "parse_success": None,
            "identity_output": identity_output,
            "identity_fallback": None,
            "calls": [],
        }

    sentence_metadata = next(
        (
            item for item in metadata
            if item.get("sentence_index") == sentence_index
        ),
        None,
    )
    if sentence_metadata is None:
        return {
            "requested": True,
            "api_called": None,
            "status": "metadata_unavailable",
            "parse_attempted": None,
            "parse_success": None,
            "identity_output": identity_output,
            "identity_fallback": None,
            "calls": [],
        }

    calls = sentence_metadata.get("calls", [])
    api_calls = [call for call in calls if call.get("api_called") is True]
    statuses = {str(call.get("status", "unknown")) for call in calls}
    if not calls:
        status = "no_input_claims"
    elif statuses == {"skipped_predecomposed"}:
        status = "skipped_predecomposed"
    elif len(statuses) == 1:
        status = next(iter(statuses))
    else:
        status = "mixed"

    parse_values = [call.get("parse_success") for call in api_calls]
    if not api_calls or any(value is None for value in parse_values):
        parse_success = None
    else:
        parse_success = all(value is True for value in parse_values)

    return {
        "requested": True,
        "api_called": bool(api_calls),
        "status": status,
        "parse_attempted": any(
            call.get("parse_attempted") is True for call in calls
        ),
        "parse_success": parse_success,
        "identity_output": identity_output,
        "identity_fallback": any(
            call.get("identity_fallback") is True for call in calls
        ),
        "calls": calls,
    }


def build_decomposition_report_entry(
    instance_id: str,
    sentences: List[str],
    input_claims_per_sentence: List[List[str]],
    evidence_claims_per_sentence: List[List[str]],
    precision_claims_per_sentence: List[List[str]],
    *,
    decomposition_requested: bool,
    decontextualization_requested: bool,
    decomposition_metadata: Optional[List[Dict[str, Any]]] = None,
    decontextualization_metadata: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build one instance in the stable decomposition audit schema."""
    count = max(
        len(sentences),
        len(input_claims_per_sentence),
        len(evidence_claims_per_sentence),
        len(precision_claims_per_sentence),
    )
    sentence_entries = []
    for sentence_index in range(count):
        sentence = sentences[sentence_index] if sentence_index < len(sentences) else ""
        input_claims = (
            list(input_claims_per_sentence[sentence_index])
            if sentence_index < len(input_claims_per_sentence) else []
        )
        evidence_claims = (
            list(evidence_claims_per_sentence[sentence_index])
            if sentence_index < len(evidence_claims_per_sentence) else []
        )
        precision_claims = (
            list(precision_claims_per_sentence[sentence_index])
            if sentence_index < len(precision_claims_per_sentence) else []
        )
        sentence_entries.append({
            "instance": instance_id,
            "sentence_index": sentence_index,
            "input_sentence": sentence,
            "input_claims": input_claims,
            "input_predecomposed": _input_is_predecomposed(sentence, input_claims),
            "evidence_claims": evidence_claims,
            "precision_claims": precision_claims,
            "decomposition": _operation_audit(
                requested=decomposition_requested,
                metadata=decomposition_metadata,
                sentence_index=sentence_index,
                identity_output=evidence_claims == input_claims,
            ),
            "decontextualization": _operation_audit(
                requested=decontextualization_requested,
                metadata=decontextualization_metadata,
                sentence_index=sentence_index,
                identity_output=precision_claims == evidence_claims,
            ),
        })

    return {
        "instance": instance_id,
        "decomposition_requested": decomposition_requested,
        "decontextualization_requested": decontextualization_requested,
        "sentences": sentence_entries,
    }


def build_reference_decontextualization_report_entry(
    instance_id: str,
    input_claims: List[str],
    transformed_claims_per_input: List[List[str]],
    input_context: str,
    *,
    metadata: Optional[List[Dict[str, Any]]],
    scoring_claims: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build additive provenance for recall-side claim transformation.

    Reference claims are modeled as one input "sentence" apiece by the shared
    decontextualizer.  The persisted occurrence and aggregate lineage views
    make one-to-many outputs and many-to-one collisions explicit instead of
    leaving only the final transformed claim in verdict artifacts.
    """
    if len(input_claims) != len(transformed_claims_per_input):
        raise ValueError(
            "reference decontextualization outputs must align with input claims "
            f"({len(transformed_claims_per_input)} groups for {len(input_claims)} claims)"
        )

    transformations = []
    output_claims: List[str] = []
    output_occurrences = []
    lineage_by_output: Dict[str, Dict[str, Any]] = {}
    for input_index, (input_claim, replacements) in enumerate(
        zip(input_claims, transformed_claims_per_input)
    ):
        replacements = [str(replacement) for replacement in replacements]
        operation = _operation_audit(
            requested=True,
            metadata=metadata,
            sentence_index=input_index,
            identity_output=replacements == [input_claim],
        )
        transformations.append({
            "instance": str(instance_id),
            "input_claim_index": input_index,
            "input_claim": input_claim,
            "output_claims": replacements,
            "operation": operation,
        })
        for input_output_index, output_claim in enumerate(replacements):
            output_index = len(output_claims)
            output_claims.append(output_claim)
            output_occurrences.append({
                "output_index": output_index,
                "output_claim": output_claim,
                "input_claim_index": input_index,
                "input_output_index": input_output_index,
            })
            lineage = lineage_by_output.setdefault(output_claim, {
                "output_claim": output_claim,
                "input_claim_indices": [],
                "input_claims": [],
            })
            if input_index not in lineage["input_claim_indices"]:
                lineage["input_claim_indices"].append(input_index)
                lineage["input_claims"].append(input_claim)

    return {
        "instance": str(instance_id),
        "requested": True,
        "input_context": input_context,
        "input_claims": list(input_claims),
        "output_claims": output_claims,
        "scoring_claims": (
            list(scoring_claims) if scoring_claims is not None else list(output_claims)
        ),
        "transformations": transformations,
        "output_occurrences": output_occurrences,
        "lineage": list(lineage_by_output.values()),
    }


def prepare_prediction_claim_views(
    args: argparse.Namespace,
    sentences: List[str],
    claims_per_sentence: List[List[Any]],
    full_context: str,
    precision_mode: str,
    *,
    return_audit: bool = False,
    instance_id: Optional[str] = None,
    predecomposed_indices: Optional[Set[int]] = None,
) -> Union[
    Tuple[List[List[str]], List[List[str]]],
    Tuple[List[List[str]], List[List[str]], Dict[str, Any]],
]:
    """Return precision-target and recall-evidence claim views.

    Ordinary decomposition applies to both views. Direction-specific
    decontextualization then applies only to the precision-target view, leaving
    the original atomic wording available to recall's paired/window evidence.
    """
    normalized = [[
        str(raw.get("claim", "")) if isinstance(raw, dict) else str(raw)
        for raw in raw_claims
    ] for raw_claims in claims_per_sentence]

    decomposition_requested = bool(getattr(args, "decompose_claims", False))
    decontextualization_requested = precision_mode == "decontextualize"
    # If the shared artifact was built with the decontextualization prompt, the
    # claims it serves are already resolved and the second pass would rewrite
    # an already-rewritten claim.
    cache_path_check = getattr(args, "decomposition_cache", None)
    if decontextualization_requested and cache_path_check:
        try:
            if load_decomposition_cache(cache_path_check).get("decontextualized"):
                decontextualization_requested = False
        except ValueError:
            pass
    decomposition_metadata = None
    decontextualization_metadata = None

    evidence_claims = normalized
    if decomposition_requested:
        transformed = transform_claims_per_sentence(
            args,
            sentences,
            evidence_claims,
            full_context,
            decontextualize=False,
            predecomposed_indices=predecomposed_indices,
            return_metadata=return_audit,
        )
        if return_audit:
            evidence_claims, decomposition_metadata = transformed
        else:
            evidence_claims = transformed

    precision_claims = evidence_claims
    if decontextualization_requested:
        transformed = transform_claims_per_sentence(
            args,
            sentences,
            evidence_claims,
            full_context,
            decontextualize=True,
            return_metadata=return_audit,
        )
        if return_audit:
            precision_claims, decontextualization_metadata = transformed
        else:
            precision_claims = transformed

    if return_audit:
        if instance_id is None:
            raise ValueError("instance_id is required when return_audit=True")
        audit = build_decomposition_report_entry(
            str(instance_id),
            sentences,
            normalized,
            evidence_claims,
            precision_claims,
            decomposition_requested=decomposition_requested,
            decontextualization_requested=decontextualization_requested,
            decomposition_metadata=decomposition_metadata,
            decontextualization_metadata=decontextualization_metadata,
        )
        return precision_claims, evidence_claims, audit
    return precision_claims, evidence_claims


def decontextualize_reference_claim_groups(
    args: argparse.Namespace,
    claims: List[str],
    full_context: str,
    *,
    return_audit: bool = False,
    instance_id: Optional[str] = None,
):
    """Decontextualize reference hypotheses while retaining input grouping.

    The ordinary return is one output list per input claim.  Audit mode returns
    ``(groups, provenance)`` and requires an instance identifier so the block
    can be joined exactly to the prediction-side decomposition report.
    """
    input_claims = [str(claim) for claim in claims]
    transformed = transform_claims_per_sentence(
        args,
        input_claims,
        [[claim] for claim in input_claims],
        full_context,
        decontextualize=True,
        preserve_predecomposed=False,
        return_metadata=return_audit,
    )
    if not return_audit:
        return transformed
    if instance_id is None:
        raise ValueError("instance_id is required for reference decontextualization audit")
    transformed_groups, metadata = transformed
    audit = build_reference_decontextualization_report_entry(
        str(instance_id),
        input_claims,
        transformed_groups,
        full_context,
        metadata=metadata,
    )
    return transformed_groups, audit


def decontextualize_claim_source_mapping(
    args: argparse.Namespace,
    claims_to_sources: Dict[str, List[str]],
    full_context: str,
) -> Dict[str, List[str]]:
    """Decontextualize reference claims without losing source attribution."""
    result, _ = decontextualize_claim_mapping_with_lineage(
        args, claims_to_sources, full_context,
    )
    return result


def decontextualize_claim_mapping_with_lineage(
    args: argparse.Namespace,
    claims_to_values: Dict[str, List[str]],
    full_context: str,
    *,
    return_audit: bool = False,
    instance_id: Optional[str] = None,
):
    """Decontextualize mapping keys, returning values and original-key lineage."""
    original_claims = list(claims_to_values)
    transformed_result = decontextualize_reference_claim_groups(
        args, original_claims, full_context,
        return_audit=return_audit,
        instance_id=instance_id,
    )
    if return_audit:
        transformed, audit = transformed_result
    else:
        transformed = transformed_result
        audit = None
    result: Dict[str, List[str]] = {}
    lineage: Dict[str, List[str]] = {}
    for original, replacements in zip(original_claims, transformed):
        for replacement in replacements:
            values = result.setdefault(replacement, [])
            for value in claims_to_values[original]:
                if value not in values:
                    values.append(value)
            originals = lineage.setdefault(replacement, [])
            if original not in originals:
                originals.append(original)
    if return_audit:
        audit["scoring_claims"] = list(result)
        return result, lineage, audit
    return result, lineage


# ---------------------------------------------------------------------------
# Modality tree — configurable hierarchy for per-modality breakdowns.
#
# Each key is a bucket name.  Leaf nodes (no ``children``) match directly
# against evidence labels in the reference.  Internal nodes aggregate their
# children: ``require_all=false`` (default) matches claims with evidence in
# ANY child; ``require_all=true`` matches only when ALL children have evidence
# (e.g. the ``audiovisual`` join).
#
# Override by adding ``modality_tree`` to the ``--config`` JSON file.
# ---------------------------------------------------------------------------

DEFAULT_MODALITY_TREE: Dict[str, Any] = {
    "audio": {"children": ["audio-speech", "audio-non-speech"]},
    "video": {"children": ["video-text", "video-non-text"]},
    "audiovisual": {"children": ["audio", "video"], "require_all": True},
}


class ModalityConfig:
    """Resolve a modality tree into the label sets needed for scoring."""

    def __init__(self, tree: Optional[Dict[str, Any]] = None):
        self.tree = tree or DEFAULT_MODALITY_TREE
        self._leaf_cache: Dict[str, Set[str]] = {}

    def _resolve_leaves(self, name: str) -> Set[str]:
        """Recursively resolve *name* to its set of leaf evidence labels."""
        if name in self._leaf_cache:
            return self._leaf_cache[name]
        node = self.tree.get(name)
        if node is None or "children" not in node:
            self._leaf_cache[name] = {name}
            return {name}
        leaves: Set[str] = set()
        for child in node["children"]:
            leaves |= self._resolve_leaves(child)
        self._leaf_cache[name] = leaves
        return leaves

    @property
    def leaves(self) -> Set[str]:
        """All leaf evidence labels (union across the whole tree)."""
        out: Set[str] = set()
        for name in self.tree:
            out |= self._resolve_leaves(name)
        return out

    @property
    def all_buckets(self) -> List[str]:
        """Every bucket name (leaves + internal nodes), sorted."""
        buckets = set(self.tree.keys())
        for node in self.tree.values():
            if isinstance(node, dict):
                for child in node.get("children", []):
                    buckets.add(child)
        return sorted(buckets)

    @property
    def modality_choices(self) -> List[str]:
        """Valid values for the ``--modality`` CLI arg."""
        return ["all"] + self.all_buckets

    def target_set(self, modality: str) -> Set[str]:
        """Expand a modality name to the set of leaf labels it covers."""
        return self._resolve_leaves(modality)

    def is_require_all(self, name: str) -> bool:
        node = self.tree.get(name)
        if node is None or not isinstance(node, dict):
            return False
        return bool(node.get("require_all"))

    def child_label_sets(self, name: str) -> Optional[List[Set[str]]]:
        """For a require_all node, return the leaf sets of each child."""
        node = self.tree.get(name)
        if node is None or not isinstance(node, dict) or not node.get("require_all"):
            return None
        return [self._resolve_leaves(c) for c in node.get("children", [])]

    @property
    def label_to_scorer_modality(self) -> Dict[str, str]:
        """Map each leaf label to its nearest parent family name.

        Used to check whether a scorer supports the modalities needed for
        collection-mode evaluation.
        """
        mapping: Dict[str, str] = {}
        for name, node in self.tree.items():
            if not isinstance(node, dict) or node.get("require_all"):
                continue
            for leaf in self._resolve_leaves(name):
                mapping.setdefault(leaf, name)
        return mapping


_DEFAULT_MODALITY_CONFIG = ModalityConfig()

# Legacy aliases — keep module-level constants so old imports don't break.
MODALITY_FAMILIES = {k: _DEFAULT_MODALITY_CONFIG._resolve_leaves(k)
                     for k, v in DEFAULT_MODALITY_TREE.items()
                     if isinstance(v, dict) and not v.get("require_all")}
ALL_MODALITIES = _DEFAULT_MODALITY_CONFIG.leaves
EVIDENCE_MODALITY_TO_SCORER_MODALITY = _DEFAULT_MODALITY_CONFIG.label_to_scorer_modality

SCORER_SUPPORTED_MODALITIES: Dict[str, Set[str]] = {
    "API": {"text", "video", "audio"},
    "CLUE": {"text", "video", "audio"},
    "CLUE_API": {"text", "video", "audio", "av"},
    "Qwen/Qwen2.5-3B-Instruct": {"text"},
    "Qwen/Qwen2.5-7B-Instruct": {"text"},
    "Qwen/Qwen2.5-72B-Instruct": {"text"},
    "Qwen/Qwen2.5-VL-3B-Instruct": {"video"},
    "Qwen/Qwen2.5-VL-7B-Instruct": {"video"},
    "Qwen/Qwen2.5-VL-72B-Instruct": {"video"},
    "Qwen/Qwen3.5-9B": {"text", "video"},
}


def get_modality_config(args: Optional[argparse.Namespace] = None) -> "ModalityConfig":
    """Build a :class:`ModalityConfig` from parsed args.

    Reads ``modality_tree`` from the raw config JSON (stored on *args* by
    :func:`parse_args_with_config`) if present, otherwise returns the default.
    """
    raw = getattr(args, "_raw_config", None) if args else None
    tree = raw.get("modality_tree") if raw else None
    if tree:
        return ModalityConfig(tree)
    return _DEFAULT_MODALITY_CONFIG


def validate_scorer_modality(
    scorer_name: str, modality: str, eval_type: str,
    modality_config: Optional["ModalityConfig"] = None,
) -> None:
    """Warn if the scorer can't handle the requested modality in collection mode."""
    if eval_type != "collection" or modality == "all":
        return
    mc = modality_config or _DEFAULT_MODALITY_CONFIG
    target_labels = mc.target_set(modality)
    l2s = mc.label_to_scorer_modality
    needed_scorer_mods = {l2s[l] for l in target_labels if l in l2s}
    supported = SCORER_SUPPORTED_MODALITIES.get(scorer_name)
    if supported is None:
        logger.warning("Unknown scorer '%s' — cannot verify modality support; proceeding anyway", scorer_name)
        return
    unsupported = needed_scorer_mods - supported
    if unsupported:
        raise SystemExit(
            f"Scorer '{scorer_name}' does not support modalities {unsupported} "
            f"needed for --modality={modality} in collection eval. "
            f"Supported: {supported}. Use a different scorer (e.g. CLUE for audio)."
        )


def add_modality_args(parser: argparse.ArgumentParser) -> None:
    """Add --modality and --modality_exclusive to a driver.

    The ``--modality`` choices are not validated at parse time so that custom
    modality trees (loaded from ``--config``) can introduce new bucket names.
    Validation happens later via :func:`get_modality_config`.
    """
    parser.add_argument(
        "--modality",
        default="all",
        help="Filter reference claims to a specific modality. "
             '"all" keeps all claims (default). '
             'Valid values come from the modality_tree in the config.',
    )
    parser.add_argument(
        "--modality_exclusive",
        action="store_true",
        default=False,
        help="When set, only include claims EXCLUSIVELY supported by the "
             "specified modality (no evidence from other modalities).",
    )


def _target_modality_set(modality: str, modality_config: Optional["ModalityConfig"] = None) -> set:
    """Expand a --modality value to the set of matching leaf labels."""
    mc = modality_config or _DEFAULT_MODALITY_CONFIG
    return mc.target_set(modality)


def filter_claims_by_modality(
    claims: List[str],
    claims_to_modalities: Dict[str, List[str]],
    modality: str,
    exclusive: bool = False,
    modality_config: Optional["ModalityConfig"] = None,
) -> List[str]:
    """Filter a list of reference claims by modality.

    Non-exclusive (default): keep claims that have ANY evidence in the target modality.
    Exclusive: keep claims whose evidence is ENTIRELY within the target modality.
    """
    if modality == "all":
        return claims
    target = _target_modality_set(modality, modality_config)
    result = []
    for claim in claims:
        claim_mods = set(claims_to_modalities.get(claim, []))
        if not claim_mods:
            continue
        if exclusive:
            if claim_mods.issubset(target):
                result.append(claim)
        else:
            if claim_mods & target:
                result.append(claim)
    return result


def filter_claims_to_chunks_by_modality(
    claims_to_chunks: Dict[str, List[str]],
    claims_to_modalities: Dict[str, List[str]],
    modality: str,
    exclusive: bool = False,
    modality_config: Optional["ModalityConfig"] = None,
) -> Dict[str, List[str]]:
    """Filter a claims_to_chunks dict by modality (for CiteF1 reference)."""
    if modality == "all":
        return claims_to_chunks
    target = _target_modality_set(modality, modality_config)
    result = {}
    for claim, chunks in claims_to_chunks.items():
        claim_mods = set(claims_to_modalities.get(claim, []))
        if not claim_mods:
            continue
        if exclusive:
            if claim_mods.issubset(target):
                result[claim] = chunks
        else:
            if claim_mods & target:
                result[claim] = chunks
    return result


def _recall_bucket(
    recall_judgments: List[Dict[str, Any]],
    claims_to_modalities: Dict[str, List[str]],
    match_labels: Union[Set[str], List[Set[str]]],
    precision: float,
    *,
    require_all: bool = False,
) -> Dict[str, Any]:
    """Compute precision/recall/f1 for a subset of recall judgments.

    When *require_all* is False (default), *match_labels* is a single set and
    a claim matches if ANY of its evidence modalities are in that set.
    When True, *match_labels* is a list of sets and a claim must have evidence
    in ALL of the sets (used for join nodes like audiovisual).
    """
    if require_all:
        matching = [
            j for j in recall_judgments
            if all(
                bool(set(claims_to_modalities.get(j["claim"], [])) & labels)
                for labels in match_labels
            )
        ]
    else:
        matching = [
            j for j in recall_judgments
            if bool(set(claims_to_modalities.get(j["claim"], [])) & match_labels)
        ]
    if not matching:
        return {"precision": precision, "recall": None, "f1": None, "ref_claims": 0}
    supported = sum(1 for j in matching if j.get("supported"))
    recall = supported / len(matching)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "ref_claims": len(matching)}


def compute_modality_breakdown(
    score_entry: Dict[str, Any],
    claims_to_modalities: Dict[str, List[str]],
    modality_config: Optional["ModalityConfig"] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute per-modality metrics from recall verdicts.

    Walks the modality tree to produce one bucket per node:

    - **Leaf** nodes (e.g. ``audio-speech``) match the exact evidence label.
    - **Internal** nodes (e.g. ``audio``) aggregate children with OR (any child).
    - **Join** nodes (e.g. ``audiovisual``, ``require_all=true``) require evidence
      in ALL children simultaneously.

    Precision is modality-agnostic (predicted claims have no modality label),
    so every bucket shares the overall precision; only recall is sliced.

    Requires recall_judgments in score_entry (return_all_judgments=True).
    Returns {bucket: {"precision", "recall", "f1", "ref_claims"}} or empty
    dict if verdicts are unavailable.
    """
    recall_judgments = score_entry.get("recall_judgments")
    if not recall_judgments:
        return {}

    mc = modality_config or _DEFAULT_MODALITY_CONFIG
    precision = score_entry.get("precision", 0.0)
    breakdown: Dict[str, Dict[str, Any]] = {}

    for bucket in mc.all_buckets:
        child_sets = mc.child_label_sets(bucket)
        if child_sets is not None:
            breakdown[bucket] = _recall_bucket(
                recall_judgments, claims_to_modalities,
                child_sets, precision, require_all=True,
            )
        else:
            breakdown[bucket] = _recall_bucket(
                recall_judgments, claims_to_modalities,
                mc.target_set(bucket), precision,
            )

    return breakdown


def build_dedup_report_entry(
    mode: str,
    original_claims: List[str],
    final_claims: Union[List[str], Dict[str, List[str]]],
    before_semantic_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Build a single topic's dedup report dict."""
    counts = Counter(original_claims)
    entry: Dict[str, Any] = {
        "mode": mode,
        "total_instances": len(original_claims),
        "after_dedup": len(final_claims),
        "exact_duplicates": {c: n for c, n in counts.items() if n > 1},
    }
    if isinstance(final_claims, dict):
        entry["claims_kept"] = list(final_claims.keys())
    else:
        entry["removed_instances"] = len(original_claims) - len(final_claims)
        entry["claims_kept"] = list(final_claims)
    if before_semantic_keys is not None:
        kept = set(final_claims.keys()) if isinstance(final_claims, dict) else set(final_claims)
        entry["unique_before_semantic"] = len(before_semantic_keys)
        entry["claims_removed_semantic"] = sorted(set(before_semantic_keys) - kept)
    else:
        if not isinstance(final_claims, dict):
            entry["claims_removed_semantic"] = sorted(set(original_claims) - set(final_claims))
    return entry


def build_claim_occurrences(
    instance_id: str,
    claims_per_sentence: List[List[Any]],
    citations_per_sentence: List[List[Any]],
    deduplicate_claims: str = "none",
    dedup_scorer: Any = None,
    sentences: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Build ordered, sentence-local claim occurrences for CiteF1 precision.

    Every claim occurrence retains only the citations on its originating
    sentence.  Exact and semantic deduplication keep the first occurrence (and
    therefore the first occurrence's citations); ``none`` retains repeats.
    Citation order is preserved and duplicate citations within a sentence are
    removed.
    """
    if deduplicate_claims not in {"none", "exact", "semantic"}:
        raise ValueError(f"Unsupported deduplication mode: {deduplicate_claims}")
    has_aligned_sentences = (
        sentences is not None and len(sentences) >= len(claims_per_sentence)
    )

    occurrences: List[Dict[str, Any]] = []
    all_claims: List[str] = []
    for sentence_index, sentence_claims in enumerate(claims_per_sentence):
        sentence_citations = (
            citations_per_sentence[sentence_index]
            if sentence_index < len(citations_per_sentence)
            else []
        )
        unique_citations: List[Any] = []
        for citation in sentence_citations:
            if citation not in unique_citations:
                unique_citations.append(citation)

        for claim_index, raw_claim in enumerate(sentence_claims):
            claim = raw_claim.get("claim", "") if isinstance(raw_claim, dict) else raw_claim
            claim = str(claim)
            all_claims.append(claim)
            occurrence = {
                "claim_id": f"{instance_id}:s{sentence_index}:c{claim_index}",
                "claim": claim,
                "sentence_index": sentence_index,
                "claim_index": claim_index,
                "citations": list(unique_citations),
            }
            if has_aligned_sentences:
                occurrence["sentence"] = sentences[sentence_index]
            occurrences.append(occurrence)

    if deduplicate_claims == "none":
        return occurrences, None

    first_by_text: Dict[str, Dict[str, Any]] = {}
    for occurrence in occurrences:
        first_by_text.setdefault(occurrence["claim"], occurrence)
    unique_claims = list(first_by_text)

    retained_claims = unique_claims
    if deduplicate_claims == "semantic":
        if dedup_scorer is None:
            logger.warning(
                "Semantic dedup requested for '%s' but scorer is None; "
                "applying exact dedup only",
                instance_id,
            )
        else:
            from mirage.dedup import deduplicate_claims_semantic
            retained_claims = deduplicate_claims_semantic(unique_claims, dedup_scorer)

    retained = [first_by_text[claim] for claim in retained_claims]
    report = build_dedup_report_entry(
        deduplicate_claims,
        all_claims,
        retained_claims,
        unique_claims if deduplicate_claims == "semantic" else None,
    )
    return retained, report


def extract_scores_and_verdicts(
    scores: List[Dict[str, Any]],
    topics: List[str],
    dump_claim_verdicts: bool,
    per_modality_data: Optional[Dict[str, Dict[str, List[str]]]] = None,
    modality_config: Optional["ModalityConfig"] = None,
) -> Tuple[Dict[str, Dict[str, Any]], Optional[Dict[str, Dict[str, Any]]]]:
    """Split raw metric output into scores dict and optional verdicts dict.

    When per_modality_data is provided (mapping topic -> claims_to_modalities),
    computes and attaches a ``per_modality`` breakdown to each topic's scores.
    """
    output_scores: Dict[str, Dict[str, Any]] = {}
    claim_verdicts: Dict[str, Dict[str, Any]] = {}
    for i, topic in enumerate(topics):
        score_entry = scores[i]
        if per_modality_data and topic in per_modality_data:
            breakdown = compute_modality_breakdown(
                score_entry, per_modality_data[topic], modality_config,
            )
            if breakdown:
                score_entry["per_modality"] = breakdown
        if dump_claim_verdicts:
            claim_verdicts[topic] = {
                "precision_judgments": score_entry.pop("precision_judgments", None),
                "recall_judgments": score_entry.pop("recall_judgments", None),
            }
        else:
            score_entry.pop("precision_judgments", None)
            score_entry.pop("recall_judgments", None)
        output_scores[topic] = score_entry
    return output_scores, claim_verdicts if dump_claim_verdicts else None


def _build_output_filename(
    prediction_path: str,
    eval_type: str,
    model_name: str,
    metric_name: str,
    extra_flags: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a descriptive output filename from run configuration."""
    base = os.path.basename(prediction_path).replace(".json", "")
    parts = [base, eval_type, metric_name, model_name.replace("/", "-")]
    if extra_flags:
        for key in sorted(extra_flags):
            val = extra_flags[key]
            if val is None:
                continue
            # Skip flags at their default/no-op values
            if key == "modality" and val == "all":
                continue
            if key == "deduplicate_claims" and val == "none":
                continue
            if key in ("verification_context", "precision_verification_context", "recall_verification_context") and val == "full_text":
                continue
            if key == "window_size" and val == 100:
                continue
            if key == "collection_modality" and val is None:
                continue
            parts.append(f"{key}-{val}")
    full_name = "_".join(parts) + ".json"
    max_filename_bytes = 180
    if len(full_name.encode("utf-8")) <= max_filename_bytes:
        return full_name

    # A filesystem commonly limits each path component to 255 bytes. Leave
    # ample room for the longest sidecar suffix (``_claim_verdicts.json``),
    # retain the human-readable beginning, and hash the complete untruncated
    # filename so settings that differ only beyond the cutoff cannot collide.
    digest = hashlib.sha256(full_name.encode("utf-8")).hexdigest()[:12]
    suffix = f"_cfg-{digest}.json"
    prefix_budget = max_filename_bytes - len(suffix.encode("utf-8"))
    prefix_bytes = full_name[:-len(".json")].encode("utf-8")[:prefix_budget]
    prefix = prefix_bytes.decode("utf-8", errors="ignore").rstrip("._-")
    return prefix + suffix


def write_outputs(
    output_dir: str,
    prediction_path: str,
    eval_type: str,
    model_name: str,
    metric_name: str,
    output_scores: Dict[str, Any],
    claim_verdicts: Optional[Dict[str, Any]] = None,
    dedup_report: Optional[Dict[str, Any]] = None,
    extra_flags: Optional[Dict[str, Any]] = None,
    decomp_report: Optional[Dict[str, Any]] = None,
) -> None:
    """Write score JSON, optional claim-verdicts JSON, dedup-report JSON, and decomp-report JSON."""
    output_file_name = _build_output_filename(
        prediction_path, eval_type, model_name, metric_name, extra_flags,
    )
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, output_file_name)
    with open(out_path, "w") as f:
        json.dump(output_scores, f, indent=4)
    logger.info("wrote to %s", out_path)

    if claim_verdicts:
        verdicts_path = os.path.join(output_dir, output_file_name.replace(".json", "_claim_verdicts.json"))
        with open(verdicts_path, "w") as f:
            json.dump(claim_verdicts, f, indent=4)
        logger.info("wrote claim verdicts to %s", verdicts_path)

    if dedup_report:
        dedup_path = os.path.join(output_dir, output_file_name.replace(".json", "_dedup_report.json"))
        with open(dedup_path, "w") as f:
            json.dump(dedup_report, f, indent=4)
        logger.info("wrote dedup report to %s", dedup_path)

    if decomp_report:
        decomp_path = os.path.join(output_dir, output_file_name.replace(".json", "_decomp_report.json"))
        with open(decomp_path, "w") as f:
            json.dump(decomp_report, f, indent=4)
        logger.info("wrote decomp report to %s", decomp_path)
