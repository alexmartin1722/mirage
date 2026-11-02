"""Modality-specific data loading and preprocessing.

Besides extracting audio, this module implements the fail-closed
``visual_only`` video policy used by collection evaluation.  A visual-only
artifact is content addressed, contains exactly one video stream, and is
checked with ``ffprobe`` before it can be passed to a judge.  The original
container is never used as a fallback: doing so could silently expose an audio
track or hidden captions to a nominally visual-only evaluator.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Dict, Optional
from urllib.parse import unquote, urlsplit

logger = logging.getLogger(__name__)

_audio_cache: Dict[str, str] = {}
_stripped_cache: Dict[str, str] = {}

VIDEO_STREAM_POLICIES = frozenset({"container", "visual_only"})
VISUAL_ONLY_CACHE_VERSION = 2


class VideoPreparationError(RuntimeError):
    """A video could not be made safe for its configured evidence policy."""


def validate_video_stream_policy(policy: str) -> str:
    if policy not in VIDEO_STREAM_POLICIES:
        raise ValueError(
            "video_stream_policy must be one of: container, visual_only"
        )
    return policy


def _local_video_path(value: str) -> Path:
    """Resolve a local path or ``file://`` URI without accepting remote URLs."""
    parsed = urlsplit(os.fspath(value))
    if parsed.scheme and parsed.scheme != "file":
        raise VideoPreparationError(
            "video stream isolation requires a local path or file:// URI; "
            f"got {value!r}"
        )
    if parsed.scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            raise VideoPreparationError(
                f"non-local file URI is not supported: {value!r}"
            )
        raw_path = unquote(parsed.path)
    else:
        raw_path = os.fspath(value)
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise VideoPreparationError(f"video input is not a regular file: {path}")
    return path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _command_error(label: str, command: list[str], exc: BaseException) -> VideoPreparationError:
    detail = str(exc)
    if isinstance(exc, subprocess.CalledProcessError):
        stderr = exc.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        if stderr:
            detail = str(stderr).strip()[-2000:]
    return VideoPreparationError(
        f"{label} failed for visual-only video preparation: {detail}; "
        f"command={command!r}"
    )


class VideoStreamPreparer:
    """Apply and cache the configured container-isolation policy.

    Cache keys include the source's absolute path and SHA-256 digest, the
    transformation version, and the actual ffmpeg/ffprobe versions.  This
    prevents basename collisions and prevents an artifact produced by changed
    input bytes or changed tooling from being treated as current.  A sidecar
    next to every artifact records the full preparation provenance.
    """

    def __init__(
        self,
        policy: str = "container",
        *,
        cache_dir: Optional[str] = None,
        ffmpeg_binary: str = "ffmpeg",
        ffprobe_binary: str = "ffprobe",
        timeout: int = 600,
        prepare_fps: Optional[float] = None,
        prepare_crf: int = 20,
    ) -> None:
        self.policy = validate_video_stream_policy(policy)
        # Optional frame-rate reduction for the visual_only policy.  The judge
        # samples a low fps server-side anyway, so uploading the full-rate
        # stream sends ~10x more bytes than the model ever looks at.  When set,
        # preparation re-encodes at this rate instead of losslessly remuxing.
        if prepare_fps is not None:
            if not isinstance(prepare_fps, (int, float)) or isinstance(prepare_fps, bool):
                raise ValueError("prepare_fps must be a number")
            if not (0 < float(prepare_fps) <= 240):
                raise ValueError("prepare_fps must be in (0, 240]")
            prepare_fps = float(prepare_fps)
        self.prepare_fps = prepare_fps
        self.prepare_crf = int(prepare_crf)
        if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("video preparation timeout must be a positive integer")
        self.timeout = timeout
        self.ffmpeg_binary = ffmpeg_binary
        self.ffprobe_binary = ffprobe_binary
        default_cache = (
            Path(tempfile.gettempdir())
            / f"mirage-visual-only-{getattr(os, 'getuid', lambda: 0)()}"
        )
        self.cache_dir = (
            Path(cache_dir).expanduser().resolve() if cache_dir else default_cache
        )
        self._memo: Dict[tuple[str, int, int, int, int], str] = {}
        self._provenance: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._tool_identity_cache: Optional[Dict[str, str]] = None

    @property
    def provenance(self) -> Dict[str, Dict[str, Any]]:
        """Return a copy of source-to-preparation provenance for this scorer."""
        with self._lock:
            return {key: dict(value) for key, value in self._provenance.items()}

    def _run_checked(
        self,
        command: list[str],
        *,
        label: str,
        timeout: Optional[int] = None,
    ) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout or self.timeout,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
            raise _command_error(label, command, exc) from exc

    def _tool_identities(self) -> Dict[str, str]:
        with self._lock:
            if self._tool_identity_cache is not None:
                return dict(self._tool_identity_cache)
        identities: Dict[str, str] = {}
        for name, binary in (
            ("ffmpeg", self.ffmpeg_binary),
            ("ffprobe", self.ffprobe_binary),
        ):
            resolved = shutil.which(binary)
            if resolved is None and Path(binary).is_file():
                resolved = str(Path(binary).resolve())
            if resolved is None:
                raise VideoPreparationError(
                    f"{name} executable was not found for visual-only video "
                    f"preparation: {binary!r}"
                )
            result = self._run_checked(
                [resolved, "-version"], label=f"{name} version probe", timeout=30
            )
            first_line = (result.stdout or result.stderr or "").splitlines()
            if not first_line:
                raise VideoPreparationError(
                    f"{name} -version returned no version text: {resolved}"
                )
            identities[f"{name}_path"] = resolved
            identities[f"{name}_version"] = first_line[0].strip()
        with self._lock:
            self._tool_identity_cache = dict(identities)
        return identities

    def _probe(self, path: Path, ffprobe_path: str) -> Dict[str, Any]:
        command = [
            ffprobe_path,
            "-v", "error",
            "-show_streams",
            "-show_format",
            "-of", "json",
            str(path),
        ]
        result = self._run_checked(command, label="ffprobe")
        try:
            payload = json.loads(result.stdout)
        except (TypeError, json.JSONDecodeError) as exc:
            raise VideoPreparationError(
                f"ffprobe returned invalid JSON for {path}: {exc}"
            ) from exc
        streams = payload.get("streams")
        if not isinstance(streams, list):
            raise VideoPreparationError(
                f"ffprobe output for {path} has no stream list"
            )
        return payload

    @staticmethod
    def _input_video_stream(probe: Dict[str, Any], path: Path) -> Dict[str, Any]:
        videos = [
            stream for stream in probe["streams"]
            if isinstance(stream, dict) and stream.get("codec_type") == "video"
        ]
        if not videos:
            raise VideoPreparationError(f"video input has no video stream: {path}")
        return videos[0]

    @staticmethod
    def _validate_visual_only_output(probe: Dict[str, Any], path: Path) -> None:
        streams = probe["streams"]
        if len(streams) != 1 or streams[0].get("codec_type") != "video":
            kinds = [
                stream.get("codec_type") if isinstance(stream, dict) else None
                for stream in streams
            ]
            raise VideoPreparationError(
                "visual-only output must contain exactly one video stream; "
                f"{path} contains {kinds!r}"
            )
        output_codec = str(streams[0].get("codec_name") or "").lower()
        if output_codec not in {"h264", "hevc"}:
            raise VideoPreparationError(
                "visual-only output uses an unsupported codec for guaranteed "
                f"caption removal: {output_codec!r} ({path})"
            )
        closed_captions = streams[0].get("closed_captions", 0)
        try:
            has_closed_captions = int(closed_captions) != 0
        except (TypeError, ValueError):
            has_closed_captions = bool(closed_captions)
        if has_closed_captions:
            raise VideoPreparationError(
                f"visual-only output still advertises closed captions: {path}"
            )

    @staticmethod
    def _bitstream_filter(codec_name: Any) -> Optional[str]:
        # CEA-608/708 captions are commonly carried in SEI NAL units rather
        # than as a separate subtitle stream.  Removing SEI ensures the judge
        # receives rendered pixels, not hidden caption payloads.
        codec = str(codec_name or "").lower()
        if codec == "h264":
            return "filter_units=remove_types=6"
        if codec == "hevc":
            return "filter_units=remove_types=39|40"
        return None

    def prepare(self, video_path: str) -> str:
        if self.policy == "container":
            # Preserve the historical pass-through behavior exactly.  In
            # particular, local vLLM tests and callers may supply ``file://``
            # URIs that are resolved later by the media backend.  Only the
            # fail-closed visual_only policy requires MIRAGE itself to resolve
            # and inspect a regular local file.
            return os.fspath(video_path)

        source = _local_video_path(video_path)

        stat = source.stat()
        memo_key = (
            str(source), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
            stat.st_ino,
        )
        with self._lock:
            memoized = self._memo.get(memo_key)
        if memoized and Path(memoized).is_file():
            return memoized

        tools = self._tool_identities()
        source_sha256 = _sha256_file(source)
        input_probe = self._probe(source, tools["ffprobe_path"])
        video_stream = self._input_video_stream(input_probe, source)
        bitstream_filter = self._bitstream_filter(video_stream.get("codec_name"))
        if bitstream_filter is None:
            raise VideoPreparationError(
                "visual_only cannot guarantee removal of in-band hidden caption "
                "payloads for video codec "
                f"{video_stream.get('codec_name')!r}; only H.264 and HEVC are "
                "accepted by the lossless remux policy"
            )
        cache_material = {
            "cache_version": VISUAL_ONLY_CACHE_VERSION,
            "policy": "visual_only",
            "source_path": str(source),
            "source_sha256": source_sha256,
            "ffmpeg_version": tools["ffmpeg_version"],
            "ffprobe_version": tools["ffprobe_version"],
            "bitstream_filter": bitstream_filter,
        }
        if self.prepare_fps is not None:
            # A re-encoded artifact must never share a cache key with the
            # lossless remux of the same source.
            cache_material["prepare_fps"] = self.prepare_fps
            cache_material["prepare_crf"] = self.prepare_crf
            cache_material["prepare_encoder"] = "libx264"
        cache_key = hashlib.sha256(
            json.dumps(cache_material, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source.stem)[:48] or "video"
        self.cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        output = self.cache_dir / f"{safe_stem}-{cache_key[:24]}.mp4"
        sidecar = output.with_suffix(".provenance.json")
        lock_path = output.with_suffix(".lock")

        with lock_path.open("a+") as lock_stream:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            provenance: Optional[Dict[str, Any]] = None
            if output.is_file() and sidecar.is_file():
                try:
                    candidate = json.loads(sidecar.read_text())
                    if (
                        candidate.get("schema_version") == 1
                        and candidate.get("operation")
                        == "visual_only_video_preparation"
                        and candidate.get("video_stream_policy") == "visual_only"
                        and candidate.get("source_path") == str(source)
                        and candidate.get("source_sha256") == source_sha256
                        and candidate.get("output_path") == str(output)
                        and candidate.get("provenance_path") == str(sidecar)
                        and candidate.get("output_stream_types") == ["video"]
                        and candidate.get("source_video_codec")
                        == video_stream.get("codec_name")
                        and candidate.get("bitstream_filter") == bitstream_filter
                        and candidate.get("cache_material") == cache_material
                        and candidate.get("output_sha256") == _sha256_file(output)
                    ):
                        output_probe = self._probe(output, tools["ffprobe_path"])
                        self._validate_visual_only_output(output_probe, output)
                        provenance = candidate
                except (OSError, ValueError, VideoPreparationError, json.JSONDecodeError):
                    provenance = None

            if provenance is None:
                temp_handle = tempfile.NamedTemporaryFile(
                    prefix=f".{safe_stem}-", suffix=".mp4",
                    dir=self.cache_dir, delete=False,
                )
                temp_output = Path(temp_handle.name)
                temp_handle.close()
                command = [
                    tools["ffmpeg_path"],
                    "-nostdin",
                    "-v", "error",
                    "-y",
                    "-i", str(source),
                    "-map", "0:v:0",
                    "-map_metadata", "-1",
                    "-map_chapters", "-1",
                    "-an", "-sn", "-dn",
                ]
                if self.prepare_fps is None:
                    command.extend(["-c:v", "copy", "-fflags", "+bitexact"])
                    if bitstream_filter:
                        command.extend(["-bsf:v", bitstream_filter])
                else:
                    # Re-encoding regenerates every frame, so no source SEI
                    # (and therefore no in-band caption payload) can survive;
                    # the bitstream filter is unnecessary here.
                    # A clip shorter than one sampling interval would decimate
                    # to zero frames and produce an empty file, so keep its
                    # first frame instead -- which is what the judge sees when
                    # it samples a sub-interval video at this rate anyway.
                    try:
                        duration = float(input_probe.get("format", {}).get("duration"))
                    except (TypeError, ValueError):
                        duration = None
                    if duration is not None and duration * self.prepare_fps < 1.0:
                        command.extend(["-frames:v", "1"])
                    else:
                        command.extend(["-vf", f"fps={self.prepare_fps}"])
                    command.extend([
                        "-c:v", "libx264",
                        "-preset", "veryfast",
                        "-crf", str(self.prepare_crf),
                        "-pix_fmt", "yuv420p",
                    ])
                command.extend(["-movflags", "+faststart", str(temp_output)])
                try:
                    try:
                        self._run_checked(command, label="ffmpeg visual-only remux")
                    except VideoPreparationError:
                        # A few sources tag colour_space/primaries/transfer as
                        # "reserved", which ffmpeg rejects when it builds the
                        # decode->filter graph, so every re-encode of them
                        # fails.  Copy the stream once while rewriting those
                        # SPS VUI fields to "unspecified" (2) -- the honest
                        # value, since the source never said -- then encode
                        # from the retagged copy.  Only reached on failure, so
                        # correctly tagged inputs are untouched.
                        if self.prepare_fps is None or not bitstream_filter:
                            raise
                        retag = temp_output.with_suffix(".retag.mp4")
                        meta = (
                            "h264_metadata" if "h264" in bitstream_filter
                            or str(video_stream.get("codec_name", "")).lower() == "h264"
                            else "hevc_metadata"
                        )
                        self._run_checked(
                            [
                                tools["ffmpeg_path"], "-nostdin", "-v", "error", "-y",
                                "-i", str(source), "-map", "0:v:0",
                                "-an", "-sn", "-dn", "-c:v", "copy",
                                "-bsf:v",
                                f"{bitstream_filter},{meta}=colour_primaries=2:"
                                "transfer_characteristics=2:matrix_coefficients=2",
                                str(retag),
                            ],
                            label="ffmpeg colour-tag normalisation",
                        )
                        try:
                            retag_command = list(command)
                            retag_command[retag_command.index(str(source))] = str(retag)
                            self._run_checked(
                                retag_command, label="ffmpeg visual-only remux (retagged)"
                            )
                        finally:
                            retag.unlink(missing_ok=True)
                    output_probe = self._probe(temp_output, tools["ffprobe_path"])
                    self._validate_visual_only_output(output_probe, temp_output)
                    final_stat = source.stat()
                    if (
                        final_stat.st_dev,
                        final_stat.st_ino,
                        final_stat.st_size,
                        final_stat.st_mtime_ns,
                        final_stat.st_ctime_ns,
                    ) != (
                        stat.st_dev,
                        stat.st_ino,
                        stat.st_size,
                        stat.st_mtime_ns,
                        stat.st_ctime_ns,
                    ):
                        raise VideoPreparationError(
                            f"video input changed during visual-only preparation: {source}"
                        )
                    output_sha256 = _sha256_file(temp_output)
                    os.replace(temp_output, output)
                    provenance = {
                        "schema_version": 1,
                        "operation": "visual_only_video_preparation",
                        "source_path": str(source),
                        "source_size": stat.st_size,
                        "source_mtime_ns": stat.st_mtime_ns,
                        "source_sha256": source_sha256,
                        "output_path": str(output),
                        "output_sha256": output_sha256,
                        "provenance_path": str(sidecar),
                        "video_stream_policy": "visual_only",
                        "preparation_mode": (
                            "lossless_remux" if self.prepare_fps is None
                            else f"reencode_fps_{self.prepare_fps:g}_crf_{self.prepare_crf}"
                        ),
                        "caption_removal_guarantee": (
                            (
                                "all separate non-video streams are unmapped; all "
                                "H.264/HEVC SEI NAL units are removed; ffprobe "
                                "reports one video stream and no closed captions"
                            )
                            if self.prepare_fps is None else
                            (
                                "all separate non-video streams are unmapped; the "
                                "video is fully re-encoded so no source SEI NAL "
                                "unit survives; ffprobe reports one video stream "
                                "and no closed captions. NOTE: this artifact is "
                                "lossy and frame-decimated, not a lossless remux "
                                "of the source"
                            )
                        ),
                        "input_stream_types": [
                            stream.get("codec_type")
                            for stream in input_probe["streams"]
                            if isinstance(stream, dict)
                        ],
                        "output_stream_types": ["video"],
                        "source_video_codec": video_stream.get("codec_name"),
                        "bitstream_filter": bitstream_filter,
                        "cache_material": cache_material,
                        **tools,
                    }
                    sidecar_temp = sidecar.with_name(
                        f".{sidecar.name}.{os.getpid()}.{threading.get_ident()}"
                    )
                    sidecar_temp.write_text(
                        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
                    )
                    os.replace(sidecar_temp, sidecar)
                except Exception:
                    try:
                        temp_output.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise

        logger.info(
            "visual-only video ready: source=%s output=%s source_sha256=%s "
            "output_sha256=%s provenance=%s",
            source, output, source_sha256,
            provenance["output_sha256"], sidecar,
        )
        with self._lock:
            self._memo[memo_key] = str(output)
            self._provenance[str(source)] = dict(provenance)
        return str(output)


def extract_audio(
    video_path: str,
    output_dir: str,
    format: str = "wav",
) -> Optional[str]:
    """Extract the audio track from a video file.

    Returns the path to the extracted audio file, or None if extraction fails.
    Results are cached so repeated calls for the same video skip re-extraction.
    """
    cached = _audio_cache.get(video_path)
    if cached is not None and os.path.exists(cached):
        return cached

    base = os.path.splitext(os.path.basename(video_path))[0]
    audio_path = os.path.join(output_dir, f"{base}.{format}")

    if os.path.exists(audio_path):
        _audio_cache[video_path] = audio_path
        return audio_path

    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le" if format == "wav" else "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        audio_path,
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            timeout=60,
        )
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        logger.warning("Audio extraction failed for %s: %s", video_path, e)
        return None

    _audio_cache[video_path] = audio_path
    return audio_path


def strip_audio(
    video_path: str,
    output_dir: str,
) -> Optional[str]:
    """Create a copy of a video file with the audio track removed.

    Returns the path to the vision-only video, or None if stripping fails.
    Uses ``-c:v copy`` to avoid re-encoding. Results are cached.
    """
    cached = _stripped_cache.get(video_path)
    if cached is not None and os.path.exists(cached):
        return cached

    base = os.path.splitext(os.path.basename(video_path))[0]
    stripped_path = os.path.join(output_dir, f"{base}_noaudio.mp4")

    if os.path.exists(stripped_path):
        _stripped_cache[video_path] = stripped_path
        return stripped_path

    os.makedirs(output_dir, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-an",
        "-c:v", "copy",
        stripped_path,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=60)
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        logger.warning("Audio stripping failed for %s: %s", video_path, e)
        return None

    _stripped_cache[video_path] = stripped_path
    return stripped_path


def load_for_modality(
    video_path: str,
    modality: str,
    output_dir: Optional[str] = None,
) -> Dict:
    """Load content appropriate for the given modality.

    Returns a dict with:
      - ``type``: "video" or "audio"
      - ``path``: path to the file to pass to the scorer

    For audio modalities, extracts the audio track into ``output_dir``.
    For video or "all" modalities, returns the original video path.
    """
    if modality in ("audio", "audio-speech", "audio-non-speech"):
        if output_dir is None:
            logger.warning("No output_dir for audio extraction from %s, falling back to video", video_path)
            return {"type": "video", "path": video_path}
        audio_path = extract_audio(video_path, output_dir)
        if audio_path is None:
            logger.warning("Audio extraction failed for %s, falling back to video", video_path)
            return {"type": "video", "path": video_path}
        return {"type": "audio", "path": audio_path}

    return {"type": "video", "path": video_path}
