"""Modality-specific data loading and preprocessing.

Extracts audio tracks from .mp4 files and routes content to the scorer
based on the requested modality. Audio extraction uses ffmpeg (subprocess).
"""

import logging
import os
import subprocess
from typing import Dict, Optional

logger = logging.getLogger(__name__)

_audio_cache: Dict[str, str] = {}
_stripped_cache: Dict[str, str] = {}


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
