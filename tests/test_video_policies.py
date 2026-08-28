import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage.data_loader import VideoPreparationError, VideoStreamPreparer
from mirage.driver_common import (
    claim_verification_prompts,
    resolve_video_stream_policy,
    resolve_video_verification_policy,
    video_policy_output_flags,
)
from mirage.metrics import citef1 as cite_metric
from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT,
    STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT,
    STRICT_VISUAL_VERIFICATION_USER_PROMPT,
)


def _fake_tools():
    return {
        "ffmpeg_path": "/fake/ffmpeg",
        "ffmpeg_version": "ffmpeg fake-1",
        "ffprobe_path": "/fake/ffprobe",
        "ffprobe_version": "ffprobe fake-1",
    }


def _install_fake_media_tools(monkeypatch, preparer, source, *, codec="h264"):
    commands = []

    monkeypatch.setattr(preparer, "_tool_identities", _fake_tools)

    def probe(path, _ffprobe):
        if Path(path) == source:
            return {
                "streams": [
                    {"codec_type": "video", "codec_name": codec},
                    {"codec_type": "audio", "codec_name": "aac"},
                    {"codec_type": "subtitle", "codec_name": "mov_text"},
                    {"codec_type": "data", "codec_name": "bin_data"},
                ]
            }
        return {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": codec,
                    "closed_captions": 0,
                }
            ]
        }

    def run(command, *, label, timeout=None):
        commands.append(list(command))
        output = Path(command[-1])
        output.write_bytes(b"visual-only:" + source.read_bytes())
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(preparer, "_probe", probe)
    monkeypatch.setattr(preparer, "_run_checked", run)
    return commands


def test_container_policy_is_exact_compatibility_passthrough():
    value = "file:///a/path/that/the/backend/will/mock.mp4"
    assert VideoStreamPreparer("container").prepare(value) == value


def test_visual_only_cache_is_content_addressed_probed_and_auditable(
    monkeypatch, tmp_path,
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"container-with-audio-and-captions")
    cache = tmp_path / "cache"
    preparer = VideoStreamPreparer("visual_only", cache_dir=str(cache))
    commands = _install_fake_media_tools(monkeypatch, preparer, source)

    output = Path(preparer.prepare(str(source)))

    assert output.is_file()
    assert output.parent == cache.resolve()
    assert output.name.startswith("source-")
    assert len(output.stem.rsplit("-", 1)[-1]) == 24
    assert len(commands) == 1
    command = commands[0]
    assert command[command.index("-map") + 1] == "0:v:0"
    assert all(flag in command for flag in ("-an", "-sn", "-dn"))
    assert command[command.index("-bsf:v") + 1] == "filter_units=remove_types=6"

    sidecar = output.with_suffix(".provenance.json")
    record = json.loads(sidecar.read_text())
    assert record["video_stream_policy"] == "visual_only"
    assert record["output_path"] == str(output)
    assert record["provenance_path"] == str(sidecar)
    assert record["input_stream_types"] == ["video", "audio", "subtitle", "data"]
    assert record["output_stream_types"] == ["video"]
    assert record["cache_material"]["cache_version"] == 2
    assert record["bitstream_filter"] == "filter_units=remove_types=6"
    assert preparer.provenance[str(source.resolve())]["output_sha256"] == record[
        "output_sha256"
    ]

    # The in-process memo must never invoke ffmpeg again.
    assert preparer.prepare(str(source)) == str(output)
    assert len(commands) == 1

    # A fresh process-equivalent preparer validates and reuses the sidecar;
    # cache reuse must not depend on the in-memory memo.
    fresh = VideoStreamPreparer("visual_only", cache_dir=str(cache))
    fresh_commands = _install_fake_media_tools(monkeypatch, fresh, source)
    assert fresh.prepare(str(source)) == str(output)
    assert fresh_commands == []


def test_visual_only_cache_avoids_basename_and_stale_content_collisions(
    monkeypatch, tmp_path,
):
    cache = tmp_path / "cache"
    outputs = []
    for dirname, payload in (("one", b"first"), ("two", b"second")):
        source = tmp_path / dirname / "same.mp4"
        source.parent.mkdir()
        source.write_bytes(payload)
        preparer = VideoStreamPreparer("visual_only", cache_dir=str(cache))
        _install_fake_media_tools(monkeypatch, preparer, source)
        outputs.append(preparer.prepare(str(source)))
    assert outputs[0] != outputs[1]

    source = tmp_path / "one" / "same.mp4"
    source.write_bytes(b"changed-content-and-size")
    preparer = VideoStreamPreparer("visual_only", cache_dir=str(cache))
    _install_fake_media_tools(monkeypatch, preparer, source)
    refreshed = preparer.prepare(str(source))
    assert refreshed not in outputs


def test_visual_only_rejects_codec_without_proven_caption_removal(
    monkeypatch, tmp_path,
):
    source = tmp_path / "av1.mp4"
    source.write_bytes(b"av1")
    preparer = VideoStreamPreparer("visual_only", cache_dir=str(tmp_path / "cache"))
    commands = _install_fake_media_tools(monkeypatch, preparer, source, codec="av1")

    with pytest.raises(VideoPreparationError, match="cannot guarantee removal"):
        preparer.prepare(str(source))
    assert commands == []


def test_visual_only_ffmpeg_failure_has_no_container_fallback(monkeypatch, tmp_path):
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"broken")
    preparer = VideoStreamPreparer("visual_only", cache_dir=str(tmp_path / "cache"))
    monkeypatch.setattr(preparer, "_tool_identities", _fake_tools)
    monkeypatch.setattr(
        preparer,
        "_probe",
        lambda path, _ffprobe: {
            "streams": [{"codec_type": "video", "codec_name": "h264"}]
        },
    )
    monkeypatch.setattr(
        preparer,
        "_run_checked",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            VideoPreparationError("synthetic ffmpeg failure")
        ),
    )

    with pytest.raises(VideoPreparationError, match="synthetic ffmpeg failure"):
        preparer.prepare(str(source))
    assert list((tmp_path / "cache").glob("*.mp4")) == []


def test_visual_only_invalid_probe_output_fails_closed(monkeypatch, tmp_path):
    source = tmp_path / "captions.mp4"
    source.write_bytes(b"captions")
    cache = tmp_path / "cache"
    preparer = VideoStreamPreparer("visual_only", cache_dir=str(cache))
    monkeypatch.setattr(preparer, "_tool_identities", _fake_tools)

    def probe(path, _ffprobe):
        if Path(path) == source:
            return {"streams": [{"codec_type": "video", "codec_name": "hevc"}]}
        return {
            "streams": [
                {"codec_type": "video", "codec_name": "hevc", "closed_captions": 1}
            ]
        }

    def run(command, *, label, timeout=None):
        Path(command[-1]).write_bytes(b"still-captioned")
        return SimpleNamespace(stdout="", stderr="")

    monkeypatch.setattr(preparer, "_probe", probe)
    monkeypatch.setattr(preparer, "_run_checked", run)

    with pytest.raises(VideoPreparationError, match="still advertises closed captions"):
        preparer.prepare(str(source))
    assert list(cache.glob("*.mp4")) == []


def test_strict_visual_prompt_policy_is_binary_and_context_aware():
    text_system, _, video_system, video_user = claim_verification_prompts(
        "none", "strict_visual"
    )
    assert text_system == CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
    assert video_system == STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT
    assert video_user == STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT
    assert "[PUT_CONTEXT_HERE]" not in video_user
    assert "audio" in video_system
    assert "hidden captions" in video_system
    assert "every material factual element" in video_system
    assert "yes or no" in video_system

    _, _, _, contextual_user = claim_verification_prompts("full", "strict_visual")
    assert contextual_user == STRICT_VISUAL_VERIFICATION_USER_PROMPT
    assert "[PUT_CONTEXT_HERE]" in contextual_user


def test_video_policy_resolution_defaults_and_output_provenance():
    defaults = SimpleNamespace()
    assert resolve_video_stream_policy(defaults) == "container"
    assert resolve_video_verification_policy(defaults) == "default"
    assert video_policy_output_flags(defaults) == {}

    active = SimpleNamespace(
        video_stream_policy="visual_only",
        video_verification_policy="strict_visual",
    )
    assert video_policy_output_flags(active) == {
        "video_stream_policy": "visual_only",
        "video_verification_policy": "strict_visual",
    }


@pytest.mark.parametrize("task", ["microvent", "wikivideo"])
def test_active_collection_configs_persist_visual_only_audit_cache(task):
    config = json.loads(Path(f"configs/{task}_collection.json").read_text())
    assert config["video_stream_policy"] == "visual_only"
    assert config["video_verification_policy"] == "strict_visual"
    assert config["video_preparation_cache_dir"] == (
        f"outputs/{task}/visual_only_cache"
    )
    assert config["collection_modality"] == "video"

    reference = json.loads(Path(f"configs/{task}_reference.json").read_text())
    assert reference.get("video_stream_policy", "container") == "container"
    assert reference.get("video_verification_policy", "default") == "default"


def test_cite_collection_strict_visual_policy_reaches_vlm_prompts(
    monkeypatch, tmp_path,
):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"media")
    captured = {}

    class FakeScorer:
        model_name = "API"

        @property
        def video_preparation_provenance(self):
            return {
                str(source.resolve()): {
                    "video_stream_policy": "visual_only",
                    "source_sha256": "1" * 64,
                    "output_path": "/cache/source.mp4",
                    "output_sha256": "2" * 64,
                    "provenance_path": "/cache/source.provenance.json",
                }
            }

    monkeypatch.setattr(cite_metric, "create_scorer", lambda *args, **kwargs: FakeScorer())

    def fake_score(**kwargs):
        captured.update(kwargs)
        return 1.0, [
            {
                "claim": kwargs["hypothesis_claims"][0],
                "supported": True,
                "decision_trace": [],
            }
        ]

    monkeypatch.setattr(cite_metric, "score_claims_collection", fake_score)
    result = cite_metric.judge_inference_vlm(
        predicted_claims=[[{"claim": "visible fact", "citations": ["s"]}]],
        predicted_contexts=[""],
        scorer="API",
        return_all_judgments=True,
        collection_source_paths=[{"s": str(source)}],
        video_verification_policy="strict_visual",
    )

    assert result[0]["precision"] == 1.0
    assert captured["system_prompt"] == STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT
    assert captured["user_prompt"] == STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT
    preparation = result[0]["precision_judgments"][0]["source_judgments"][0][
        "video_preparation"
    ]
    assert preparation["provenance_path"] == "/cache/source.provenance.json"


def test_cite_collection_rejects_unknown_video_policy():
    with pytest.raises(ValueError, match="video_verification_policy"):
        cite_metric.judge_inference_vlm(
            predicted_claims=[],
            predicted_contexts=[],
            scorer="API",
            video_verification_policy="maybe",
        )
