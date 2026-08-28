"""Driver-level source preparation tests for WikiVideo and MAGMaR."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage.driver_common import SourceIdResolutionError


def _write_json(path: Path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def _task_files(
    tmp_path,
    *,
    instance_id="topic",
    missing_gold=False,
    videos_as_mapping=True,
):
    media_root = tmp_path / "media"
    media_root.mkdir()
    supported_media = media_root / "nested" / "abc123.webm"
    supported_media.parent.mkdir()
    supported_media.write_bytes(b"supported")
    unattributed_media = media_root / "unattributed.mov"
    if not missing_gold:
        unattributed_media.write_bytes(b"unattributed")

    prediction = {
        instance_id: {
            "prediction": "A fire started on April 15.",
            "sentences": ["A fire started on April 15."],
            "claims": [["The fire started on April 15."]],
            "citations": [[
                "/submitter/machine/videos/abc123.mp4",
                "abc123",
                "unknown-source.mp4",
            ]],
        },
    }
    videos = (
        {
            "abc123": {"anon_scale_id": "metadata-not-a-path"},
            "unattributed": {"anon_scale_id": "also-metadata"},
        }
        if videos_as_mapping
        else ["abc123", "unattributed"]
    )
    reference = {
        instance_id: {
            "article": "The fire started on April 15.",
            "title": "Example Topic",
            "videos": videos,
            "claims_to_supporting_videos": {
                "The fire started on April 15.": {
                    "supporting_videos": ["abc123"],
                    "videos_modalities": {"abc123": ["video"]},
                },
            },
        },
    }
    prediction_path = _write_json(tmp_path / "prediction.json", prediction)
    reference_path = _write_json(tmp_path / "reference.json", reference)
    return prediction_path, reference_path, media_root, supported_media, unattributed_media


def _args(prediction, reference, media_root, output_dir):
    return SimpleNamespace(
        prediction=prediction,
        reference=reference,
        video_dir=str(media_root),
        output_dir=str(output_dir),
        eval_type="collection",
        model_name="mock",
        source_id_aliases={},
        deduplicate_claims="none",
        decompose_claims=False,
        dump_claim_verdicts=False,
        citation_evidence_mode="independent",
        window_size=100,
        max_claims=None,
    )


def _patch_common_driver_dependencies(monkeypatch, module, args):
    monkeypatch.setattr(module, "parse_args", lambda: args)
    monkeypatch.setattr(
        module,
        "resolve_model_config",
        lambda _args: ("text-mock", "video-mock", None, None),
    )
    monkeypatch.setattr(module, "resolve_claim_context_modes", lambda _args: ("none", "none"))
    monkeypatch.setattr(module, "write_outputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "claim_context_output_flags", lambda _args: {})
    monkeypatch.setattr(module, "verdict_output_flags", lambda _args: {})


@pytest.mark.parametrize("module_name", ["citef1_wikivideo", "citef1_magmar"])
def test_cite_drivers_prepare_canonical_maps_and_separate_local_paths(
    monkeypatch,
    tmp_path,
    module_name,
):
    module = importlib.import_module(module_name)
    instance_id = "topic" if module_name.endswith("wikivideo") else "1"
    prediction, reference, media_root, supported_media, unattributed_media = (
        _task_files(
            tmp_path,
            instance_id=instance_id,
            videos_as_mapping=module_name.endswith("wikivideo"),
        )
    )
    args = _args(prediction, reference, media_root, tmp_path / "outputs")
    captured = {}

    class CapturingCiteF1:
        def compute(self, **kwargs):
            captured.update(kwargs)
            return [{"precision": 1.0, "recall": 1.0, "f1": 1.0}]

    _patch_common_driver_dependencies(monkeypatch, module, args)
    monkeypatch.setattr(module, "CiteF1", CapturingCiteF1)

    module.main()

    occurrence = captured["pred_claims_to_videos"][0][0]
    assert occurrence["citations"] == ["abc123", "unknown-source"]
    assert captured["pred_videos_to_sentences"][0] == {
        "abc123": [{
            "occurrence_id": f"{instance_id}:s0",
            "sentence_index": 0,
            "sentence": "A fire started on April 15.",
        }],
        "unknown-source": [{
            "occurrence_id": f"{instance_id}:s0",
            "sentence_index": 0,
            "sentence": "A fire started on April 15.",
        }],
    }
    assert captured["ref_claims_to_videos"][0] == {
        "The fire started on April 15.": ["abc123"],
    }
    assert captured["ref_videos_to_claims"][0] == {
        "abc123": ["The fire started on April 15."],
    }
    source_paths = captured["collection_source_paths"][0]
    assert source_paths == {
        "abc123": str(supported_media.resolve()),
        "unattributed": str(unattributed_media.resolve()),
    }
    assert "unknown-source" not in source_paths


@pytest.mark.parametrize("module_name", ["infof1_wikivideo", "infof1_magmar"])
def test_info_drivers_use_full_ordered_gold_collection_not_support_union(
    monkeypatch,
    tmp_path,
    module_name,
):
    module = importlib.import_module(module_name)
    instance_id = "topic" if module_name.endswith("wikivideo") else "1"
    prediction, reference, media_root, supported_media, unattributed_media = (
        _task_files(
            tmp_path,
            instance_id=instance_id,
            videos_as_mapping=module_name.endswith("wikivideo"),
        )
    )
    args = _args(prediction, reference, media_root, tmp_path / "outputs")
    captured = {}

    class CapturingInfoF1:
        def compute(self, **kwargs):
            captured.update(kwargs)
            return [{"precision": 1.0, "recall": 1.0, "f1": 1.0}]

    _patch_common_driver_dependencies(monkeypatch, module, args)
    monkeypatch.setattr(
        module,
        "resolve_verification_strategies",
        lambda _args: ("full_text", "full_text"),
    )
    monkeypatch.setattr(module, "verification_strategy_output_flags", lambda _args: {})
    monkeypatch.setattr(module, "InfoF1", CapturingInfoF1)

    module.main()

    assert captured["relevant_videos"] == [[
        str(supported_media.resolve()),
        str(unattributed_media.resolve()),
    ]]
    assert "metadata-not-a-path" not in captured["relevant_videos"][0]
    assert captured["reference_claims"] == [["The fire started on April 15."]]


@pytest.mark.parametrize(
    "module_name",
    [
        "citef1_wikivideo",
        "citef1_magmar",
        "infof1_wikivideo",
        "infof1_magmar",
    ],
)
def test_collection_drivers_fail_when_required_gold_media_is_missing(
    monkeypatch,
    tmp_path,
    module_name,
):
    module = importlib.import_module(module_name)
    instance_id = "topic" if module_name.endswith("wikivideo") else "1"
    prediction, reference, media_root, _, _ = _task_files(
        tmp_path,
        instance_id=instance_id,
        missing_gold=True,
        videos_as_mapping=module_name.endswith("wikivideo"),
    )
    args = _args(prediction, reference, media_root, tmp_path / "outputs")
    _patch_common_driver_dependencies(monkeypatch, module, args)
    if module_name.startswith("infof1"):
        monkeypatch.setattr(
            module,
            "resolve_verification_strategies",
            lambda _args: ("full_text", "full_text"),
        )

    with pytest.raises(SourceIdResolutionError, match="unattributed"):
        module.main()


@pytest.mark.parametrize(
    "module_name",
    [
        "citef1_wikivideo",
        "citef1_magmar",
        "infof1_wikivideo",
        "infof1_magmar",
    ],
)
def test_drivers_fail_fast_on_support_outside_authoritative_collection(
    monkeypatch,
    tmp_path,
    module_name,
):
    module = importlib.import_module(module_name)
    instance_id = "topic" if module_name.endswith("wikivideo") else "10"
    prediction, reference, media_root, _, _ = _task_files(
        tmp_path,
        instance_id=instance_id,
        videos_as_mapping=module_name.endswith("wikivideo"),
    )
    reference_data = json.loads(Path(reference).read_text(encoding="utf-8"))
    reference_data[instance_id]["claims_to_supporting_videos"] = {
        "A stale claim.": {"supporting_videos": ["old-pool-source"]},
    }
    _write_json(Path(reference), reference_data)
    args = _args(prediction, reference, media_root, tmp_path / "outputs")
    _patch_common_driver_dependencies(monkeypatch, module, args)

    with pytest.raises(SourceIdResolutionError) as exc_info:
        module.main()

    message = str(exc_info.value)
    assert repr(instance_id) in message
    assert "old-pool-source" in message
    assert "outside" in message


def _wikivideo_gist_files(tmp_path):
    sentences = [
        "The repeated fact appears first.",
        "The repeated fact appears again, with a second fact.",
        "A third fact appears last.",
    ]
    prediction = {
        "topic": {
            "prediction": " ".join(sentences),
            "sentences": sentences,
            "claims": [
                ["Repeated claim."],
                ["Repeated claim.", "Second retained claim."],
                ["Omitted predicted claim."],
            ],
            "citations": [["source-a"], ["source-b"], ["source-c"]],
        },
    }
    reference = {
        "topic": {
            "article": "Reference one. Reference two. Reference omitted.",
            "videos": {
                "source-a": {},
                "source-b": {},
                "source-c": {},
            },
            "claims_to_supporting_videos": {
                "Reference one.": {"supporting_videos": ["source-a"]},
                "Reference two.": {"supporting_videos": ["source-b"]},
                "Omitted reference claim.": {"supporting_videos": ["source-c"]},
            },
        },
    }
    return (
        _write_json(tmp_path / "prediction.json", prediction),
        _write_json(tmp_path / "reference.json", reference),
        sentences,
    )


def test_wikivideo_info_max_claims_truncates_post_dedup_aligned_views(
    monkeypatch,
    tmp_path,
):
    module = importlib.import_module("infof1_wikivideo")
    prediction, reference, sentences = _wikivideo_gist_files(tmp_path)
    args = _args(prediction, reference, tmp_path, tmp_path / "outputs")
    args.eval_type = "reference"
    args.deduplicate_claims = "exact"
    args.max_claims = 2
    captured = {}
    written = {}

    class CapturingInfoF1:
        def compute(self, **kwargs):
            captured.update(kwargs)
            return [{"precision": 1.0, "recall": 1.0, "f1": 1.0}]

    _patch_common_driver_dependencies(monkeypatch, module, args)
    monkeypatch.setattr(
        module, "resolve_claim_context_modes", lambda _args: ("sentence", "sentence")
    )
    monkeypatch.setattr(
        module,
        "resolve_verification_strategies",
        lambda _args: ("paired", "claim_window"),
    )
    monkeypatch.setattr(module, "verification_strategy_output_flags", lambda _args: {})
    monkeypatch.setattr(module, "InfoF1", CapturingInfoF1)
    monkeypatch.setattr(
        module,
        "write_outputs",
        lambda *positional, **keywords: written.update(keywords),
    )

    module.main()

    # Gist truncation follows decomposition/deduplication, and every retained
    # precision hypothesis keeps the source sentence from its exact occurrence.
    assert captured["predicted_claims"] == [[
        "Repeated claim.",
        "Second retained claim.",
    ]]
    assert captured["predicted_claim_contexts"] == [[sentences[0], sentences[1]]]
    assert captured["recall_evidence_claims"] == [[
        "Repeated claim.",
        "Second retained claim.",
    ]]

    # As in the RAGTIME/MicroVent drivers, max_claims caps claim views rather
    # than rewriting the full prediction or its sentence-window evidence.
    assert captured["predictions"] == [" ".join(sentences)]
    assert captured["predicted_sentences"] == [sentences]
    assert captured["recall_evidence_sentences"] == [sentences]

    assert captured["reference_claims"] == [["Reference one.", "Reference two."]]
    assert captured["precision_evidence_claims"] == [[
        "Reference one.",
        "Reference two.",
    ]]
    assert captured["reference_claim_contexts"] == [[
        "Reference one.",
        "Reference two.",
    ]]
    assert written["extra_flags"]["max_claims"] == 2


def test_wikivideo_cite_max_claims_preserves_occurrences_and_caps_reference_maps(
    monkeypatch,
    tmp_path,
):
    module = importlib.import_module("citef1_wikivideo")
    prediction, reference, sentences = _wikivideo_gist_files(tmp_path)
    args = _args(prediction, reference, tmp_path, tmp_path / "outputs")
    args.eval_type = "reference"
    args.deduplicate_claims = "exact"
    args.max_claims = 2
    captured = {}
    written = {}

    class CapturingCiteF1:
        def compute(self, **kwargs):
            captured.update(kwargs)
            return [{"precision": 1.0, "recall": 1.0, "f1": 1.0}]

    _patch_common_driver_dependencies(monkeypatch, module, args)
    monkeypatch.setattr(
        module, "resolve_claim_context_modes", lambda _args: ("sentence", "none")
    )
    monkeypatch.setattr(module, "CiteF1", CapturingCiteF1)
    monkeypatch.setattr(
        module,
        "write_outputs",
        lambda *positional, **keywords: written.update(keywords),
    )

    module.main()

    occurrences = captured["pred_claims_to_videos"][0]
    assert occurrences == [
        {
            "claim_id": "topic:s0:c0",
            "claim": "Repeated claim.",
            "sentence_index": 0,
            "claim_index": 0,
            "citations": ["source-a"],
            "sentence": sentences[0],
        },
        {
            "claim_id": "topic:s1:c1",
            "claim": "Second retained claim.",
            "sentence_index": 1,
            "claim_index": 1,
            "citations": ["source-b"],
            "sentence": sentences[1],
        },
    ]

    # Cite Recall still searches the complete prediction, matching the other
    # task drivers; gist mode caps claim hypotheses and the reference denominator.
    assert captured["pred_videos_to_sentences"] == [{
        "source-a": [{
            "occurrence_id": "topic:s0",
            "sentence_index": 0,
            "sentence": sentences[0],
        }],
        "source-b": [{
            "occurrence_id": "topic:s1",
            "sentence_index": 1,
            "sentence": sentences[1],
        }],
        "source-c": [{
            "occurrence_id": "topic:s2",
            "sentence_index": 2,
            "sentence": sentences[2],
        }],
    }]
    assert captured["ref_claims_to_videos"] == [{
        "Reference one.": ["source-a"],
        "Reference two.": ["source-b"],
    }]
    assert captured["ref_videos_to_claims"] == [{
        "source-a": ["Reference one."],
        "source-b": ["Reference two."],
    }]
    assert written["extra_flags"]["max_claims"] == 2
