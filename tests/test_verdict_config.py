"""Regression tests for binary-verdict CLI and output provenance plumbing."""

import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mirage import prompts
from mirage.driver_common import (
    _build_output_filename,
    add_common_args,
    parse_args_with_config,
    resolve_model_config,
    resolve_verdict_logits_mode,
    resolve_verdict_method,
    verdict_output_flags,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DRIVERS = [
    "infof1.py",
    "infof1_magmar.py",
    "infof1_microvent.py",
    "infof1_ragtime.py",
    "infof1_wikivideo.py",
    "citef1.py",
    "citef1_magmar.py",
    "citef1_microvent.py",
    "citef1_ragtime.py",
    "citef1_wikivideo.py",
]
OFFICIAL_CONFIGS = sorted(
    path for path in (REPO_ROOT / "configs").glob("*.json")
    if not path.name.startswith("vlm_config")
)
ACTIVE_HOSTED_CONFIG_NAMES = {
    "ragtime_api.json",
    "ragtime_reference.json",
    "ragtime_collection.json",
    "microvent_reference.json",
    "microvent_collection.json",
    "wikivideo_reference.json",
    "wikivideo_collection.json",
}


def _common_args(*argv):
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    return parser.parse_args(list(argv))


def _model_args(
    model_name, *, verdict_method="auto", retries=2, verdict_token_ids=None,
    verdict_logits_mode="forced_pair",
):
    return SimpleNamespace(
        model_name=model_name,
        verdict_method=verdict_method,
        verdict_max_retries=retries,
        verdict_token_ids=verdict_token_ids,
        verdict_logits_mode=verdict_logits_mode,
        model_path="/models/clue",
        lora_path="/models/clue-lora",
        api_base="http://localhost:8000/v1",
        api_model="test-model",
        api_key="dummy",
        temperature=0.0,
        max_tokens=10,
        enable_thinking=False,
        fps=1.0,
        stream=False,
        collection_modality=None,
    )


def test_common_cli_defaults_to_auto_with_two_retries():
    args = _common_args()

    assert args.verdict_method == "auto"
    assert args.verdict_max_retries == 2
    assert args.verdict_logits_mode == "forced_pair"
    assert resolve_verdict_method(args) == "generated_token"
    assert resolve_verdict_logits_mode(args) == "forced_pair"


@pytest.mark.parametrize("model_name", ["clue", "CLUE", "clue_api", "CLUE_API"])
def test_auto_resolves_clue_backends_to_native(model_name):
    assert resolve_verdict_method(_model_args(model_name)) == "native"


@pytest.mark.parametrize("model_name", ["qwen_7b", "qwen_3_5", "api", "qwen3_omni"])
def test_auto_resolves_prompt_backends_to_generated_token(model_name):
    assert resolve_verdict_method(_model_args(model_name)) == "generated_token"


@pytest.mark.parametrize("method", ["generated_token", "logits"])
def test_explicit_verdict_method_is_preserved(method):
    assert resolve_verdict_method(
        _model_args("api", verdict_method=method)
    ) == method


def test_negative_retry_count_is_rejected_by_cli():
    with pytest.raises(SystemExit):
        _common_args("--verdict_max_retries", "-1")


@pytest.mark.parametrize("bad_value", [-1, 1.5, True])
def test_invalid_retry_count_is_rejected_from_config(tmp_path, monkeypatch, bad_value):
    config_path = tmp_path / "invalid-verdict.json"
    config_path.write_text(json.dumps({"verdict_max_retries": bad_value}))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr("sys.argv", ["test", "--config", str(config_path)])

    with pytest.raises(SystemExit):
        parse_args_with_config(parser)


def test_config_values_load_and_cli_can_override_them(tmp_path, monkeypatch):
    config_path = tmp_path / "verdict.json"
    config_path.write_text(json.dumps({
        "verdict_method": "generated_token",
        "verdict_max_retries": 4,
        "verdict_logits_mode": "forced_pair",
    }))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr(
        "sys.argv",
        [
            "test", "--config", str(config_path),
            "--verdict_method", "logits",
            "--verdict_logits_mode", "top_logprobs",
        ],
    )

    args = parse_args_with_config(parser)

    assert args.verdict_method == "logits"
    assert args.verdict_max_retries == 4
    assert args.verdict_logits_mode == "top_logprobs"


def test_verdict_token_ids_load_from_config_and_cli_json(tmp_path, monkeypatch):
    config_path = tmp_path / "verdict-token-ids.json"
    config_path.write_text(json.dumps({
        "verdict_method": "logits",
        "verdict_token_ids": {"no": 2083, "yes": 9405},
    }))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr("sys.argv", ["test", "--config", str(config_path)])

    args = parse_args_with_config(parser)

    assert args.verdict_token_ids == {"yes": 9405, "no": 2083}
    assert _common_args(
        "--verdict_token_ids", '{"yes": 11, "no": 22}'
    ).verdict_token_ids == {"yes": 11, "no": 22}


@pytest.mark.parametrize(
    "bad_mapping",
    [
        {},
        {"yes": 1},
        {"yes": 1, "no": 2, "maybe": 3},
        {"yes": True, "no": 2},
        {"yes": 1.5, "no": 2},
        {"yes": "1", "no": 2},
        {"yes": -1, "no": 2},
        {"yes": 2, "no": 2},
    ],
)
def test_invalid_verdict_token_id_mapping_is_rejected_from_config(
    tmp_path, monkeypatch, bad_mapping,
):
    config_path = tmp_path / "invalid-token-ids.json"
    config_path.write_text(json.dumps({"verdict_token_ids": bad_mapping}))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr("sys.argv", ["test", "--config", str(config_path)])

    with pytest.raises(SystemExit):
        parse_args_with_config(parser)


@pytest.mark.parametrize(
    "raw_value",
    ["not-json", "[]", '{"yes": 1}', '{"yes": 1, "no": false}'],
)
def test_invalid_verdict_token_id_mapping_is_rejected_from_cli(raw_value):
    with pytest.raises(SystemExit):
        _common_args("--verdict_token_ids", raw_value)


@pytest.mark.parametrize(
    ("model_name", "expected_method"),
    [
        ("qwen_72b", "generated_token"),
        ("qwen_7b", "generated_token"),
        ("qwen_3_5", "generated_token"),
        ("unknown_local", "generated_token"),
        ("qwen3_omni", "generated_token"),
        ("api", "generated_token"),
        ("clue", "native"),
        ("clue_api", "native"),
    ],
)
def test_resolve_model_config_propagates_resolved_verdict_to_every_backend(
    model_name, expected_method,
):
    _, _, api_config, unli_config = resolve_model_config(_model_args(model_name))

    assert api_config["verdict_method"] == expected_method
    assert api_config["verdict_max_retries"] == 2
    if model_name == "clue":
        assert unli_config["verdict_method"] == "native"
        assert unli_config["verdict_max_retries"] == 2


def test_resolve_model_config_propagates_structured_token_ids_to_api():
    args = _model_args(
        "api",
        verdict_method="logits",
        verdict_token_ids={"yes": 9405, "no": 2083},
    )

    _, _, api_config, _ = resolve_model_config(args)

    assert api_config["verdict_token_ids"] == {"yes": 9405, "no": 2083}


def test_resolve_model_config_propagates_logits_extraction_mode():
    args = _model_args(
        "api", verdict_method="logits", verdict_logits_mode="top_logprobs"
    )

    _, _, api_config, _ = resolve_model_config(args)

    assert api_config["verdict_logits_mode"] == "top_logprobs"


def test_verdict_output_flags_and_filename_use_resolved_values():
    args = _model_args("clue_api", retries=3)

    flags = verdict_output_flags(args)
    assert flags == {
        "verdict_method": "native",
        "verdict_max_retries": 3,
        "verdict_logits_mode": "forced_pair",
    }

    filename = _build_output_filename(
        "predictions.json",
        "reference",
        "clue_api",
        "info_f1_scores",
        extra_flags=flags,
    )
    assert "verdict_method-native" in filename
    assert "verdict_max_retries-3" in filename
    assert "verdict_logits_mode-forced_pair" in filename


def test_token_id_output_provenance_is_compact_and_stable():
    args = _model_args(
        "api",
        verdict_method="logits",
        verdict_token_ids={"no": 2083, "yes": 9405},
    )

    flags = verdict_output_flags(args)
    assert flags["verdict_token_ids"] == "yes9405-no2083"
    filename = _build_output_filename(
        "predictions.json",
        "reference",
        "api",
        "info_f1_scores",
        extra_flags=flags,
    )
    assert "verdict_token_ids-yes9405-no2083" in filename
    assert "{" not in filename


def test_all_evaluation_drivers_add_verdict_flags_to_output_provenance():
    for driver in DRIVERS:
        source = (REPO_ROOT / driver).read_text()
        tree = ast.parse(source, filename=driver)
        imported_names = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "mirage.driver_common"
            for alias in node.names
        }
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "verdict_output_flags"
        ]

        assert "verdict_output_flags" in imported_names, driver
        assert calls, driver


def test_official_configs_pin_generated_token_verdicts():
    """Prompt-based judges pin generated_token; CLUE pins its native verdict.

    CLUE returns its own calibrated probability, so forcing generated_token would
    discard the very signal it exists to provide. `auto` is what resolves to
    "native" for clue/clue_api (see resolve_verdict_method), which is why the CLUE
    configs pin `auto` rather than a literal "native".
    """
    assert OFFICIAL_CONFIGS
    for config_path in OFFICIAL_CONFIGS:
        config = json.loads(config_path.read_text())
        if str(config.get("model_name", "")).lower() in {"clue", "clue_api"}:
            assert config["verdict_method"] == "auto", config_path.name
            continue
        assert config["verdict_method"] == "generated_token", config_path.name
        assert config["verdict_max_retries"] == 2, config_path.name


def test_clue_configs_resolve_to_the_native_verdict():
    """Guard the resolution itself, not just the literal string in the file."""
    import argparse

    from mirage.driver_common import resolve_verdict_method

    clue_configs = [p for p in OFFICIAL_CONFIGS
                    if str(json.loads(p.read_text()).get("model_name", "")).lower()
                    in {"clue", "clue_api"}]
    assert clue_configs, "expected shipped CLUE configs"
    for config_path in clue_configs:
        config = json.loads(config_path.read_text())
        args = argparse.Namespace(verdict_method=config["verdict_method"],
                                  model_name=config["model_name"])
        assert resolve_verdict_method(args) == "native", config_path.name


def test_active_hosted_configs_pin_validated_top_logprobs_path():
    for name in ACTIVE_HOSTED_CONFIG_NAMES:
        config_path = REPO_ROOT / "configs" / name
        config = json.loads(config_path.read_text())
        assert config["verdict_logits_mode"] == "top_logprobs", name
        assert config["stream"] is False, name


def test_binary_prompts_require_one_lowercase_token_without_legacy_tags():
    prompt_names = [
        "MULTI_VIDEO_VERIFICATION_SYSTEM_PROMPT",
        "MULTI_VIDEO_VERIFICATION_USER_PROMPT",
        "CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT",
        "CITATION_VERIFICATION_TEXT_USER_PROMPT",
        "CITATION_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT",
        "CITATION_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT",
        "CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT",
        "CLAIM_VERIFICATION_VIDEOS_USER_PROMPT",
        "CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT",
        "CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT",
        "CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT",
        "CLAIM_VERIFICATION_TEXT_USER_PROMPT",
        "CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT",
        "CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT",
        "RAGTIME_NUGGET_VERIFICATION_TEXT_SYSTEM_PROMPT",
        "RAGTIME_NUGGET_VERIFICATION_TEXT_USER_PROMPT",
        "RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT",
        "RAGTIME_NUGGET_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT",
        "CLAIM_EQUIVALENCE_SYSTEM_PROMPT",
        "CLAIM_EQUIVALENCE_USER_PROMPT",
    ]

    for name in prompt_names:
        value = getattr(prompts, name)
        assert "exactly one lowercase token" in value.lower(), name
        assert "<response>" not in value, name

    # Semantic deduplication intentionally keeps its number-or-no protocol.
    assert "claim number or 'no'" in prompts.CLAIM_DEDUP_USER_PROMPT
