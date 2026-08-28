import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mirage.decomposition import _decompose_one, decompose_claims_per_sentence
from mirage.prompts import DECOMP_PROMPT
from mirage.driver_common import (
    _build_output_filename,
    add_common_args,
    add_decomposition_report_entry,
    add_reference_decontextualization_report,
    decontextualize_reference_claim_groups,
    new_decomposition_report,
    parse_args_with_config,
    prepare_prediction_claim_views,
    write_outputs,
)


class _Completions:
    def __init__(self, text):
        self.text = text

    def create(self, **_kwargs):
        message = SimpleNamespace(content=self.text, reasoning_content=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class _FailingCompletions:
    def create(self, **_kwargs):
        raise RuntimeError("endpoint unavailable")


def _client_with_response(text):
    return SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions(text)),
    )


class _CapturingCompletions(_Completions):
    def __init__(self, text):
        super().__init__(text)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return super().create(**kwargs)


def test_prompt_override_is_explicit_and_default_prompt_is_unchanged():
    custom_completions = _CapturingCompletions('[{"claim": "Input."}]')
    custom_client = SimpleNamespace(
        chat=SimpleNamespace(completions=custom_completions)
    )
    assert _decompose_one(
        "Input.", custom_client, "model", 0.0, 100, "tester",
        prompt_text="Conservative input: [claim]",
    ) == ["Input."]
    assert custom_completions.requests[0]["messages"] == [
        {"role": "user", "content": "Conservative input: Input."}
    ]

    default_completions = _CapturingCompletions('[{"claim": "Input."}]')
    default_client = SimpleNamespace(
        chat=SimpleNamespace(completions=default_completions)
    )
    _decompose_one("Input.", default_client, "model", 0.0, 100, "tester")
    assert default_completions.requests[0]["messages"] == [
        {"role": "user", "content": DECOMP_PROMPT.replace("[claim]", "Input.")}
    ]

    with pytest.raises(ValueError, match="exactly one"):
        _decompose_one(
            "Input.", custom_client, "model", 0.0, 100, "tester",
            prompt_text="",
        )


def test_factual_empty_array_is_preserved_as_identity_only_under_explicit_opt_in(
    monkeypatch,
):
    monkeypatch.setattr("mirage.decomposition._DECOMP_MAX_RETRIES", 1)
    sentence = "Visitors should carry water during summer hikes."

    default, default_metadata = _decompose_one(
        sentence,
        _client_with_response("[]"),
        "model",
        0.0,
        100,
        "tester",
        return_metadata=True,
    )
    allowed, allowed_metadata = _decompose_one(
        sentence,
        _client_with_response("[]"),
        "model",
        0.0,
        100,
        "tester",
        return_metadata=True,
        preserve_empty_output_as_identity=True,
    )
    invalid, invalid_metadata = _decompose_one(
        sentence,
        _client_with_response('[{"not_claim": "ignored"}]'),
        "model",
        0.0,
        100,
        "tester",
        return_metadata=True,
        preserve_empty_output_as_identity=True,
    )

    assert default == invalid == [sentence]
    assert default_metadata["status"] == "fallback_parse_error"
    assert invalid_metadata["status"] == "fallback_parse_error"
    assert allowed == [sentence]
    assert allowed_metadata == {
        "api_called": True,
        "status": "parsed_empty_identity",
        "parse_attempted": True,
        "parse_success": True,
        "attempts": 1,
        "identity_output": True,
        "identity_fallback": False,
        "output_claims": [sentence],
    }


def test_identity_parse_is_distinct_from_identity_failure_fallback(monkeypatch):
    sentence = "A single atomic claim."
    parsed, parsed_metadata = _decompose_one(
        sentence,
        _client_with_response('[{"claim": "A single atomic claim."}]'),
        "model",
        0.0,
        100,
        "tester",
        return_metadata=True,
    )

    monkeypatch.setattr("mirage.decomposition._DECOMP_MAX_RETRIES", 1)
    fallback, fallback_metadata = _decompose_one(
        sentence,
        _client_with_response("not JSON"),
        "model",
        0.0,
        100,
        "tester",
        return_metadata=True,
    )
    api_fallback, api_fallback_metadata = _decompose_one(
        sentence,
        SimpleNamespace(
            chat=SimpleNamespace(completions=_FailingCompletions()),
        ),
        "model",
        0.0,
        100,
        "tester",
        return_metadata=True,
    )

    assert parsed == fallback == api_fallback == [sentence]
    assert parsed_metadata == {
        "api_called": True,
        "status": "parsed",
        "parse_attempted": True,
        "parse_success": True,
        "attempts": 1,
        "identity_output": True,
        "identity_fallback": False,
        "output_claims": [sentence],
    }
    assert fallback_metadata["status"] == "fallback_parse_error"
    assert fallback_metadata["parse_success"] is False
    assert fallback_metadata["identity_output"] is True
    assert fallback_metadata["identity_fallback"] is True
    assert api_fallback_metadata["status"] == "fallback_api_error"
    assert api_fallback_metadata["parse_attempted"] is False
    assert api_fallback_metadata["parse_success"] is None


def test_claim_parser_repairs_only_unescaped_quotes_inside_claim_value():
    sentence = (
        '- When I worked in an office, the radio wound me up… Very hard, " '
        'Two Eagle said.'
    )
    malformed = (
        '```json\n[\n    {"claim": "When I worked in an office, the radio '
        'wound me up… Very hard," Two Eagle said."}\n]\n```'
    )
    parsed, metadata = _decompose_one(
        sentence,
        _client_with_response(malformed),
        "model",
        0.0,
        1024,
        "tester",
        return_metadata=True,
    )

    assert parsed == [
        'When I worked in an office, the radio wound me up… Very hard," '
        'Two Eagle said.'
    ]
    assert metadata["status"] == "parsed"
    assert metadata["parse_repair"] == "escaped_unescaped_claim_quotes"
    assert metadata["response_parser"] == (
        "claim-json-v2-tolerant-unescaped-quotes"
    )


def test_claim_parser_repair_fails_closed_on_extra_object_fields(monkeypatch):
    monkeypatch.setattr("mirage.decomposition._DECOMP_MAX_RETRIES", 1)
    _, metadata = _decompose_one(
        "Input.",
        _client_with_response(
            '[{"claim": "Input with "quote".", "unsupported": true}]'
        ),
        "model",
        0.0,
        1024,
        "tester",
        return_metadata=True,
    )
    assert metadata["status"] == "fallback_parse_error"
    assert "parse_repair" not in metadata


def test_predecomposed_skip_has_no_api_or_parse_success(monkeypatch):
    monkeypatch.setattr("openai.OpenAI", lambda **_kwargs: object())

    claims, metadata = decompose_claims_per_sentence(
        ["Compound input."],
        [["First atomic claim.", "Second atomic claim."]],
        api_model="model",
        pre_decomposed_indices={0},
        return_metadata=True,
    )

    assert claims == [["First atomic claim.", "Second atomic claim."]]
    assert [call["status"] for call in metadata[0]["calls"]] == [
        "skipped_predecomposed",
        "skipped_predecomposed",
    ]
    assert all(call["api_called"] is False for call in metadata[0]["calls"])
    assert all(call["parse_attempted"] is False for call in metadata[0]["calls"])
    assert all(call["parse_success"] is None for call in metadata[0]["calls"])


def test_prediction_audit_contains_evidence_precision_and_fallback_status():
    args = SimpleNamespace(
        decompose_claims=True,
        api_model="model",
        api_base="http://judge/v1",
        temperature=0.0,
        decomp_max_tokens=100,
        decomp_concurrency=1,
    )
    decomposition_metadata = [{
        "sentence_index": 0,
        "calls": [{
            "claim_index": 0,
            "input_claim": "He won and celebrated.",
            "api_called": True,
            "status": "parsed",
            "parse_success": True,
            "attempts": 1,
            "identity_output": False,
            "identity_fallback": False,
            "output_claims": ["He won.", "He celebrated."],
        }],
    }]
    decontextualization_metadata = [{
        "sentence_index": 0,
        "calls": [
            {
                "claim_index": 0,
                "input_claim": "He won.",
                "api_called": True,
                "status": "parsed",
                "parse_success": True,
                "attempts": 1,
                "identity_output": False,
                "identity_fallback": False,
                "output_claims": ["Alex won."],
            },
            {
                "claim_index": 1,
                "input_claim": "He celebrated.",
                "api_called": True,
                "status": "fallback_parse_error",
                "parse_success": False,
                "attempts": 3,
                "identity_output": True,
                "identity_fallback": True,
                "output_claims": ["He celebrated."],
            },
        ],
    }]

    with patch(
        "mirage.decomposition.decompose_claims_per_sentence",
        side_effect=[
            ([['He won.', 'He celebrated.']], decomposition_metadata),
            (
                [["Alex won.", "He celebrated."]],
                [[
                    {"claim": "He won.", "decontextualized_claim": "Alex won."},
                    {
                        "claim": "He celebrated.",
                        "decontextualized_claim": "He celebrated.",
                    },
                ]],
                decontextualization_metadata,
            ),
        ],
    ):
        precision, evidence, entry = prepare_prediction_claim_views(
            args,
            ["He won and celebrated."],
            [["He won and celebrated."]],
            "Alex entered. He won and celebrated.",
            "decontextualize",
            return_audit=True,
            instance_id="topic-1",
        )

    assert evidence == [["He won.", "He celebrated."]]
    assert precision == [["Alex won.", "He celebrated."]]
    sentence = entry["sentences"][0]
    assert sentence["instance"] == "topic-1"
    assert sentence["sentence_index"] == 0
    assert sentence["input_sentence"] == "He won and celebrated."
    assert sentence["input_claims"] == ["He won and celebrated."]
    assert sentence["evidence_claims"] == ["He won.", "He celebrated."]
    assert sentence["precision_claims"] == ["Alex won.", "He celebrated."]
    assert sentence["decomposition"]["status"] == "parsed"
    assert sentence["decomposition"]["parse_success"] is True
    assert sentence["decontextualization"]["status"] == "mixed"
    assert sentence["decontextualization"]["parse_success"] is False
    assert sentence["decontextualization"]["identity_fallback"] is True


def test_metadata_unavailable_never_claims_parse_success():
    args = SimpleNamespace(decompose_claims=True)
    with patch(
        "mirage.driver_common.transform_claims_per_sentence",
        return_value=([["Atomic."]], None),
    ):
        _, _, entry = prepare_prediction_claim_views(
            args,
            ["Atomic."],
            [["Atomic."]],
            "Atomic.",
            "none",
            return_audit=True,
            instance_id="topic",
        )

    operation = entry["sentences"][0]["decomposition"]
    assert operation["status"] == "metadata_unavailable"
    assert operation["api_called"] is None
    assert operation["parse_success"] is None
    assert operation["identity_fallback"] is None


def test_reference_decontextualization_audit_records_calls_outputs_and_lineage():
    args = SimpleNamespace()
    input_claims = ["It happened then.", "No other details were reported."]
    output_groups = [
        ["The evacuation happened at 1:50.", "The evacuation happened downtown."],
        ["No other details were reported."],
    ]
    metadata = [
        {
            "sentence_index": 0,
            "calls": [{
                "claim_index": 0,
                "input_claim": input_claims[0],
                "api_called": True,
                "status": "parsed",
                "parse_attempted": True,
                "parse_success": True,
                "attempts": 1,
                "identity_output": False,
                "identity_fallback": False,
                "output_claims": output_groups[0],
            }],
        },
        {
            "sentence_index": 1,
            "calls": [{
                "claim_index": 0,
                "input_claim": input_claims[1],
                "api_called": True,
                "status": "fallback_parse_error",
                "parse_attempted": True,
                "parse_success": False,
                "attempts": 3,
                "identity_output": True,
                "identity_fallback": True,
                "output_claims": output_groups[1],
            }],
        },
    ]
    with patch(
        "mirage.driver_common.transform_claims_per_sentence",
        return_value=(output_groups, metadata),
    ) as transform:
        transformed, audit = decontextualize_reference_claim_groups(
            args,
            input_claims,
            "The evacuation report used an ambiguous time reference.",
            return_audit=True,
            instance_id="q29",
        )

    assert transformed == output_groups
    assert audit["input_claims"] == input_claims
    assert audit["output_claims"] == [
        "The evacuation happened at 1:50.",
        "The evacuation happened downtown.",
        "No other details were reported.",
    ]
    assert audit["scoring_claims"] == audit["output_claims"]
    assert audit["transformations"][0]["operation"]["status"] == "parsed"
    assert audit["transformations"][1]["operation"]["status"] == (
        "fallback_parse_error"
    )
    assert audit["transformations"][1]["operation"]["identity_fallback"] is True
    assert audit["output_occurrences"][1] == {
        "output_index": 1,
        "output_claim": "The evacuation happened downtown.",
        "input_claim_index": 0,
        "input_output_index": 1,
    }
    assert audit["lineage"][0] == {
        "output_claim": "The evacuation happened at 1:50.",
        "input_claim_indices": [0],
        "input_claims": ["It happened then."],
    }
    assert transform.call_args.kwargs["preserve_predecomposed"] is False
    assert transform.call_args.kwargs["return_metadata"] is True


def test_reference_audit_attached_before_prediction_entry_is_preserved():
    report = new_decomposition_report()
    reference_entry = {
        "instance": "topic",
        "requested": True,
        "input_context": "context",
        "input_claims": ["It happened."],
        "output_claims": ["The event happened."],
        "scoring_claims": ["The event happened."],
        "transformations": [],
        "output_occurrences": [],
        "lineage": [],
    }
    add_reference_decontextualization_report(report, "topic", reference_entry)
    add_decomposition_report_entry(report, {
        "instance": "topic",
        "decomposition_requested": False,
        "decontextualization_requested": False,
        "sentences": [],
    })

    assert report["schema_version"] == 1
    assert report["report_type"] == "prediction_claim_decomposition"
    assert report["instances"]["topic"]["reference_decontextualization"] is (
        reference_entry
    )


def test_decomposition_report_uses_sibling_output_name(tmp_path):
    report = new_decomposition_report()
    add_decomposition_report_entry(report, {
        "instance": "topic",
        "decomposition_requested": False,
        "decontextualization_requested": False,
        "sentences": [],
    })
    write_outputs(
        str(tmp_path),
        "/predictions/run.json",
        "reference",
        "api",
        "info_f1_scores",
        {"topic": {"precision": 1.0}},
        decomp_report=report,
    )

    assert (tmp_path / "run_reference_info_f1_scores_api.json").exists()
    audit_path = tmp_path / "run_reference_info_f1_scores_api_decomp_report.json"
    assert json.loads(audit_path.read_text())["schema_version"] == 1


def test_long_output_names_are_capped_deterministically_without_collisions():
    common_flags = {
        "aa_very_long_setting": "x" * 400,
        "precision_claim_context": "none",
        "recall_claim_context": "none",
    }
    first = _build_output_filename(
        "human-readable-prediction.json",
        "reference",
        "api",
        "info_f1_scores",
        extra_flags={**common_flags, "zz_tail": "first"},
    )
    repeated = _build_output_filename(
        "human-readable-prediction.json",
        "reference",
        "api",
        "info_f1_scores",
        extra_flags={**common_flags, "zz_tail": "first"},
    )
    second = _build_output_filename(
        "human-readable-prediction.json",
        "reference",
        "api",
        "info_f1_scores",
        extra_flags={**common_flags, "zz_tail": "second"},
    )

    assert first == repeated
    assert first != second
    assert first.split("_cfg-")[0] == second.split("_cfg-")[0]
    assert first.startswith("human-readable-prediction_reference_info_f1_scores_api")
    assert len(first.encode("utf-8")) <= 180
    assert "_cfg-" in first
    for suffix in (
        "_claim_verdicts.json",
        "_dedup_report.json",
        "_decomp_report.json",
    ):
        sidecar = first.removesuffix(".json") + suffix
        assert len(sidecar.encode("utf-8")) < 255


def test_short_output_name_remains_fully_descriptive():
    name = _build_output_filename(
        "preds.json",
        "reference",
        "api",
        "info_f1_scores",
        extra_flags={"deduplicate_claims": "exact"},
    )
    assert name == (
        "preds_reference_info_f1_scores_api_"
        "deduplicate_claims-exact.json"
    )


def test_config_decomposition_true_can_be_disabled_from_cli(tmp_path, monkeypatch):
    config_path = tmp_path / "settings.json"
    config_path.write_text(json.dumps({
        "decompose_claims": True,
        "dump_decompositions": True,
    }))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr(
        "sys.argv",
        ["test", "--config", str(config_path), "--no-decompose_claims"],
    )

    args = parse_args_with_config(parser)

    assert args.decompose_claims is False
    assert args.dump_decompositions is True
    assert "--no-decompose_claims" in parser.format_help()


@pytest.mark.parametrize(
    "driver",
    [
        "infof1_ragtime.py",
        "citef1_ragtime.py",
        "infof1_microvent.py",
        "citef1_microvent.py",
        "infof1_wikivideo.py",
        "citef1_wikivideo.py",
    ],
)
def test_active_drivers_persist_decomposition_report(driver):
    source = (Path(__file__).resolve().parents[1] / driver).read_text()
    assert "new_decomposition_report" in source
    assert "decomp_report=" in source
    tree = ast.parse(source)
    attachment_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "add_reference_decontextualization_report"
    ]
    assert attachment_calls, driver
