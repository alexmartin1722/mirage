"""Regression tests for configurable claim context and its safe defaults.

Claim context describes where the hypothesis claim originated.  It is not the
reference, cited source, or other verification evidence.  These tests keep
that distinction explicit so a future refactor cannot silently put a target
claim back into the judge's evidence boundary.
"""

import argparse
import ast
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mirage.driver_common import (
    _build_output_filename,
    add_common_args,
    build_claim_occurrences,
    build_claim_contexts,
    claim_context_output_flags,
    claim_verification_prompts,
    decontextualize_claim_mapping_with_lineage,
    parse_args_with_config,
    prepare_prediction_claim_views,
    resolve_claim_context_modes,
    transform_claims_per_sentence,
)
from mirage.metrics.citef1 import (
    judge_inference_llm as judge_cite_llm,
    judge_inference_vlm as judge_cite_vlm,
)
from mirage.metrics.infof1 import (
    judge_inference_llm as judge_info_llm,
    judge_inference_vlm as judge_info_vlm,
)
from mirage.prompts import (
    CITATION_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    CITATION_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CITATION_VERIFICATION_TEXT_USER_PROMPT,
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_TEXT_USER_PROMPT,
)


def _common_args(*argv):
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    return parser.parse_args(list(argv))


def test_common_cli_defaults_both_directions_to_no_context():
    args = _common_args()

    assert args.claim_context == "none"
    assert args.precision_claim_context is None
    assert args.recall_claim_context is None
    assert resolve_claim_context_modes(args) == ("none", "none")


@pytest.mark.parametrize("mode", ["none", "full", "sentence", "decontextualize"])
def test_shared_claim_context_mode_remains_configurable(mode):
    args = _common_args("--claim_context", mode)

    assert resolve_claim_context_modes(args) == (mode, mode)


def test_direction_specific_context_modes_override_shared_mode_independently():
    args = _common_args(
        "--claim_context", "full",
        "--precision_claim_context", "sentence",
        "--recall_claim_context", "decontextualize",
    )

    assert resolve_claim_context_modes(args) == ("sentence", "decontextualize")


def test_context_modes_load_from_config_and_cli_can_override_them(tmp_path, monkeypatch):
    config_path = tmp_path / "context.json"
    config_path.write_text(json.dumps({
        "claim_context": "full",
        "precision_claim_context": "sentence",
        "recall_claim_context": "full",
    }))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr(
        "sys.argv",
        ["test", "--config", str(config_path), "--recall_claim_context", "none"],
    )

    args = parse_args_with_config(parser)

    assert resolve_claim_context_modes(args) == ("sentence", "none")


def test_shared_cli_mode_does_not_supersede_direction_modes_pinned_by_config(
    tmp_path, monkeypatch,
):
    config_path = tmp_path / "official-style.json"
    config_path.write_text(json.dumps({
        "precision_claim_context": "none",
        "recall_claim_context": "none",
    }))
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    monkeypatch.setattr(
        "sys.argv",
        ["test", "--config", str(config_path), "--claim_context", "full"],
    )

    args = parse_args_with_config(parser)

    assert resolve_claim_context_modes(args) == ("none", "none")


def test_partial_programmatic_namespace_has_safe_fallback_and_direction_precedence():
    assert resolve_claim_context_modes(SimpleNamespace()) == ("none", "none")
    args = SimpleNamespace(
        claim_context=None,
        precision_claim_context="full",
        recall_claim_context=None,
    )
    assert resolve_claim_context_modes(args) == ("full", "none")


def test_effective_direction_modes_are_available_for_output_provenance():
    args = SimpleNamespace(
        claim_context="sentence",
        precision_claim_context="none",
        recall_claim_context="full",
    )

    assert claim_context_output_flags(args) == {
        "precision_claim_context": "none",
        "recall_claim_context": "full",
    }

    filename = _build_output_filename(
        "predictions.json",
        "reference",
        "api",
        "info_f1_scores",
        extra_flags=claim_context_output_flags(args),
    )
    assert "precision_claim_context-none" in filename
    assert "recall_claim_context-full" in filename


def test_official_evaluation_configs_pin_safe_context_modes_explicitly():
    repo_root = Path(__file__).resolve().parents[1]
    config_names = [
        "magmar_api.json",
        "magmar_collection.json",
        "magmar_reference.json",
        "microvent_collection.json",
        "microvent_reference.json",
        "ragtime_api.json",
        "wikivideo_api.json",
        "wikivideo_collection.json",
        "wikivideo_reference.json",
    ]

    for name in config_names:
        config = json.loads((repo_root / "configs" / name).read_text())
        assert config["precision_claim_context"] == "none", name
        assert config["recall_claim_context"] == "none", name


def test_no_context_and_decontextualize_materialize_empty_verification_context():
    claims = ["claim one", "claim two"]

    assert build_claim_contexts("none", claims, "whole source") == ""
    assert build_claim_contexts("decontextualize", claims, "whole source") == ""


def test_full_and_sentence_context_materialization_is_explicit_and_aligned():
    claims = ["claim one", "claim two"]
    sentences = ["Origin sentence one.", "Origin sentence two."]

    assert build_claim_contexts("full", claims, "whole source") == "whole source"
    assert build_claim_contexts("sentence", claims, "whole source", sentences) == sentences

    with pytest.raises(ValueError, match="align with claims"):
        build_claim_contexts("sentence", claims, "whole source", sentences[:1])


def test_prompt_family_tracks_whether_auxiliary_context_is_present():
    none_prompts = claim_verification_prompts("none")
    decontext_prompts = claim_verification_prompts("decontextualize")
    sentence_prompts = claim_verification_prompts("sentence")
    full_prompts = claim_verification_prompts("full")

    assert none_prompts[:2] == (
        CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    )
    assert decontext_prompts == none_prompts
    assert sentence_prompts[:2] == (
        CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
        CLAIM_VERIFICATION_TEXT_USER_PROMPT,
    )
    assert full_prompts == sentence_prompts


def test_info_core_defaults_to_no_auxiliary_context_in_both_directions():
    calls = []

    def record_strategy(**kwargs):
        calls.append(kwargs)
        return 0.0

    with (
        patch("mirage.metrics.infof1.create_scorer", return_value=object()),
        patch("mirage.metrics.infof1._score_with_strategy", side_effect=record_strategy),
    ):
        judge_info_llm(
            predicted_claims=[["predicted claim"]],
            predicted_contexts=["WHOLE PREDICTION"],
            reference_claims=[["reference claim"]],
            reference_contexts=["WHOLE REFERENCE"],
            eval_type="reference",
            scorer="mock",
        )

    assert len(calls) == 2
    precision_call, recall_call = calls
    assert precision_call["hypothesis_context"] == ""
    assert precision_call["reference_context"] == "WHOLE REFERENCE"
    assert precision_call["system_prompt"] == CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
    assert precision_call["user_prompt"] == CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
    assert recall_call["hypothesis_context"] == ""
    assert recall_call["reference_context"] == "WHOLE PREDICTION"
    assert recall_call["system_prompt"] == CLAIM_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
    assert recall_call["user_prompt"] == CLAIM_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT


def test_info_core_keeps_explicit_direction_contexts_separate_from_evidence():
    calls = []

    def record_strategy(**kwargs):
        calls.append(kwargs)
        return 0.0

    with (
        patch("mirage.metrics.infof1.create_scorer", return_value=object()),
        patch("mirage.metrics.infof1._score_with_strategy", side_effect=record_strategy),
    ):
        judge_info_llm(
            predicted_claims=[["predicted claim"]],
            predicted_contexts=["WHOLE PREDICTION EVIDENCE"],
            reference_claims=[["reference claim"]],
            reference_contexts=["WHOLE REFERENCE EVIDENCE"],
            eval_type="reference",
            scorer="mock",
            predicted_claim_contexts=[["predicted origin sentence"]],
            reference_claim_contexts=[["reference origin sentence"]],
        )

    precision_call, recall_call = calls
    assert precision_call["hypothesis_context"] == ["predicted origin sentence"]
    assert precision_call["reference_context"] == "WHOLE REFERENCE EVIDENCE"
    assert recall_call["hypothesis_context"] == ["reference origin sentence"]
    assert recall_call["reference_context"] == "WHOLE PREDICTION EVIDENCE"


def test_info_core_warns_that_clue_ignores_auxiliary_context_by_direction(caplog):
    calls = []

    def record_strategy(**kwargs):
        calls.append(kwargs)
        return 0.0

    clue = SimpleNamespace(model_name="CLUE")
    with (
        caplog.at_level(logging.WARNING, logger="mirage.metrics.infof1"),
        patch("mirage.metrics.infof1.create_scorer", return_value=clue),
        patch("mirage.metrics.infof1._score_with_strategy", side_effect=record_strategy),
    ):
        judge_info_llm(
            predicted_claims=[["predicted claim"]],
            predicted_contexts=["prediction evidence"],
            reference_claims=[["reference claim"]],
            reference_contexts=["reference evidence"],
            eval_type="reference",
            scorer="CLUE_API",
            predicted_claim_contexts=[["predicted origin sentence"]],
            reference_claim_contexts=["whole reference origin"],
        )

    warning_text = "\n".join(caplog.messages).lower()
    assert "clue" in warning_text
    assert "precision" in warning_text
    assert "recall" in warning_text
    assert "auxiliary claim context" in warning_text
    assert "ignore" in warning_text
    assert len(calls) == 2  # Warnings do not suppress either judgment.


def test_info_core_does_not_warn_for_empty_clue_context(caplog):
    clue = SimpleNamespace(model_name="CLUE")
    with (
        caplog.at_level(logging.WARNING, logger="mirage.metrics.infof1"),
        patch("mirage.metrics.infof1.create_scorer", return_value=clue),
        patch("mirage.metrics.infof1._score_with_strategy", return_value=0.0),
    ):
        judge_info_llm(
            predicted_claims=[["predicted claim"]],
            predicted_contexts=["prediction evidence"],
            reference_claims=[["reference claim"]],
            reference_contexts=["reference evidence"],
            eval_type="reference",
            scorer="CLUE",
        )

    assert not any("auxiliary claim context" in message.lower() for message in caplog.messages)


def test_info_collection_precision_warns_when_clue_ignores_context(caplog):
    clue = SimpleNamespace(model_name="CLUE")
    with (
        caplog.at_level(logging.WARNING, logger="mirage.metrics.infof1"),
        patch("mirage.metrics.infof1.create_scorer", return_value=clue),
        patch("mirage.metrics.infof1.score_claims_collection", return_value=0.0),
    ):
        judge_info_vlm(
            predicted_claims=[["predicted claim"]],
            predicted_contexts=["prediction"],
            reference_videos=[["video.mp4"]],
            scorer="CLUE_API",
            predicted_claim_contexts=[["origin sentence"]],
        )

    warning_text = "\n".join(caplog.messages).lower()
    assert "clue" in warning_text
    assert "precision" in warning_text
    assert "auxiliary claim context" in warning_text
    assert "ignore" in warning_text


def _capture_cite_contexts(
    *,
    occurrences=None,
    reference_claims=None,
    predicted_sources_to_sentences=None,
    precision_claim_context="none",
    recall_claim_context="none",
    precision_only=False,
):
    precision_calls = []
    recall_calls = []

    def record_precision(**kwargs):
        precision_calls.append(kwargs)
        return 0.0, []

    def record_recall(**kwargs):
        recall_calls.append(kwargs)
        return 0.0

    with (
        patch(
            "mirage.metrics.citef1.create_scorer",
            return_value=SimpleNamespace(model_name="mock"),
        ),
        patch(
            "mirage.metrics.citef1._score_reference_precision",
            side_effect=record_precision,
        ),
        patch(
            "mirage.metrics.citef1._score_citation_recall",
            side_effect=record_recall,
        ),
    ):
        judge_cite_llm(
            predicted_claims=[occurrences or []],
            predicted_contexts=["WHOLE PREDICTION"],
            predicted_videos_to_sentences=[predicted_sources_to_sentences or {}],
            reference_claims=[reference_claims or {}],
            reference_contexts=["WHOLE REFERENCE"],
            reference_videos_to_claims=[{"source-a": ["source-supported claim"]}],
            eval_type="reference",
            scorer="mock",
            precision_only=precision_only,
            precision_claim_context=precision_claim_context,
            recall_claim_context=recall_claim_context,
        )

    return precision_calls, recall_calls


def test_cite_core_defaults_to_no_auxiliary_context_in_both_directions():
    occurrences = [{
        "claim_id": "q:s0:c0",
        "claim": "predicted claim",
        "sentence": "Predicted origin sentence.",
        "citations": ["source-a"],
    }]
    precision_calls, recall_calls = _capture_cite_contexts(
        occurrences=occurrences,
        reference_claims={"reference claim": ["source-a"]},
        predicted_sources_to_sentences={"source-a": ["Cited prediction sentence."]},
    )

    assert precision_calls[0]["hypothesis_context"] == ""
    assert precision_calls[0]["system_prompt"] == (
        CITATION_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
    )
    assert precision_calls[0]["user_prompt"] == (
        CITATION_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
    )
    assert recall_calls[0]["hypothesis_context"] == ""
    assert recall_calls[0]["system_prompt"] == (
        CITATION_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
    )
    assert recall_calls[0]["user_prompt"] == (
        CITATION_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
    )


def test_cite_precision_sentence_context_uses_each_exact_claim_occurrence():
    occurrences = [
        {
            "claim_id": "q:s0:c0",
            "claim": "repeated claim",
            "sentence": "First occurrence and its local details.",
            "citations": ["source-a"],
        },
        {
            "claim_id": "q:s1:c0",
            "claim": "repeated claim",
            "sentence": "Second occurrence in a different sentence.",
            "citations": ["source-a"],
        },
    ]

    precision_calls, _ = _capture_cite_contexts(
        occurrences=occurrences,
        precision_claim_context="sentence",
        precision_only=True,
    )

    assert precision_calls[0]["hypothesis_context"] == [
        "First occurrence and its local details.",
        "Second occurrence in a different sentence.",
    ]
    assert precision_calls[0]["system_prompt"] == CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT
    assert precision_calls[0]["user_prompt"] == CITATION_VERIFICATION_TEXT_USER_PROMPT


@pytest.mark.parametrize(
    ("mode", "expected_context"),
    [
        ("none", ""),
        ("decontextualize", ""),
        ("sentence", ["reference claim"]),
        ("full", "WHOLE REFERENCE"),
    ],
)
def test_cite_recall_context_always_comes_from_reference_side(mode, expected_context):
    _, recall_calls = _capture_cite_contexts(
        reference_claims={"reference claim": ["source-a"]},
        predicted_sources_to_sentences={"source-a": ["Cited prediction sentence."]},
        recall_claim_context=mode,
    )

    assert recall_calls[0]["hypothesis_context"] == expected_context
    assert recall_calls[0]["hypothesis_context"] != "WHOLE PREDICTION"
    assert recall_calls[0]["sentences_from_prediction"] == [[{
        "source_id": "source-a",
        "occurrences": ["Cited prediction sentence."],
    }]]


def test_cite_core_warns_that_clue_ignores_requested_context_modes(caplog):
    clue = SimpleNamespace(model_name="CLUE")
    with (
        caplog.at_level(logging.WARNING, logger="mirage.metrics.citef1"),
        patch("mirage.metrics.citef1.create_scorer", return_value=clue),
        patch("mirage.metrics.citef1._score_reference_precision", return_value=(0.0, [])),
        patch("mirage.metrics.citef1._score_citation_recall", return_value=0.0),
    ):
        judge_cite_llm(
            predicted_claims=[[{
                "claim_id": "q:s0:c0",
                "claim": "predicted claim",
                "sentence": "Predicted origin sentence.",
                "citations": ["source-a"],
            }]],
            predicted_contexts=["whole prediction"],
            predicted_videos_to_sentences=[{"source-a": ["Cited sentence."]}],
            reference_claims=[{"reference claim": ["source-a"]}],
            reference_contexts=["whole reference"],
            reference_videos_to_claims=[{"source-a": ["reference claim"]}],
            eval_type="reference",
            scorer="CLUE_API",
            precision_claim_context="sentence",
            recall_claim_context="full",
        )

    warning_text = "\n".join(caplog.messages).lower()
    assert "clue" in warning_text
    assert "precision_claim_context='sentence'" in warning_text
    assert "recall_claim_context='full'" in warning_text
    assert "ignored" in warning_text


def test_cite_core_does_not_warn_for_clue_supported_context_modes(caplog):
    clue = SimpleNamespace(model_name="CLUE")
    with (
        caplog.at_level(logging.WARNING, logger="mirage.metrics.citef1"),
        patch("mirage.metrics.citef1.create_scorer", return_value=clue),
        patch("mirage.metrics.citef1._score_reference_precision", return_value=(0.0, [])),
        patch("mirage.metrics.citef1._score_citation_recall", return_value=0.0),
    ):
        judge_cite_llm(
            predicted_claims=[[]],
            predicted_contexts=["prediction"],
            predicted_videos_to_sentences=[{}],
            reference_claims=[{}],
            reference_contexts=["reference"],
            reference_videos_to_claims=[{}],
            eval_type="reference",
            scorer="CLUE",
            precision_claim_context="none",
            recall_claim_context="decontextualize",
        )

    assert not any("claim_context" in message.lower() for message in caplog.messages)


def test_cite_collection_precision_warns_when_clue_ignores_sentence_context(caplog):
    clue = SimpleNamespace(model_name="CLUE")
    with (
        caplog.at_level(logging.WARNING, logger="mirage.metrics.citef1"),
        patch("mirage.metrics.citef1.create_scorer", return_value=clue),
        patch("mirage.metrics.citef1.os.path.exists", return_value=False),
    ):
        judge_cite_vlm(
            predicted_claims=[[{
                "claim_id": "q:s0:c0",
                "claim": "predicted claim",
                "sentence": "Predicted origin sentence.",
                "citations": [],
            }]],
            predicted_contexts=["prediction"],
            scorer="CLUE_API",
            precision_claim_context="sentence",
        )

    warning_text = "\n".join(caplog.messages).lower()
    assert "clue" in warning_text
    assert "precision_claim_context='sentence'" in warning_text
    assert "ignored" in warning_text


@pytest.mark.parametrize(
    "mode_arg",
    [
        {"precision_claim_context": "unsafe-typo"},
        {"recall_claim_context": "unsafe-typo"},
    ],
)
def test_cite_invalid_context_mode_fails_before_scorer_construction(mode_arg):
    with patch("mirage.metrics.citef1.create_scorer") as create_scorer:
        with pytest.raises(ValueError, match="claim_context"):
            judge_cite_llm(
                predicted_claims=[[]],
                predicted_contexts=["prediction"],
                predicted_videos_to_sentences=[{}],
                reference_claims=[{}],
                reference_contexts=["reference"],
                reference_videos_to_claims=[{}],
                eval_type="reference",
                scorer="mock",
                **mode_arg,
            )
    create_scorer.assert_not_called()


def test_occurrence_builder_preserves_originating_sentence_for_cite_context():
    occurrences, _ = build_claim_occurrences(
        "q",
        [["claim one"], ["claim two"]],
        [["source-a"], ["source-b"]],
        sentences=["Origin sentence one.", "Origin sentence two."],
    )

    assert [occurrence["sentence"] for occurrence in occurrences] == [
        "Origin sentence one.",
        "Origin sentence two.",
    ]


def test_decontextualize_mode_transforms_only_precision_prediction_view():
    args = SimpleNamespace(decompose_claims=False)
    raw_claims = [["He won the race."]]

    with patch(
        "mirage.driver_common.transform_claims_per_sentence",
        return_value=[["Alex won the race."]],
    ) as transform:
        precision_view, recall_evidence_view = prepare_prediction_claim_views(
            args,
            ["He won the race."],
            raw_claims,
            "Alex entered the race. He won the race.",
            "decontextualize",
        )

    assert precision_view == [["Alex won the race."]]
    assert recall_evidence_view == raw_claims
    assert transform.call_args.kwargs["decontextualize"] is True


def test_transform_claims_calls_real_decontextualizer_with_full_origin_text():
    args = SimpleNamespace(
        api_model="judge-model",
        api_base="http://judge/v1",
        temperature=0.0,
        decomp_max_tokens=256,
        decomp_concurrency=4,
    )
    transformed = [["Alex won the race."]]
    provenance = [[{
        "claim": "He won the race.",
        "decontextualized_claim": "Alex won the race.",
    }]]

    with patch(
        "mirage.decomposition.decompose_claims_per_sentence",
        return_value=(transformed, provenance),
    ) as decompose:
        result = transform_claims_per_sentence(
            args,
            ["He won the race."],
            [["He won the race."]],
            "Alex entered the race. He won the race.",
            decontextualize=True,
        )

    assert result == transformed
    assert decompose.call_args.kwargs["decontextualize"] is True
    assert decompose.call_args.kwargs["prediction_text"] == (
        "Alex entered the race. He won the race."
    )


def test_reference_decontextualization_preserves_values_and_original_lineage():
    args = SimpleNamespace()
    with patch(
        "mirage.driver_common.transform_claims_per_sentence",
        return_value=[["Alex won."], ["Alex celebrated."]],
    ):
        transformed, lineage = decontextualize_claim_mapping_with_lineage(
            args,
            {
                "He won.": ["source-a"],
                "He celebrated.": ["source-b"],
            },
            "Alex won and celebrated.",
        )

    assert transformed == {
        "Alex won.": ["source-a"],
        "Alex celebrated.": ["source-b"],
    }
    assert lineage == {
        "Alex won.": ["He won."],
        "Alex celebrated.": ["He celebrated."],
    }


def test_reference_mapping_audit_retains_colliding_input_lineage_and_scoring_view():
    args = SimpleNamespace()
    transformed_groups = [["Alex won."], ["Alex won."]]
    metadata = [
        {
            "sentence_index": index,
            "calls": [{
                "claim_index": 0,
                "input_claim": input_claim,
                "api_called": True,
                "status": "parsed",
                "parse_attempted": True,
                "parse_success": True,
                "attempts": 1,
                "identity_output": False,
                "identity_fallback": False,
                "output_claims": ["Alex won."],
            }],
        }
        for index, input_claim in enumerate(("He won.", "The runner won."))
    ]
    with patch(
        "mirage.driver_common.transform_claims_per_sentence",
        return_value=(transformed_groups, metadata),
    ):
        transformed, lineage, audit = decontextualize_claim_mapping_with_lineage(
            args,
            {
                "He won.": ["source-a"],
                "The runner won.": ["source-b"],
            },
            "Alex was the runner.",
            return_audit=True,
            instance_id="topic",
        )

    assert transformed == {"Alex won.": ["source-a", "source-b"]}
    assert lineage == {"Alex won.": ["He won.", "The runner won."]}
    assert audit["output_claims"] == ["Alex won.", "Alex won."]
    assert audit["scoring_claims"] == ["Alex won."]
    assert audit["lineage"] == [{
        "output_claim": "Alex won.",
        "input_claim_indices": [0, 1],
        "input_claims": ["He won.", "The runner won."],
    }]


@pytest.mark.parametrize(
    "driver_name",
    [
        "citef1.py",
        "citef1_magmar.py",
        "citef1_multivent.py",
        "citef1_ragtime.py",
        "citef1_wikivideo.py",
    ],
)
def test_bundled_cite_drivers_forward_real_sentences_to_occurrence_builder(driver_name):
    repo_root = Path(__file__).resolve().parents[1]
    tree = ast.parse((repo_root / driver_name).read_text())
    builder_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_claim_occurrences"
    ]

    assert builder_calls, driver_name
    for call in builder_calls:
        sentence_args = [keyword for keyword in call.keywords if keyword.arg == "sentences"]
        assert sentence_args, driver_name
        assert not isinstance(sentence_args[0].value, ast.Constant), driver_name


@pytest.mark.parametrize(
    "driver_name",
    [
        "infof1.py",
        "infof1_magmar.py",
        "infof1_multivent.py",
        "infof1_ragtime.py",
        "infof1_wikivideo.py",
    ],
)
def test_bundled_info_drivers_forward_direction_isolated_evidence(driver_name):
    repo_root = Path(__file__).resolve().parents[1]
    tree = ast.parse((repo_root / driver_name).read_text())
    compute_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "compute"
    ]
    required = {
        "precision_evidence_claims",
        "precision_evidence_sentences",
        "recall_evidence_claims",
        "recall_evidence_sentences",
    }

    assert compute_calls, driver_name
    assert any(
        required.issubset({keyword.arg for keyword in call.keywords})
        for call in compute_calls
    ), driver_name
