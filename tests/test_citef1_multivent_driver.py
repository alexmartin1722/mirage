"""Microvent CiteF1 collection source-identity regressions."""

from types import SimpleNamespace

import citef1_multivent
from mirage.metrics.citef1 import judge_inference_vlm


class _RecordingMediaScorer:
    model_name = "mock"

    def __init__(self, answer="yes"):
        self.answer = answer
        self.calls = []

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.append({
            "prompts": list(prompts),
            "context_path": context_path,
            "system_prompt": system_prompt,
        })
        return [self.answer] * len(prompts)


def _collection_args(video_dir):
    return SimpleNamespace(
        eval_type="collection",
        video_dir=str(video_dir),
        modality="video",
        modality_exclusive=False,
        deduplicate_claims="none",
        decompose_claims=False,
        api_base="http://unused/v1",
        api_model=None,
        decomp_concurrency=1,
        decomp_max_tokens=128,
        temperature=0.0,
        dump_decompositions=False,
        max_claims=None,
        dump_claim_verdicts=False,
        precision_only=False,
        citation_evidence_mode="independent",
    )


def test_microvent_collection_retains_missing_canonical_citations(
    monkeypatch,
    tmp_path,
):
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    present_path = video_dir / "present-chunk.mp4"
    present_path.write_bytes(b"media")

    prediction = {
        "query": [{
            "text": "The prediction cites one missing and one present chunk.",
            "claims": ["Predicted claim."],
            "citations": ["missing-chunk", "present-chunk"],
        }],
    }
    reference = {
        "topic": {
            "structured_context": "Reference claim.",
            "claims_to_chunks": {
                "Reference claim.": ["missing-chunk", "present-chunk"],
            },
            "chunks_to_claims": {
                "missing-chunk": ["Reference claim."],
                "present-chunk": ["Reference claim."],
            },
            "claims_to_modalities": {
                "Reference claim.": ["video-non-text"],
            },
        },
    }
    captured = {}

    class _CapturingCiteF1:
        def compute(self, **kwargs):
            captured.update(kwargs)
            return [{"precision": 0.0, "recall": 0.0, "f1": 0.0}]

    monkeypatch.setattr(
        citef1_multivent,
        "resolve_model_config",
        lambda args: ("text-mock", "video-mock", None, None),
    )
    monkeypatch.setattr(
        citef1_multivent,
        "resolve_claim_context_modes",
        lambda args: ("none", "none"),
    )
    monkeypatch.setattr(citef1_multivent, "validate_scorer_modality", lambda *a, **k: None)
    monkeypatch.setattr(citef1_multivent, "CiteF1", _CapturingCiteF1)

    citef1_multivent._run_scoring(
        _collection_args(video_dir),
        prediction,
        reference,
        {"query": "topic"},
    )

    occurrence = captured["pred_claims_to_videos"][0][0]
    assert occurrence["citations"] == ["missing-chunk", "present-chunk"]
    assert captured["pred_videos_to_sentences"] == [{
        "missing-chunk": [{
            "occurrence_id": "query:s0",
            "sentence_index": 0,
            "sentence": "The prediction cites one missing and one present chunk.",
        }],
        "present-chunk": [{
            "occurrence_id": "query:s0",
            "sentence_index": 0,
            "sentence": "The prediction cites one missing and one present chunk.",
        }],
    }]
    assert captured["collection_source_paths"] == [{
        "present-chunk": str(present_path),
    }]

    # Recall mappings retain canonical IDs and never substitute evaluator-local
    # filesystem paths, including for the unavailable chunk.
    assert captured["ref_claims_to_videos"] == [{
        "Reference claim.": ["missing-chunk", "present-chunk"],
    }]
    assert captured["ref_videos_to_claims"] == [{
        "missing-chunk": ["Reference claim."],
        "present-chunk": ["Reference claim."],
    }]

    scorer = _RecordingMediaScorer(answer="yes")
    monkeypatch.setattr(
        "mirage.metrics.citef1.create_scorer",
        lambda *args, **kwargs: scorer,
    )
    result = judge_inference_vlm(
        predicted_claims=captured["pred_claims_to_videos"],
        predicted_contexts=captured["predictions"],
        scorer="mock",
        collection_source_paths=captured["collection_source_paths"],
        return_all_judgments=True,
    )[0]

    judgment = result["precision_judgments"][0]
    assert judgment["citations"] == ["missing-chunk", "present-chunk"]
    assert judgment["unavailable_sources"] == ["missing-chunk"]
    assert judgment["evaluated_sources"] == ["present-chunk"]
    assert judgment["source_judgments"][0]["source"] == "present-chunk"
    assert judgment["source_judgments"][0]["context_path"] == str(present_path)
    assert scorer.calls[0]["context_path"] == str(present_path)


def test_microvent_collection_missing_only_citation_is_unavailable_without_call(
    monkeypatch,
):
    scorer = _RecordingMediaScorer()
    monkeypatch.setattr(
        "mirage.metrics.citef1.create_scorer",
        lambda *args, **kwargs: scorer,
    )

    result = judge_inference_vlm(
        predicted_claims=[[{
            "claim_id": "query:s0:c0",
            "claim": "A claim with unavailable media.",
            "citations": ["missing-chunk"],
        }]],
        predicted_contexts=["A claim with unavailable media."],
        scorer="mock",
        collection_source_paths=[{}],
        return_all_judgments=True,
    )[0]

    judgment = result["precision_judgments"][0]
    assert judgment["supported"] is False
    assert judgment["source_judgments"] == []
    assert judgment["unavailable_sources"] == ["missing-chunk"]
    assert scorer.calls == []
