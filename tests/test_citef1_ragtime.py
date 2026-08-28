"""RAGTIME CiteF1 uses grouped nuggets and cited text without evidence pooling."""

import json

from unittest.mock import patch

from citef1_ragtime import CiteF1, parse_args


SYSTEM_PROMPT = "Verify citation support."
USER_PROMPT = (
    "CLAIM_START[PUT_CLAIM_HERE]CLAIM_END\n"
    "CONTEXT_START[PUT_CONTEXT_HERE]CONTEXT_END\n"
    "EVIDENCE_START[PUT_VERIFICATION_CONTEXT_HERE]EVIDENCE_END"
)


def _between(text, start, end):
    return text.split(start, 1)[1].split(end, 1)[0]


class SemanticRecordingScorer:
    model_name = "mock"

    def __init__(self, require_both_premises=False):
        self.calls = []
        self.require_both_premises = require_both_premises

    def score(self, prompts, context_path=None, system_prompt=None):
        self.calls.extend(prompts)
        responses = []
        for prompt in prompts:
            claim = _between(prompt, "CLAIM_START", "CLAIM_END")
            evidence = _between(prompt, "EVIDENCE_START", "EVIDENCE_END")
            if self.require_both_premises:
                supported = "first premise" in evidence and "second premise" in evidence
            else:
                target = claim.split("\nAnswer: ", 1)[-1]
                supported = target in evidence
            responses.append("yes" if supported else "no")
        return responses


def _groups():
    return {
        "What happened?": {
            "operator": "OR",
            "answers": [
                {"answer": "Alpha happened.", "sources": ["doc-alpha"]},
                {"answer": "Beta happened.", "sources": ["doc-beta"]},
            ],
        }
    }


def _compute(scorer, **overrides):
    kwargs = {
        "predictions": ["Alpha happened."],
        "references": ["grouped nugget article"],
        "pred_claims_to_videos": [[{
            "claim_id": "topic:s0:c0",
            "claim": "Alpha happened.",
            "citations": ["doc-alpha"],
        }]],
        "pred_videos_to_sentences": [{"doc-alpha": ["Alpha happened."]}],
        "reference_claim_groups": [_groups()],
        "eval_type": "reference",
        "text_scorer": "mock",
        "return_all_judgments": True,
        "precision_system_prompt": SYSTEM_PROMPT,
        "precision_user_prompt": USER_PROMPT,
        "recall_system_prompt": SYSTEM_PROMPT,
        "recall_user_prompt": USER_PROMPT,
    }
    kwargs.update(overrides)
    with patch("citef1_ragtime.create_scorer", return_value=scorer):
        return CiteF1._compute(object(), **kwargs)[0]


def test_reference_precision_uses_only_cited_source_qa_proxies():
    scorer = SemanticRecordingScorer()
    result = _compute(
        scorer,
        pred_claims_to_videos=[[{
            "claim_id": "topic:s0:c0",
            "claim": "Alpha happened.",
            "citations": ["doc-beta"],
        }]],
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 1.0
    precision_evidence = _between(
        scorer.calls[0], "EVIDENCE_START", "EVIDENCE_END",
    )
    assert "Answer: Beta happened." in precision_evidence
    assert "Answer: Alpha happened." not in precision_evidence


def test_grouped_recall_keeps_answer_sources_local():
    scorer = SemanticRecordingScorer()
    result = _compute(
        scorer,
        pred_videos_to_sentences=[{"unused": []}],
    )

    assert result["recall"] == 0.0
    variants = result["recall_judgments"][0]["variant_judgments"]
    assert variants[0]["missing_sources"] == ["doc-alpha"]
    assert variants[1]["missing_sources"] == ["doc-beta"]


def test_collection_precision_uses_actual_cited_document_text():
    scorer = SemanticRecordingScorer()
    result = _compute(
        scorer,
        eval_type="collection",
        precision_only=True,
        pred_claims_to_videos=[[{
            "claim_id": "topic:s0:c0",
            "claim": "Collection-only fact.",
            "citations": ["not-a-gold-nugget-source"],
        }]],
        collection_text_sources=[{
            "not-a-gold-nugget-source": ["Collection-only fact."],
        }],
    )

    assert result["precision"] == 1.0
    assert result["recall"] is None
    assert result["f1"] is None
    assert result["recall_judgments"] is None
    assert "Collection-only fact." in _between(
        scorer.calls[0], "EVIDENCE_START", "EVIDENCE_END",
    )


def test_collection_independent_and_joint_modes_have_distinct_semantics():
    occurrence = [[{
        "claim_id": "topic:s0:c0",
        "claim": "A combined conclusion.",
        "citations": ["source-a", "source-b"],
    }]]
    documents = [{
        "source-a": ["first premise"],
        "source-b": ["second premise"],
    }]

    independent_scorer = SemanticRecordingScorer(require_both_premises=True)
    independent = _compute(
        independent_scorer,
        eval_type="collection",
        precision_only=True,
        pred_claims_to_videos=occurrence,
        collection_text_sources=documents,
        citation_evidence_mode="independent",
    )
    joint_scorer = SemanticRecordingScorer(require_both_premises=True)
    joint = _compute(
        joint_scorer,
        eval_type="collection",
        precision_only=True,
        pred_claims_to_videos=occurrence,
        collection_text_sources=documents,
        citation_evidence_mode="joint",
    )

    assert independent["precision"] == 0.0
    assert len(independent_scorer.calls) == 2
    assert joint["precision"] == 1.0
    assert len(joint_scorer.calls) == 1
    joint_evidence = _between(
        joint_scorer.calls[0], "EVIDENCE_START", "EVIDENCE_END",
    )
    assert '<source id="source-a" chunk="0">' in joint_evidence
    assert '<source id="source-b" chunk="0">' in joint_evidence


def test_missing_collection_citation_is_unsupported_without_model_call():
    scorer = SemanticRecordingScorer()
    result = _compute(
        scorer,
        eval_type="collection",
        precision_only=True,
        collection_text_sources=[{}],
    )

    assert result["precision"] == 0.0
    assert scorer.calls == []
    judgment = result["precision_judgments"][0]
    assert judgment["unavailable_sources"] == ["doc-alpha"]


def test_shared_config_can_supply_batch_input_and_cite_collection_keys(
    tmp_path, monkeypatch,
):
    config_path = tmp_path / "ragtime.json"
    config_path.write_text(json.dumps({
        "preds_dir": "predictions",
        "reference": "reference.json",
        "eval_type": "collection",
        "document_chunk_chars": 5000,
        "document_chunk_overlap_chars": 400,
        "max_combined_chars": 17000,
        "missing_document_policy": "warn",
        "collection_document_scope": "gold",
    }))
    monkeypatch.setattr(
        "sys.argv", ["citef1_ragtime.py", "--config", str(config_path)],
    )

    args = parse_args()

    assert args.preds_dir == "predictions"
    assert args.prediction is None
    assert args.max_combined_chars == 17000
    assert args.collection_document_scope == "gold"
    assert args.missing_gold_document_policy == "warn"
    assert args.missing_cited_document_policy == "warn"
