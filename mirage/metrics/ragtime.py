"""Grouped RAGTIME nugget normalization and binary scoring helpers.

RAGTIME nuggets are questions with one or more acceptable answer variants.
An ``OR`` question forms one denominator item recalled when any variant is
supported; every variant in an ``AND`` question forms its own denominator
item. Sources remain attached to their individual answer variants throughout
normalization and citation scoring.
"""

from collections.abc import Mapping, Sequence
from html import escape
from typing import Any, Dict, List, Optional, Union

from mirage.metrics.infof1 import _score_with_strategy
from mirage.scoring_functions import score_claims_reference, score_claims_sentences


ClaimContext = Union[str, List[str]]
CanonicalGroups = Dict[str, Dict[str, Any]]
_OPERATORS = {"OR", "AND"}
_NO_REFERENCE_SOURCE = "no-reference-doc"


def _clean_text(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}.")
    cleaned = " ".join(value.split())
    if not cleaned:
        raise ValueError(f"{field} must not be empty.")
    return cleaned


def _normalize_operator(value: Any, *, strict: bool = True) -> str:
    if value is None:
        return "OR"
    if not isinstance(value, str):
        if strict:
            raise TypeError("RAGTIME nugget operator must be 'OR' or 'AND'.")
        return "OR"
    operator = value.strip().upper()
    if operator not in _OPERATORS:
        if strict:
            raise ValueError(
                f"Unsupported RAGTIME nugget operator {value!r}; expected 'OR' or 'AND'."
            )
        return "OR"
    return operator


def _normalize_sources(raw_sources: Any) -> List[str]:
    if raw_sources is None:
        return []
    if isinstance(raw_sources, (str, int)):
        raw_sources = [raw_sources]
    elif isinstance(raw_sources, set):
        raw_sources = sorted(raw_sources, key=str)
    elif not isinstance(raw_sources, Sequence):
        raise TypeError("RAGTIME answer sources must be a source ID or a sequence of IDs.")

    sources = []
    seen = set()
    for raw_source in raw_sources:
        if isinstance(raw_source, Mapping):
            raw_source = raw_source.get("doc_id", raw_source.get("source_id"))
        if raw_source is None:
            continue
        source = str(raw_source).strip()
        if not source or source == _NO_REFERENCE_SOURCE or source in seen:
            continue
        seen.add(source)
        sources.append(source)
    return sources


def _canonical_answers(
    raw_answers: Any,
    question: str,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Normalize answer variants and retain sources from blank raw keys.

    The finalized 2025 files contain three empty-string answer keys.  An empty
    string cannot be used as an entailment hypothesis (and would match every
    prediction under the original substring scorer), but the documents judged
    for those entries are still part of the gold collection.  They are kept as
    ``unattributed_sources`` and never become Info/Cite reference evidence.
    """
    answers = []
    unattributed_sources = []
    if isinstance(raw_answers, Mapping):
        items = [
            {"answer": answer, "sources": sources}
            for answer, sources in raw_answers.items()
        ]
    elif isinstance(raw_answers, Sequence) and not isinstance(raw_answers, str):
        items = list(raw_answers)
    else:
        raise TypeError(
            f"RAGTIME nugget {question!r} answers must be a list or answer-to-sources mapping."
        )

    for answer_index, item in enumerate(items):
        if not isinstance(item, Mapping) or "answer" not in item:
            raise TypeError(
                f"RAGTIME nugget {question!r} answer {answer_index} must contain 'answer'."
            )
        raw_answer = item["answer"]
        if not isinstance(raw_answer, str):
            raise TypeError(
                f"answer {answer_index} for {question!r} must be a string, "
                f"got {type(raw_answer).__name__}."
            )
        if not raw_answer.strip():
            for source in _normalize_sources(item.get("sources", [])):
                if source not in unattributed_sources:
                    unattributed_sources.append(source)
            continue
        answer = _clean_text(raw_answer, f"answer {answer_index} for {question!r}")
        answers.append({
            "answer": answer,
            "sources": _normalize_sources(item.get("sources", [])),
        })

    if not answers:
        raise ValueError(
            f"RAGTIME nugget {question!r} must contain at least one non-empty answer."
        )
    return answers, unattributed_sources


def normalize_nugget_groups(raw_groups: Mapping[str, Any]) -> CanonicalGroups:
    """Normalize canonical or raw RAGTIME nuggets without flattening groups.

    Canonical input maps each question to::

        {"operator": "OR", "answers": [{"answer": "...", "sources": ["d1"]}]}

    The original RAGTIME ``[operator, {answer: sources}]`` representation and
    a bare ``{answer: sources}`` mapping are accepted as import conveniences.
    Group and answer order are preserved; source IDs are de-duplicated only
    within their answer variant.
    """
    if not isinstance(raw_groups, Mapping):
        raise TypeError("RAGTIME nugget groups must be a question-to-metadata mapping.")

    normalized: CanonicalGroups = {}
    for raw_question, raw_meta in raw_groups.items():
        question = _clean_text(raw_question, "RAGTIME nugget question")

        if isinstance(raw_meta, Mapping) and "answers" in raw_meta:
            operator = _normalize_operator(raw_meta.get("operator", "OR"))
            raw_answers = raw_meta["answers"]
        elif isinstance(raw_meta, Sequence) and not isinstance(raw_meta, str):
            if len(raw_meta) < 2 or not isinstance(raw_meta[1], Mapping):
                raise ValueError(
                    f"Raw RAGTIME nugget {question!r} must contain an answer mapping at index 1."
                )
            operator = _normalize_operator(raw_meta[0], strict=False)
            raw_answers = raw_meta[1]
        elif isinstance(raw_meta, Mapping):
            if set(raw_meta) == {"sources"}:
                raise ValueError(
                    f"RAGTIME nugget {question!r} contains only pooled sources; "
                    "answer variants cannot be reconstructed."
                )
            operator = "OR"
            raw_answers = raw_meta
        else:
            raise TypeError(f"Invalid metadata for RAGTIME nugget {question!r}.")

        answers, blank_answer_sources = _canonical_answers(raw_answers, question)
        unattributed_sources = []
        if isinstance(raw_meta, Mapping):
            unattributed_sources.extend(
                _normalize_sources(raw_meta.get("unattributed_sources", []))
            )
        for source in blank_answer_sources:
            if source not in unattributed_sources:
                unattributed_sources.append(source)

        normalized[question] = {
            "operator": operator,
            "answers": answers,
        }
        if unattributed_sources:
            normalized[question]["unattributed_sources"] = unattributed_sources
    return normalized


def format_qa_variant(question: str, answer: str) -> str:
    """Return a deterministic, self-contained textual proxy for one variant."""
    clean_question = _clean_text(question, "RAGTIME nugget question")
    clean_answer = _clean_text(answer, f"answer for {clean_question!r}")
    return f"Question: {clean_question}\nAnswer: {clean_answer}"


def flatten_proxy_evidence(groups: Mapping[str, Any]) -> List[str]:
    """Flatten answer variants into textual proxies while retaining stable order."""
    normalized = normalize_nugget_groups(groups)
    return [
        format_qa_variant(question, variant["answer"])
        for question, meta in normalized.items()
        for variant in meta["answers"]
    ]


def nugget_source_ids(groups: Mapping[str, Any]) -> List[str]:
    """Return ordered unique, answer-specific source IDs for a topic."""
    normalized = normalize_nugget_groups(groups)
    result = []
    seen = set()
    for meta in normalized.values():
        for variant in meta["answers"]:
            for source in variant["sources"]:
                if source not in seen:
                    seen.add(source)
                    result.append(source)
        for source in meta.get("unattributed_sources", []):
            if source not in seen:
                seen.add(source)
                result.append(source)
    return result


def source_proxy_evidence(groups: Mapping[str, Any]) -> Dict[str, List[str]]:
    """Map each source to only the Q+A variants that source attests."""
    normalized = normalize_nugget_groups(groups)
    result: Dict[str, List[str]] = {}
    for question, meta in normalized.items():
        for variant in meta["answers"]:
            proxy = format_qa_variant(question, variant["answer"])
            for source in variant["sources"]:
                claims = result.setdefault(source, [])
                if proxy not in claims:
                    claims.append(proxy)
    return result


def chunk_document_text(text: str, chunk_chars: int = 6000, overlap_chars: int = 500) -> List[str]:
    """Split complete document text into deterministic overlapping chunks.

    Splits prefer paragraph/newline and whitespace boundaries in the latter
    half of each window.  Overlap protects claims near a boundary; no document
    content is discarded.
    """
    if not isinstance(text, str):
        raise TypeError("RAGTIME document text must be a string.")
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive.")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be non-negative and smaller than chunk_chars.")
    if not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)
    while start < text_length:
        hard_end = min(start + chunk_chars, text_length)
        end = hard_end
        if hard_end < text_length:
            minimum_break = start + chunk_chars // 2
            newline_break = text.rfind("\n", minimum_break, hard_end)
            space_break = text.rfind(" ", minimum_break, hard_end)
            preferred_break = max(newline_break, space_break)
            if preferred_break > start:
                end = preferred_break + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_length:
            break
        next_start = end - overlap_chars
        start = next_start if next_start > start else end
    return chunks


def resolve_document_chunks(
    source_ids: Sequence[str],
    document_lookup: Mapping[str, Any],
    chunk_chars: int = 6000,
    overlap_chars: int = 500,
) -> tuple[Dict[str, List[str]], List[str]]:
    """Resolve ordered source IDs to full-coverage chunks and missing IDs."""
    resolved: Dict[str, List[str]] = {}
    missing = []
    for source in source_ids:
        raw_document = document_lookup.get(source)
        if isinstance(raw_document, Mapping):
            raw_document = raw_document.get("text")
        if not isinstance(raw_document, str) or not raw_document.strip():
            missing.append(source)
            continue
        resolved[source] = chunk_document_text(
            raw_document,
            chunk_chars=chunk_chars,
            overlap_chars=overlap_chars,
        )
    return resolved, missing


def _variant_metadata(question: str, variant_index: int, variant: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "variant_index": variant_index,
        "answer": variant["answer"],
        "claim": format_qa_variant(question, variant["answer"]),
        "sources": list(variant["sources"]),
    }


def _validate_claim_context(claim_context: ClaimContext, variant_count: int) -> None:
    if isinstance(claim_context, list) and len(claim_context) != variant_count:
        raise ValueError(
            "Per-variant claim_context must have one entry per RAGTIME answer "
            f"variant ({variant_count}), got {len(claim_context)}."
        )


def _context_for_variant(claim_context: ClaimContext, flat_index: int) -> str:
    return claim_context[flat_index] if isinstance(claim_context, list) else claim_context


def _validate_variant_hypotheses(
    variant_hypotheses: Optional[List[List[str]]], variant_count: int,
) -> None:
    if variant_hypotheses is None:
        return
    if len(variant_hypotheses) != variant_count:
        raise ValueError(
            "Reference hypothesis transforms must have one output group per "
            f"RAGTIME answer variant ({variant_count}), got {len(variant_hypotheses)}."
        )
    for index, hypotheses in enumerate(variant_hypotheses):
        if not isinstance(hypotheses, list) or not hypotheses or not all(
            isinstance(claim, str) and claim.strip() for claim in hypotheses
        ):
            raise ValueError(
                f"Reference hypothesis transform {index} must contain non-empty strings."
            )


def _hypotheses_for_variant(
    variant_hypotheses: Optional[List[List[str]]],
    flat_index: int,
    original_claim: str,
) -> List[str]:
    if variant_hypotheses is None:
        return [original_claim]
    return variant_hypotheses[flat_index]


def _finish_group(
    question: str,
    operator: str,
    variant_judgments: List[Dict[str, Any]],
    skipped_variants: List[Dict[str, Any]],
    denominator_id: Optional[str] = None,
) -> Dict[str, Any]:
    verdicts = [bool(item["supported"]) for item in variant_judgments]
    supported = any(verdicts) if operator == "OR" else bool(verdicts) and all(verdicts)
    result = {
        "question": question,
        "operator": operator,
        "supported": supported,
        "variant_judgments": variant_judgments,
        "skipped_variants": skipped_variants,
    }
    if denominator_id is not None:
        result["denominator_id"] = denominator_id
    return result


def score_grouped_info_recall(
    groups: Mapping[str, Any],
    prediction_context: str,
    scorer,
    system_prompt: str,
    user_prompt: str,
    *,
    verification_strategy: str = "full_text",
    prediction_claims: Optional[List[str]] = None,
    prediction_sentences: Optional[List[str]] = None,
    claim_context: ClaimContext = "",
    reference_hypothesis_claims: Optional[List[List[str]]] = None,
    window_size: int = 100,
    return_all_judgments: bool = False,
):
    """Score binary Info Recall using RAGTIME's official denominator.

    An OR question is one denominator item and maxes its accepted alternatives.
    Each answer in an AND question is a separate denominator item, matching the
    official scorer's ``1 if OR else len(answers)`` rule.
    """
    normalized = normalize_nugget_groups(groups)
    variant_count = sum(len(meta["answers"]) for meta in normalized.values())
    _validate_claim_context(claim_context, variant_count)
    _validate_variant_hypotheses(reference_hypothesis_claims, variant_count)

    group_judgments = []
    flat_index = 0
    for question, meta in normalized.items():
        operator = meta["operator"]
        variant_judgments = []
        skipped_variants = []

        for variant_index, variant in enumerate(meta["answers"]):
            variant_meta = _variant_metadata(question, variant_index, variant)
            scoring_claims = _hypotheses_for_variant(
                reference_hypothesis_claims, flat_index, variant_meta["claim"],
            )
            if reference_hypothesis_claims is not None:
                variant_meta["scoring_claims"] = list(scoring_claims)
            should_skip = (
                operator == "OR" and any(j["supported"] for j in variant_judgments)
            )
            if should_skip:
                skipped_variants.append(variant_meta)
                flat_index += 1
                continue

            _, judgments = _score_with_strategy(
                strategy=verification_strategy,
                hypothesis_claims=scoring_claims,
                hypothesis_context=_context_for_variant(claim_context, flat_index),
                reference_context=prediction_context,
                scorer=scorer,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                return_all_judgments=True,
                reference_claims=prediction_claims,
                reference_sentences=prediction_sentences,
                window_size=window_size,
            )
            variant_meta["supported"] = bool(judgments) and all(
                bool(judgment["supported"]) for judgment in judgments
            )
            if len(judgments) == 1:
                variant_meta["decision_trace"] = judgments[0].get("decision_trace", [])
            else:
                variant_meta["claim_judgments"] = judgments
                variant_meta["decision_trace"] = [
                    {
                        "claim": judgment.get("claim"),
                        "decision_trace": judgment.get("decision_trace", []),
                    }
                    for judgment in judgments
                ]
            variant_judgments.append(variant_meta)
            flat_index += 1

        if operator == "AND":
            group_judgments.extend(
                _finish_group(
                    question,
                    operator,
                    [judgment],
                    [],
                    denominator_id=f"{question}::answer:{judgment['variant_index']}",
                )
                for judgment in variant_judgments
            )
        else:
            group_judgments.append(
                _finish_group(question, operator, variant_judgments, skipped_variants)
            )

    score = (
        sum(1.0 for judgment in group_judgments if judgment["supported"])
        / len(group_judgments)
        if group_judgments
        else 0.0
    )
    if return_all_judgments:
        return score, group_judgments
    return score


def _normalize_source_sentences(
    predicted_source_sentences: Mapping[Any, Any],
) -> Dict[str, List[Dict[str, Any]]]:
    """Normalize source-to-occurrence evidence without collapsing duplicates."""

    if not isinstance(predicted_source_sentences, Mapping):
        raise TypeError("predicted_source_sentences must map source IDs to sentences.")
    normalized = {}
    for raw_source, raw_sentences in predicted_source_sentences.items():
        source = str(raw_source).strip()
        if not source:
            raise ValueError("Prediction source IDs must not be empty.")
        if isinstance(raw_sentences, (str, Mapping)):
            raw_sentences = [raw_sentences]
        elif not isinstance(raw_sentences, Sequence):
            raise TypeError(f"Sentences for source {source!r} must be a string or sequence.")

        sentences = []
        for raw_sentence in raw_sentences:
            if isinstance(raw_sentence, str):
                sentence = raw_sentence
                occurrence = {"sentence": sentence}
            elif isinstance(raw_sentence, Mapping):
                sentence = raw_sentence.get("sentence", raw_sentence.get("text"))
                occurrence = dict(raw_sentence)
                occurrence["sentence"] = sentence
            else:
                raise TypeError(
                    f"Sentence for source {source!r} must be a string or mapping."
                )
            if not isinstance(sentence, str):
                raise TypeError(
                    f"Sentence for source {source!r} must contain string text."
                )
            if sentence.strip():
                sentences.append(occurrence)
        normalized[source] = sentences
    return normalized


def score_grouped_cite_recall(
    groups: Mapping[str, Any],
    predicted_source_sentences: Mapping[Any, Any],
    scorer,
    system_prompt: str,
    user_prompt: str,
    *,
    claim_context: ClaimContext = "",
    reference_hypothesis_claims: Optional[List[List[str]]] = None,
    return_all_judgments: bool = False,
):
    """Score grouped Cite Recall over individual source/sentence occurrences."""
    normalized = normalize_nugget_groups(groups)
    source_sentences = _normalize_source_sentences(predicted_source_sentences)
    variant_count = sum(len(meta["answers"]) for meta in normalized.values())
    _validate_claim_context(claim_context, variant_count)
    _validate_variant_hypotheses(reference_hypothesis_claims, variant_count)

    group_judgments = []
    flat_index = 0
    for question, meta in normalized.items():
        operator = meta["operator"]
        variant_judgments = []
        skipped_variants = []

        for variant_index, variant in enumerate(meta["answers"]):
            variant_meta = _variant_metadata(question, variant_index, variant)
            scoring_claims = _hypotheses_for_variant(
                reference_hypothesis_claims, flat_index, variant_meta["claim"],
            )
            if reference_hypothesis_claims is not None:
                variant_meta["scoring_claims"] = list(scoring_claims)
            should_skip = (
                operator == "OR" and any(j["supported"] for j in variant_judgments)
            )
            if should_skip:
                skipped_variants.append(variant_meta)
                flat_index += 1
                continue

            available_sources = [
                source for source in variant["sources"] if source_sentences.get(source)
            ]
            missing_sources = [
                source for source in variant["sources"] if not source_sentences.get(source)
            ]
            sentence_groups = [
                {
                    "source_id": source,
                    "occurrences": source_sentences[source],
                }
                for source in available_sources
            ]

            supported = False
            decision_trace = []
            evaluated_evidence = []
            skipped_evidence = []
            if sentence_groups:
                _, judgments = score_claims_sentences(
                    hypothesis_claims=scoring_claims,
                    hypothesis_context=_context_for_variant(claim_context, flat_index),
                    sentences_from_prediction=[sentence_groups for _ in scoring_claims],
                    scorer=scorer,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    return_all_judgments=True,
                )
                supported = bool(judgments) and all(
                    bool(judgment["supported"]) for judgment in judgments
                )
                if len(judgments) == 1:
                    decision_trace = judgments[0].get("decision_trace", [])
                    evaluated_evidence = judgments[0].get("evaluated_evidence", [])
                    skipped_evidence = judgments[0].get("skipped_evidence", [])
                else:
                    variant_meta["claim_judgments"] = judgments
                    decision_trace = [
                        {
                            "claim": judgment.get("claim"),
                            "decision_trace": judgment.get("decision_trace", []),
                        }
                        for judgment in judgments
                    ]
                    evaluated_evidence = [
                        {
                            "claim": judgment.get("claim"),
                            "evidence": judgment.get("evaluated_evidence", []),
                        }
                        for judgment in judgments
                    ]
                    skipped_evidence = [
                        {
                            "claim": judgment.get("claim"),
                            "evidence": judgment.get("skipped_evidence", []),
                        }
                        for judgment in judgments
                    ]

            variant_meta.update({
                "supported": supported,
                "available_sources": available_sources,
                "missing_sources": missing_sources,
                "decision_trace": decision_trace,
                "evaluated_evidence": evaluated_evidence,
                "skipped_evidence": skipped_evidence,
            })
            variant_judgments.append(variant_meta)
            flat_index += 1

        if operator == "AND":
            group_judgments.extend(
                _finish_group(
                    question,
                    operator,
                    [judgment],
                    [],
                    denominator_id=f"{question}::answer:{judgment['variant_index']}",
                )
                for judgment in variant_judgments
            )
        else:
            group_judgments.append(
                _finish_group(question, operator, variant_judgments, skipped_variants)
            )

    score = (
        sum(1.0 for judgment in group_judgments if judgment["supported"])
        / len(group_judgments)
        if group_judgments
        else 0.0
    )
    if return_all_judgments:
        return score, group_judgments
    return score


def _normalize_text_collection(
    source_documents: Mapping[Any, Union[str, Sequence[str]]],
) -> tuple[List[Dict[str, Any]], List[str]]:
    if not isinstance(source_documents, Mapping):
        raise TypeError("source_documents must map source IDs to text or text chunks.")

    evidence = []
    empty_sources = []
    for raw_source, raw_chunks in source_documents.items():
        source_id = str(raw_source).strip()
        if not source_id:
            raise ValueError("Collection source IDs must not be empty.")
        if raw_chunks is None:
            raw_chunks = []
        elif isinstance(raw_chunks, str):
            raw_chunks = [raw_chunks]
        elif not isinstance(raw_chunks, Sequence):
            raise TypeError(f"Text for source {source_id!r} must be a string or sequence.")

        valid_count = 0
        for chunk_index, chunk in enumerate(raw_chunks):
            if not isinstance(chunk, str):
                raise TypeError(f"Chunk {chunk_index} for source {source_id!r} must be a string.")
            if not chunk.strip():
                continue
            valid_count += 1
            evidence.append({
                "source_id": source_id,
                "chunk_index": chunk_index,
                "text": chunk,
            })
        if valid_count == 0:
            empty_sources.append(source_id)
    return evidence, empty_sources


def score_claims_text_collection(
    hypothesis_claims: List[str],
    source_documents: Mapping[Any, Union[str, Sequence[str]]],
    scorer,
    system_prompt: str,
    user_prompt: str,
    *,
    hypothesis_context: ClaimContext = "",
    return_all_judgments: bool = False,
):
    """Score claims independently against a text collection with binary OR.

    Each source chunk is a separate verification context.  A claim stops at
    its first positive verdict, so unrelated sources are never concatenated
    and evidence after a positive verdict is not sent to the scorer.
    """
    if isinstance(hypothesis_context, list) and len(hypothesis_context) != len(hypothesis_claims):
        raise ValueError("Per-claim hypothesis_context must align with hypothesis_claims.")
    evidence, empty_sources = _normalize_text_collection(source_documents)

    contexts = [
        hypothesis_context[index]
        if isinstance(hypothesis_context, list) else hypothesis_context
        for index in range(len(hypothesis_claims))
    ]
    judgments = [
        {
            "claim": claim,
            "supported": False,
            "evaluated_evidence": [],
            "skipped_evidence": [],
            "empty_sources": list(empty_sources),
        }
        for claim in hypothesis_claims
    ]

    # Evidence-major batching preserves the per-claim OR result and early
    # stopping while allowing API/local scorers to evaluate active claims in
    # parallel.  A supported claim is never sent to a later chunk.
    active_indices = list(range(len(hypothesis_claims)))
    for evidence_index, item in enumerate(evidence):
        if not active_indices:
            break
        _, item_judgments = score_claims_reference(
            hypothesis_claims=[hypothesis_claims[index] for index in active_indices],
            hypothesis_context=[contexts[index] for index in active_indices],
            reference_context=item["text"],
            scorer=scorer,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            return_all_judgments=True,
        )
        still_active = []
        for claim_index, item_judgment in zip(active_indices, item_judgments):
            item_supported = bool(item_judgment["supported"])
            judgments[claim_index]["evaluated_evidence"].append({
                "source_id": item["source_id"],
                "chunk_index": item["chunk_index"],
                "supported": item_supported,
                "decision_trace": item_judgment.get("decision_trace", []),
            })
            if item_supported:
                judgments[claim_index]["supported"] = True
                judgments[claim_index]["skipped_evidence"] = [
                    {
                        "source_id": remaining["source_id"],
                        "chunk_index": remaining["chunk_index"],
                    }
                    for remaining in evidence[evidence_index + 1:]
                ]
            else:
                still_active.append(claim_index)
        active_indices = still_active

    score = (
        sum(1.0 for judgment in judgments if judgment["supported"])
        / len(hypothesis_claims)
        if hypothesis_claims
        else 0.0
    )
    if return_all_judgments:
        return score, judgments
    return score


def _joint_collection_windows(
    source_documents: Mapping[Any, Union[str, Sequence[str]]],
    max_context_chars: int,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Create complete, bounded, source-separated joint evidence windows.

    Chunks are interleaved by source before packing so a bounded window is more
    likely to contain evidence from each citation than it would be if one long
    document exhausted the first windows.  Oversized individual chunks are
    split into tagged parts; all input text remains represented exactly once.
    """
    if max_context_chars <= 0:
        raise ValueError("max_context_chars must be positive.")

    evidence, empty_sources = _normalize_text_collection(source_documents)
    source_order = {
        str(source): index for index, source in enumerate(source_documents)
    }
    evidence.sort(
        key=lambda item: (item["chunk_index"], source_order[item["source_id"]])
    )

    blocks = []
    for item in evidence:
        source = escape(item["source_id"], quote=True)
        chunk_index = item["chunk_index"]
        base_open = f'<source id="{source}" chunk="{chunk_index}">\n'
        close = "\n</source>"
        text = item["text"]

        if len(base_open) + len(text) + len(close) <= max_context_chars:
            blocks.append({
                "text": base_open + text + close,
                "source_id": item["source_id"],
                "chunk_index": chunk_index,
                "part_index": None,
            })
            continue

        part_index = 0
        offset = 0
        while offset < len(text):
            part_open = (
                f'<source id="{source}" chunk="{chunk_index}" '
                f'part="{part_index}">\n'
            )
            payload_chars = max_context_chars - len(part_open) - len(close)
            if payload_chars <= 0:
                raise ValueError(
                    "max_context_chars is too small for RAGTIME source separators."
                )
            part_text = text[offset:offset + payload_chars]
            blocks.append({
                "text": part_open + part_text + close,
                "source_id": item["source_id"],
                "chunk_index": chunk_index,
                "part_index": part_index,
            })
            offset += len(part_text)
            part_index += 1

    windows = []
    window_blocks = []
    window_chars = 0
    separator = "\n\n"
    for block in blocks:
        added_chars = len(block["text"]) + (len(separator) if window_blocks else 0)
        if window_blocks and window_chars + added_chars > max_context_chars:
            windows.append({
                "text": separator.join(item["text"] for item in window_blocks),
                "evidence": [
                    {
                        "source_id": item["source_id"],
                        "chunk_index": item["chunk_index"],
                        **(
                            {"part_index": item["part_index"]}
                            if item["part_index"] is not None else {}
                        ),
                    }
                    for item in window_blocks
                ],
            })
            window_blocks = []
            window_chars = 0
            added_chars = len(block["text"])
        window_blocks.append(block)
        window_chars += added_chars

    if window_blocks:
        windows.append({
            "text": separator.join(item["text"] for item in window_blocks),
            "evidence": [
                {
                    "source_id": item["source_id"],
                    "chunk_index": item["chunk_index"],
                    **(
                        {"part_index": item["part_index"]}
                        if item["part_index"] is not None else {}
                    ),
                }
                for item in window_blocks
            ],
        })
    return windows, empty_sources


def score_claims_joint_text_collection(
    hypothesis_claims: List[str],
    source_documents: Mapping[Any, Union[str, Sequence[str]]],
    scorer,
    system_prompt: str,
    user_prompt: str,
    *,
    hypothesis_context: ClaimContext = "",
    max_context_chars: int = 20000,
    return_all_judgments: bool = False,
):
    """Score claims against bounded, explicitly separated joint text contexts.

    All cited sources are treated as one logical evidence set.  When the set
    exceeds ``max_context_chars``, it is packed into complete bounded windows
    and the binary result is OR over those windows.  This avoids silently
    truncating long documents while limiting judge context length.
    """
    if isinstance(hypothesis_context, list) and len(hypothesis_context) != len(hypothesis_claims):
        raise ValueError("Per-claim hypothesis_context must align with hypothesis_claims.")
    windows, empty_sources = _joint_collection_windows(
        source_documents, max_context_chars,
    )

    judgments = []
    for claim_index, claim in enumerate(hypothesis_claims):
        context = (
            hypothesis_context[claim_index]
            if isinstance(hypothesis_context, list)
            else hypothesis_context
        )
        evaluated_windows = []
        supported = False
        next_window_index = 0
        for window_index, window in enumerate(windows):
            _, window_judgments = score_claims_reference(
                hypothesis_claims=[claim],
                hypothesis_context=context,
                reference_context=window["text"],
                scorer=scorer,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                return_all_judgments=True,
            )
            window_supported = bool(window_judgments[0]["supported"])
            evaluated_windows.append({
                "window_index": window_index,
                "evidence": window["evidence"],
                "supported": window_supported,
                "decision_trace": window_judgments[0].get("decision_trace", []),
            })
            next_window_index = window_index + 1
            if window_supported:
                supported = True
                break

        skipped_windows = [
            {"window_index": index, "evidence": window["evidence"]}
            for index, window in enumerate(windows[next_window_index:], next_window_index)
        ] if supported else []
        judgments.append({
            "claim": claim,
            "supported": supported,
            "evaluated_windows": evaluated_windows,
            "skipped_windows": skipped_windows,
            "empty_sources": list(empty_sources),
            "max_context_chars": max_context_chars,
        })

    score = (
        sum(1.0 for judgment in judgments if judgment["supported"])
        / len(hypothesis_claims)
        if hypothesis_claims else 0.0
    )
    if return_all_judgments:
        return score, judgments
    return score
