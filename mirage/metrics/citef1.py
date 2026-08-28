import os
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from mirage.prompts import (
    CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT, CITATION_VERIFICATION_TEXT_USER_PROMPT,
    CITATION_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT,
    CITATION_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT, CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT,
    STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT,
    STRICT_VISUAL_VERIFICATION_USER_PROMPT,
    STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT,
)

from mirage.models import create_scorer

from mirage.scoring_functions import (
    score_claims_reference, score_claims_collection,
    score_claims_sentences
)

import logging
logger = logging.getLogger(__name__)

ClaimToVideos = Dict[str, List[str]]
SentenceOccurrence = Union[str, Mapping[str, Any]]
VideoToSentences = Dict[str, List[SentenceOccurrence]]
VideoToClaims = Dict[str, List[str]]

CITATION_EVIDENCE_MODES = ("independent", "joint")
CLAIM_CONTEXT_MODES = ("full", "sentence", "none", "decontextualize")
VIDEO_VERIFICATION_POLICIES = ("default", "strict_visual")


def _validate_citation_evidence_mode(citation_evidence_mode: str) -> None:
    if citation_evidence_mode not in CITATION_EVIDENCE_MODES:
        choices = ", ".join(repr(mode) for mode in CITATION_EVIDENCE_MODES)
        raise ValueError(
            f"Unknown citation_evidence_mode {citation_evidence_mode!r}. "
            f"Must be one of: {choices}."
        )


def _validate_claim_context_mode(claim_context_mode: str, direction: str) -> None:
    if claim_context_mode not in CLAIM_CONTEXT_MODES:
        choices = ", ".join(repr(mode) for mode in CLAIM_CONTEXT_MODES)
        raise ValueError(
            f"Unknown {direction}_claim_context {claim_context_mode!r}. "
            f"Must be one of: {choices}."
        )


def _validate_video_verification_policy(video_verification_policy: str) -> None:
    if video_verification_policy not in VIDEO_VERIFICATION_POLICIES:
        choices = ", ".join(repr(mode) for mode in VIDEO_VERIFICATION_POLICIES)
        raise ValueError(
            f"Unknown video_verification_policy {video_verification_policy!r}. "
            f"Must be one of: {choices}."
        )


def _warn_clue_context_ignored(
    scorer,
    claim_context_mode: str,
    direction: str,
) -> None:
    """Warn when CLUE cannot consume a separate auxiliary claim context."""
    if (
        getattr(scorer, "model_name", None) == "CLUE"
        and claim_context_mode in ("full", "sentence")
    ):
        logger.warning(
            "CLUE ignored CiteF1 %s_claim_context=%r and effectively verifies "
            "with none; citation evidence is unchanged.",
            direction,
            claim_context_mode,
        )


def _citation_prompts_for_context_mode(
    claim_context_mode: str,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, str]:
    """Select no-context built-ins without discarding custom prompt overrides."""
    if claim_context_mode not in ("none", "decontextualize"):
        return system_prompt, user_prompt

    selected_system = (
        CITATION_VERIFICATION_TEXT_NO_CONTEXT_SYSTEM_PROMPT
        if system_prompt == CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT
        else system_prompt
    )
    selected_user = (
        CITATION_VERIFICATION_TEXT_NO_CONTEXT_USER_PROMPT
        if user_prompt == CITATION_VERIFICATION_TEXT_USER_PROMPT
        else user_prompt
    )
    return selected_system, selected_user


def _occurrence_contexts(
    occurrences: List[Dict[str, Any]],
    full_context: str,
    claim_context_mode: str,
) -> Union[str, List[str]]:
    if claim_context_mode in ("none", "decontextualize"):
        return ""
    if claim_context_mode == "full":
        return full_context

    contexts = []
    for occurrence in occurrences:
        sentence = occurrence.get("sentence")
        if not isinstance(sentence, str):
            raise ValueError(
                "precision_claim_context='sentence' requires every predicted "
                "claim occurrence to include its originating 'sentence'."
            )
        contexts.append(sentence)
    return contexts


def _reference_claim_contexts(
    claims: List[str],
    full_context: str,
    claim_context_mode: str,
) -> Union[str, List[str]]:
    if claim_context_mode in ("none", "decontextualize"):
        return ""
    if claim_context_mode == "full":
        return full_context
    # Reference datasets consumed by CiteF1 expose manually-authored atomic
    # claims rather than a separate claim-to-origin-sentence mapping.  In that
    # representation the reference claim is the most local available sentence.
    return list(claims)


def _context_for_index(
    context: Union[str, List[str]],
    index: int,
) -> str:
    return context[index] if isinstance(context, list) else context


def _compact_video_preparation_record(
    scorer: Any,
    context_path: Any,
) -> Optional[Dict[str, Any]]:
    """Return a compact link to a visual-only artifact and its sidecar."""
    provenance = getattr(scorer, "video_preparation_provenance", {})
    if not isinstance(provenance, dict) or not isinstance(context_path, str):
        return None
    raw_path = context_path[7:] if context_path.startswith("file://") else context_path
    candidates = [context_path, raw_path]
    try:
        candidates.append(str(Path(raw_path).expanduser().resolve()))
    except (OSError, RuntimeError):
        pass
    record = next(
        (provenance[key] for key in candidates if key in provenance), None
    )
    if not isinstance(record, dict):
        return None
    fields = (
        "video_stream_policy",
        "source_sha256",
        "output_path",
        "output_sha256",
        "provenance_path",
    )
    return {field: record[field] for field in fields if field in record}


def _deduplicate_citations(citations: Any) -> List[str]:
    """Return ordered, unique citation identifiers from a loose input value."""
    if citations is None:
        return []
    if isinstance(citations, str):
        citations = [citations]
    elif not isinstance(citations, Sequence):
        raise TypeError("Claim citations must be a sequence of source identifiers.")

    result = []
    for citation in citations:
        if citation is None:
            continue
        if not isinstance(citation, str):
            raise TypeError("Citation source identifiers must be strings.")
        if citation not in result:
            result.append(citation)
    return result


def normalize_claim_occurrences(predicted_claims: Any) -> List[Dict[str, Any]]:
    """Normalize predicted claims into citation-bearing occurrence records.

    New callers should pass a sequence of records with ``claim_id``, ``claim``,
    and ``citations``.  ``sentence_index`` and ``claim_index`` are retained when
    supplied.  The legacy ``{claim_text: [citation, ...]}`` representation is
    accepted for backwards compatibility, but cannot represent repeated claim
    text in different sentences.
    """
    if isinstance(predicted_claims, Mapping):
        raw_occurrences = [
            {
                "claim_id": f"legacy-{index}",
                "claim": claim,
                "citations": citations,
            }
            for index, (claim, citations) in enumerate(predicted_claims.items())
        ]
    elif isinstance(predicted_claims, Sequence) and not isinstance(
        predicted_claims, (str, bytes)
    ):
        raw_occurrences = list(predicted_claims)
    else:
        raise TypeError(
            "Predicted claims must be a claim-to-citations mapping or a sequence "
            "of claim occurrence records."
        )

    occurrences = []
    for index, raw in enumerate(raw_occurrences):
        if not isinstance(raw, Mapping):
            raise TypeError("Each predicted claim occurrence must be a mapping.")

        claim = raw.get("claim", raw.get("text"))
        if not isinstance(claim, str):
            raise TypeError("Each predicted claim occurrence must have a string 'claim'.")

        claim_id = raw.get(
            "claim_id",
            raw.get("occurrence_id", raw.get("id", f"claim-{index}")),
        )
        occurrence = {
            "claim_id": str(claim_id),
            "claim": claim,
            "citations": _deduplicate_citations(
                raw.get("citations", raw.get("sources", raw.get("videos", [])))
            ),
        }
        for key in ("sentence_index", "claim_index", "sentence"):
            if key in raw:
                occurrence[key] = raw[key]
        occurrences.append(occurrence)

    return occurrences


def _new_precision_judgment(occurrence: Dict[str, Any], mode: str) -> Dict[str, Any]:
    judgment = {
        "claim_id": occurrence["claim_id"],
        "claim": occurrence["claim"],
        "supported": False,
        "citation_evidence_mode": mode,
        "citations": list(occurrence["citations"]),
        "evaluated_sources": [],
        "skipped_sources": [],
        "unavailable_sources": [],
        "source_judgments": [],
    }
    for key in ("sentence_index", "claim_index"):
        if key in occurrence:
            judgment[key] = occurrence[key]
    return judgment


def _format_reference_source(source: str, reference_claims: List[str]) -> str:
    claims_text = "\n".join(reference_claims)
    return f'<source id="{escape(source, quote=True)}">\n{claims_text}\n</source>'


def _score_reference_precision(
    occurrences: List[Dict[str, Any]],
    hypothesis_context: Union[str, List[str]],
    reference_sources_to_claims: VideoToClaims,
    scorer,
    system_prompt: str,
    user_prompt: str,
    citation_evidence_mode: str,
) -> tuple[float, List[Dict[str, Any]]]:
    """Score reference Cite Precision without pooling evidence across claims.

    ``hypothesis_context`` may be one shared context or a context parallel to
    claim occurrences. Citation evidence remains isolated per occurrence in
    either representation.
    """
    judgments = [
        _new_precision_judgment(occurrence, citation_evidence_mode)
        for occurrence in occurrences
    ]
    if not occurrences:
        return 0.0, judgments

    if citation_evidence_mode == "joint":
        for index, occurrence in enumerate(occurrences):
            source_blocks = []
            available_sources = []
            for source in occurrence["citations"]:
                source_claims = reference_sources_to_claims.get(source, [])
                if not source_claims:
                    judgments[index]["unavailable_sources"].append(source)
                    continue
                available_sources.append(source)
                source_blocks.append(_format_reference_source(source, source_claims))

            if not source_blocks:
                continue

            _, source_results = score_claims_reference(
                hypothesis_claims=[occurrence["claim"]],
                hypothesis_context=_context_for_index(hypothesis_context, index),
                reference_context="\n\n".join(source_blocks),
                scorer=scorer,
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                return_all_judgments=True,
            )
            supported = bool(source_results and source_results[0].get("supported"))
            judgments[index]["supported"] = supported
            judgments[index]["evaluated_sources"] = available_sources
            judgments[index]["source_judgments"].append({
                "sources": available_sources,
                "supported": supported,
                "decision_trace": source_results[0].get("decision_trace", []),
            })
    else:
        max_citations = max((len(o["citations"]) for o in occurrences), default=0)
        for citation_index in range(max_citations):
            source_groups: Dict[str, List[int]] = {}
            for index, occurrence in enumerate(occurrences):
                if judgments[index]["supported"] or citation_index >= len(occurrence["citations"]):
                    continue
                source = occurrence["citations"][citation_index]
                source_claims = reference_sources_to_claims.get(source, [])
                if not source_claims:
                    judgments[index]["unavailable_sources"].append(source)
                    continue
                source_groups.setdefault(source, []).append(index)

            for source, indices in source_groups.items():
                source_claims = reference_sources_to_claims[source]
                _, source_results = score_claims_reference(
                    hypothesis_claims=[occurrences[index]["claim"] for index in indices],
                    hypothesis_context=[
                        _context_for_index(hypothesis_context, index)
                        for index in indices
                    ],
                    reference_context=_format_reference_source(source, source_claims),
                    scorer=scorer,
                    user_prompt=user_prompt,
                    system_prompt=system_prompt,
                    return_all_judgments=True,
                )
                for index, source_result in zip(indices, source_results):
                    supported = bool(source_result.get("supported"))
                    judgments[index]["evaluated_sources"].append(source)
                    judgments[index]["source_judgments"].append({
                        "source": source,
                        "supported": supported,
                        "decision_trace": source_result.get("decision_trace", []),
                    })
                    if supported:
                        judgments[index]["supported"] = True
                        occurrence_sources = occurrences[index]["citations"][
                            citation_index + 1:
                        ]
                        judgments[index]["skipped_sources"] = occurrence_sources
                        if occurrence_sources:
                            logger.debug(
                                "Citation precision supported %s at %s; skipped %d later source(s).",
                                occurrences[index]["claim_id"], source, len(occurrence_sources),
                            )

    score = sum(1.0 for judgment in judgments if judgment["supported"]) / len(occurrences)
    return score, judgments


def _score_citation_recall(
    hypothesis_claims: List[str],
    sentences_from_prediction: List[Any],
    hypothesis_context: Union[str, List[str]],
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool,
):
    """Score Cite Recall, allowing a distinct origin context per reference claim."""
    if not isinstance(hypothesis_context, list):
        return score_claims_sentences(
            hypothesis_claims=hypothesis_claims,
            sentences_from_prediction=sentences_from_prediction,
            hypothesis_context=hypothesis_context,
            scorer=scorer,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            return_all_judgments=return_all_judgments,
        )

    if len(hypothesis_context) != len(hypothesis_claims):
        raise ValueError(
            "Per-claim recall context must be parallel to hypothesis_claims."
        )

    supported_count = 0.0
    judgments = []
    for claim, sentence_groups, claim_context in zip(
        hypothesis_claims,
        sentences_from_prediction,
        hypothesis_context,
    ):
        result = score_claims_sentences(
            hypothesis_claims=[claim],
            sentences_from_prediction=[sentence_groups],
            hypothesis_context=claim_context,
            scorer=scorer,
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            return_all_judgments=return_all_judgments,
        )
        if return_all_judgments:
            claim_score, claim_judgments = result
            judgments.extend(claim_judgments)
        else:
            claim_score = result
        supported_count += claim_score

    score = supported_count / len(hypothesis_claims) if hypothesis_claims else 0.0
    if return_all_judgments:
        return score, judgments
    return score




def judge_inference_llm(
    predicted_claims: List[Any],
    predicted_contexts: List[str],
    predicted_videos_to_sentences: List[VideoToSentences],
    reference_claims: List[ClaimToVideos],
    reference_contexts: List[str],
    reference_videos_to_claims: List[VideoToClaims],
    eval_type: str,
    scorer: str,
    system_prompt: str = CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT,
    user_prompt: str = CITATION_VERIFICATION_TEXT_USER_PROMPT,
    unli_config: Optional[Dict[str, Any]] = None,
    api_config: Optional[Dict[str, Any]] = None,
    return_all_judgments: bool = False,
    precision_only: bool = False,
    cached_recall_verdicts: Optional[List[Optional[Dict[str, bool]]]] = None,
    citation_evidence_mode: str = "independent",
    precision_claim_context: str = "none",
    recall_claim_context: str = "none",
) -> List[Dict[str, Any]]:

    """
    Performs inferences where LLM inference is needed.

    Recall always requires LLM inference, while precision may or may not
    depending on eval_type.

    *cached_recall_verdicts*: optional list parallel to topics. Each element is
    a dict mapping claim text -> bool (supported) from a prior scope's recall
    judgments. Cached claims skip the LLM call entirely.

    Claim context is configurable independently by direction. ``none`` (the
    default) and ``decontextualize`` send no auxiliary claim context. ``full``
    uses the full prediction for precision and the full reference for recall.
    ``sentence`` uses the predicted claim occurrence's origin sentence for
    precision and the most local available reference text for recall.
    """
    _validate_citation_evidence_mode(citation_evidence_mode)
    _validate_claim_context_mode(precision_claim_context, "precision")
    _validate_claim_context_mode(recall_claim_context, "recall")
    if eval_type == "collection" and citation_evidence_mode == "joint":
        raise ValueError("Joint citation evidence is not supported for collection evaluation.")

    precision_system_prompt, precision_user_prompt = _citation_prompts_for_context_mode(
        precision_claim_context, system_prompt, user_prompt,
    )
    recall_system_prompt, recall_user_prompt = _citation_prompts_for_context_mode(
        recall_claim_context, system_prompt, user_prompt,
    )

    needs_text_model = eval_type == "reference" or not precision_only
    model = (
        create_scorer(scorer, modality="text", api_config=api_config, unli_config=unli_config)
        if needs_text_model else None
    )
    if eval_type == "reference":
        _warn_clue_context_ignored(model, precision_claim_context, "precision")
    if not precision_only:
        _warn_clue_context_ignored(model, recall_claim_context, "recall")

    scores = []
    for i, pred_claims in enumerate(predicted_claims):
        pred_context = predicted_contexts[i]
        pred_videos_to_sentences = predicted_videos_to_sentences[i]
        ref_claims = reference_claims[i]
        ref_context = reference_contexts[i]
        ref_videos_to_claims = reference_videos_to_claims[i]


        precision = None
        precision_judgments = None
        if eval_type == "reference":
            occurrences = normalize_claim_occurrences(pred_claims)
            precision_context = _occurrence_contexts(
                occurrences, pred_context, precision_claim_context,
            )
            precision, precision_judgments = _score_reference_precision(
                occurrences=occurrences,
                hypothesis_context=precision_context,
                reference_sources_to_claims=ref_videos_to_claims,
                scorer=model,
                user_prompt=precision_user_prompt,
                system_prompt=precision_system_prompt,
                citation_evidence_mode=citation_evidence_mode,
            )

        recall = None
        recall_judgments = None
        if not precision_only:
            topic_cache = cached_recall_verdicts[i] if cached_recall_verdicts else None
            all_ref_claim_texts = list(ref_claims.keys())

            uncached_claims = [c for c in all_ref_claim_texts if not topic_cache or c not in topic_cache] if topic_cache else all_ref_claim_texts

            if not uncached_claims and topic_cache:
                n_sup = sum(1.0 for c in all_ref_claim_texts if topic_cache.get(c))
                recall = n_sup / len(all_ref_claim_texts) if all_ref_claim_texts else 0.0
                if return_all_judgments:
                    recall_judgments = [
                        {
                            "claim": c,
                            "supported": bool(topic_cache.get(c)),
                            "cached": True,
                            "decision_trace": [],
                        }
                        for c in all_ref_claim_texts
                    ]
                logger.info("cite recall: %d/%d claims fully cached", len(all_ref_claim_texts), len(all_ref_claim_texts))
            else:
                if topic_cache and uncached_claims:
                    logger.info("cite recall: %d/%d claims cached, %d need LLM",
                                len(all_ref_claim_texts) - len(uncached_claims), len(all_ref_claim_texts), len(uncached_claims))

                hypothesis_claims = []
                sentences_from_prediction = []
                for claim in uncached_claims:
                    supportive_videos = ref_claims[claim]
                    pred_sentence_groups = []
                    for video in supportive_videos:
                        sentences = pred_videos_to_sentences.get(video, [])
                        pred_sentence_groups.append({
                            "source_id": video,
                            "occurrences": sentences,
                        })
                    sentences_from_prediction.append(pred_sentence_groups)
                    hypothesis_claims.append(claim)

                need_judgments = return_all_judgments or bool(topic_cache)
                recall_context = _reference_claim_contexts(
                    uncached_claims, ref_context, recall_claim_context,
                )
                result = _score_citation_recall(
                    hypothesis_claims=hypothesis_claims,
                    sentences_from_prediction=sentences_from_prediction,
                    hypothesis_context=recall_context,
                    scorer=model,
                    user_prompt=recall_user_prompt,
                    system_prompt=recall_system_prompt,
                    return_all_judgments=need_judgments,
                )

                if topic_cache:
                    _, fresh_judgments = result
                    fresh_by_claim = {j["claim"]: j for j in fresh_judgments}
                    merged = []
                    n_sup = 0.0
                    for c in all_ref_claim_texts:
                        if c in topic_cache:
                            judgment = {
                                "claim": c,
                                "supported": bool(topic_cache[c]),
                                "cached": True,
                                "decision_trace": [],
                            }
                        else:
                            judgment = dict(fresh_by_claim[c])
                            judgment["cached"] = False
                        supported = bool(judgment["supported"])
                        if supported:
                            n_sup += 1.0
                        merged.append(judgment)
                    recall = n_sup / len(all_ref_claim_texts) if all_ref_claim_texts else 0.0
                    recall_judgments = merged if return_all_judgments else None
                else:
                    if return_all_judgments:
                        recall, recall_judgments = result
                    else:
                        recall = result

        entry = {"precision": precision, "recall": recall}
        if return_all_judgments:
            entry["precision_judgments"] = precision_judgments
            entry["recall_judgments"] = recall_judgments
        scores.append(entry)

    return scores



def judge_inference_vlm(
    predicted_claims: List[Any],
    predicted_contexts: List[str],
    scorer: str,
    unli_config: Optional[Dict[str, Any]] = None,
    api_config: Optional[Dict[str, Any]] = None,
    return_all_judgments: bool = False,
    citation_evidence_mode: str = "independent",
    precision_claim_context: str = "none",
    collection_source_paths: Optional[List[Mapping[str, str]]] = None,
    video_verification_policy: str = "default",
) -> List[Dict[str, Any]]:
    """
    Performs all inferences where VLM inference is needed.
    """
    _validate_citation_evidence_mode(citation_evidence_mode)
    _validate_claim_context_mode(precision_claim_context, "precision")
    _validate_video_verification_policy(video_verification_policy)
    if citation_evidence_mode == "joint":
        raise ValueError("Joint citation evidence is not supported for collection evaluation.")
    if (
        collection_source_paths is not None
        and len(collection_source_paths) != len(predicted_claims)
    ):
        raise ValueError(
            "collection_source_paths must contain one source-to-path mapping "
            "per prediction instance."
        )

    no_context = precision_claim_context in ("none", "decontextualize")
    if video_verification_policy == "strict_visual":
        precision_system_prompt = STRICT_VISUAL_VERIFICATION_SYSTEM_PROMPT
        precision_user_prompt = (
            STRICT_VISUAL_VERIFICATION_NO_CONTEXT_USER_PROMPT
            if no_context
            else STRICT_VISUAL_VERIFICATION_USER_PROMPT
        )
    elif no_context:
        precision_system_prompt = CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_SYSTEM_PROMPT
        precision_user_prompt = CLAIM_VERIFICATION_VIDEOS_NO_CONTEXT_USER_PROMPT
    else:
        precision_system_prompt = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT
        precision_user_prompt = CLAIM_VERIFICATION_VIDEOS_USER_PROMPT

    model = create_scorer(scorer, modality="video", api_config=api_config, unli_config=unli_config)
    _warn_clue_context_ignored(model, precision_claim_context, "precision")


    scores = []
    for i, pred_claims in enumerate(predicted_claims):
        pred_context = predicted_contexts[i]
        source_paths = (
            collection_source_paths[i]
            if collection_source_paths is not None
            else None
        )
        occurrences = normalize_claim_occurrences(pred_claims)
        occurrence_contexts = _occurrence_contexts(
            occurrences, pred_context, precision_claim_context,
        )
        precision_judgments = [
            _new_precision_judgment(occurrence, citation_evidence_mode)
            for occurrence in occurrences
        ]

        max_citations = max((len(o["citations"]) for o in occurrences), default=0)
        for citation_index in range(max_citations):
            source_groups: Dict[str, List[int]] = {}
            for index, occurrence in enumerate(occurrences):
                if (
                    precision_judgments[index]["supported"]
                    or citation_index >= len(occurrence["citations"])
                ):
                    continue
                source = occurrence["citations"][citation_index]
                context_path = source_paths.get(source) if source_paths is not None else source
                if not context_path or not os.path.exists(context_path):
                    logger.warning(
                        "Collection source %s has no available local media%s. "
                        "Treating it as unavailable.",
                        source,
                        f" at {context_path}" if context_path else "",
                    )
                    precision_judgments[index]["unavailable_sources"].append(source)
                    continue
                source_groups.setdefault(source, []).append(index)

            for source, indices in source_groups.items():
                context_path = source_paths[source] if source_paths is not None else source
                _, source_results = score_claims_collection(
                    hypothesis_claims=[occurrences[index]["claim"] for index in indices],
                    hypothesis_context=[
                        _context_for_index(occurrence_contexts, index)
                        for index in indices
                    ],
                    reference_contexts=[context_path],
                    scorer=model,
                    system_prompt=precision_system_prompt,
                    user_prompt=precision_user_prompt,
                    return_all_judgments=True,
                )
                for index, source_result in zip(indices, source_results):
                    supported = bool(source_result.get("supported"))
                    precision_judgments[index]["evaluated_sources"].append(source)
                    source_judgment = {
                        "source": source,
                        "context_path": context_path,
                        "supported": supported,
                        "decision_trace": source_result.get("decision_trace", []),
                    }
                    preparation = _compact_video_preparation_record(
                        model, context_path
                    )
                    if preparation is not None:
                        source_judgment["video_preparation"] = preparation
                    precision_judgments[index]["source_judgments"].append(
                        source_judgment
                    )
                    if supported:
                        precision_judgments[index]["supported"] = True
                        precision_judgments[index]["skipped_sources"] = occurrences[index][
                            "citations"
                        ][citation_index + 1:]

        precision = (
            sum(1.0 for judgment in precision_judgments if judgment["supported"]) / len(occurrences)
            if occurrences else 0.0
        )
        entry = {"precision": precision}
        if return_all_judgments:
            entry["precision_judgments"] = precision_judgments
        scores.append(entry)

    return scores


def f1_score(
    predicted_contexts: List[str],
    predicted_claims: List[Any],
    predicted_videos_to_sentences: List[VideoToSentences],
    reference_contexts: List[str],
    reference_claims: List[ClaimToVideos],
    reference_videos_to_claims: List[VideoToClaims],
    eval_type: str,
    text_scorer: str,
    video_scorer: str,
    unli_config: Optional[Dict[str, Any]] = None,
    api_config: Optional[Dict[str, Any]] = None,
    return_all_judgments: bool = False,
    precision_only: bool = False,
    cached_recall_verdicts: Optional[List[Optional[Dict[str, bool]]]] = None,
    citation_evidence_mode: str = "independent",
    precision_claim_context: str = "none",
    recall_claim_context: str = "none",
    collection_source_paths: Optional[List[Mapping[str, str]]] = None,
    video_verification_policy: str = "default",
) -> List[Dict[str, Any]]:
    """
    Compute the F1 score for claim verification.
    """

    _validate_citation_evidence_mode(citation_evidence_mode)
    _validate_claim_context_mode(precision_claim_context, "precision")
    _validate_claim_context_mode(recall_claim_context, "recall")
    _validate_video_verification_policy(video_verification_policy)
    if eval_type == "collection" and citation_evidence_mode == "joint":
        raise ValueError("Joint citation evidence is not supported for collection evaluation.")

    judged_outputs_llm = judge_inference_llm(
        predicted_claims=predicted_claims,
        predicted_contexts=predicted_contexts,
        predicted_videos_to_sentences=predicted_videos_to_sentences,
        reference_claims=reference_claims,
        reference_contexts=reference_contexts,
        reference_videos_to_claims=reference_videos_to_claims,
        eval_type=eval_type,
        scorer=text_scorer,
        unli_config=unli_config,
        api_config=api_config,
        return_all_judgments=return_all_judgments,
        precision_only=precision_only,
        cached_recall_verdicts=cached_recall_verdicts,
        citation_evidence_mode=citation_evidence_mode,
        precision_claim_context=precision_claim_context,
        recall_claim_context=recall_claim_context,
    )

    if eval_type == "collection":
        judged_outputs_vlm = judge_inference_vlm(
            predicted_claims=predicted_claims,
            predicted_contexts=predicted_contexts,
            scorer=video_scorer,
            unli_config=unli_config,
            api_config=api_config,
            return_all_judgments=return_all_judgments,
            citation_evidence_mode=citation_evidence_mode,
            precision_claim_context=precision_claim_context,
            collection_source_paths=collection_source_paths,
            video_verification_policy=video_verification_policy,
        )

    merged_scores = []
    for i, score in enumerate(judged_outputs_llm):
        if eval_type == "collection":
            score['precision'] = judged_outputs_vlm[i]['precision']
            if return_all_judgments:
                score['precision_judgments'] = judged_outputs_vlm[i]['precision_judgments']

        precision = score["precision"]
        recall = score.get("recall")
        if recall is None:
            f1 = None
        elif precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * (precision * recall) / (precision + recall)

        score["f1"] = f1

        merged_scores.append(score)

    return merged_scores
