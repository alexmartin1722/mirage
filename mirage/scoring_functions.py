from collections.abc import Mapping, Sequence
from typing import List, Dict, Any, Optional, Tuple, Union

from mirage.utils import _sanity_check_sources
from mirage.verdicts import (
    BinaryDecision,
    BinaryDecisionError,
    parse_generated_token,
    request_binary_decisions,
)

import logging
logger = logging.getLogger(__name__)


def _parse_verdict(generated_text, scorer_name=None):
    """Strict compatibility wrapper returning a Boolean verdict.

    New code should use :func:`request_binary_decisions`.  This name remains
    available for callers that imported the old helper, but malformed output
    now raises instead of being silently converted to an unsupported claim.
    """

    if scorer_name == "CLUE":
        if isinstance(generated_text, bool) or not isinstance(generated_text, (int, float)):
            raise BinaryDecisionError("CLUE verdict must be a numeric probability.")
        decision = request_binary_decisions(
            _StaticScorer([generated_text]), expected_count=1, prompts=[""]
        )[0]
        return decision.supported
    return parse_generated_token(generated_text).supported


class _StaticScorer:
    """Internal adapter used only by the legacy ``_parse_verdict`` wrapper."""

    def __init__(self, values):
        self.values = values

    def score(self, **_kwargs):
        return self.values


def _request_score_batch(
    scorer,
    *,
    prompts: List[str],
    system_prompt: str,
    claims: Optional[List[str]] = None,
    contexts: Optional[List[str]] = None,
    context_path: Optional[str] = None,
) -> List[BinaryDecision]:
    """Request one validated decision per prompt from any scorer backend."""

    if not prompts:
        return []
    if scorer.model_name == "CLUE":
        if claims is None or contexts is None:
            raise BinaryDecisionError("CLUE scoring requires aligned claims and contexts.")
        return request_binary_decisions(
            scorer,
            expected_count=len(prompts),
            claims=claims,
            contexts=contexts,
        )

    kwargs = {"prompts": prompts, "system_prompt": system_prompt}
    if context_path is not None:
        kwargs["context_path"] = context_path
    return request_binary_decisions(
        scorer,
        expected_count=len(prompts),
        **kwargs,
    )


def _trace(decision: BinaryDecision, **metadata: Any) -> Dict[str, Any]:
    return {**metadata, "decision": decision.to_dict()}


def score_claims_reference_paired(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_claims: List[str],
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """Verify each hypothesis claim against each reference claim individually.

    A hypothesis claim is supported if ANY reference claim supports it.
    """
    if not hypothesis_claims:
        return (0.0, []) if return_all_judgments else 0.0

    verified = [False] * len(hypothesis_claims)
    decision_traces: List[List[Dict[str, Any]]] = [
        [] for _ in hypothesis_claims
    ]

    for reference_claim_index, ref_claim in enumerate(reference_claims):
        unverified = [(i, hypothesis_claims[i]) for i in range(len(hypothesis_claims)) if not verified[i]]
        if not unverified:
            break

        prompts = []
        for idx, claim in unverified:
            ctx = hypothesis_context[idx] if isinstance(hypothesis_context, list) else hypothesis_context
            prompt_text = user_prompt.replace("[PUT_CONTEXT_HERE]", ctx)
            prompt_text = prompt_text.replace("[PUT_CLAIM_HERE]", claim)
            prompt_text = prompt_text.replace("[PUT_VERIFICATION_CONTEXT_HERE]", ref_claim)
            prompts.append(prompt_text)

        claims_batch = [claim for _, claim in unverified]
        decisions = _request_score_batch(
            scorer,
            prompts=prompts,
            system_prompt=system_prompt,
            claims=claims_batch,
            contexts=[ref_claim] * len(claims_batch),
        )

        for (original_index, _), decision in zip(unverified, decisions):
            decision_traces[original_index].append(
                _trace(decision, reference_claim_index=reference_claim_index)
            )
            if decision.supported:
                verified[original_index] = True

    score = sum(1.0 for v in verified if v) / len(hypothesis_claims)
    if return_all_judgments:
        judgments = [
            {
                "claim": claim,
                "supported": verified[index],
                "decision_trace": decision_traces[index],
            }
            for index, claim in enumerate(hypothesis_claims)
        ]
        return score, judgments
    return score


def score_claims_reference_windowed(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_claims: List[str],
    scorer,
    system_prompt: str,
    user_prompt: str,
    window_size: int = 100,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """Verify hypothesis claims against sliding windows of reference claims.

    Reference claims are grouped into windows of *window_size*. A hypothesis
    claim is supported if ANY window's concatenated text supports it.
    """
    if not hypothesis_claims:
        return (0.0, []) if return_all_judgments else 0.0

    windows = []
    for start in range(0, len(reference_claims), window_size):
        window_claims = reference_claims[start:start + window_size]
        windows.append(" ".join(window_claims))

    verified = [False] * len(hypothesis_claims)
    decision_traces: List[List[Dict[str, Any]]] = [
        [] for _ in hypothesis_claims
    ]

    for window_index, window_text in enumerate(windows):
        unverified = [(i, hypothesis_claims[i]) for i in range(len(hypothesis_claims)) if not verified[i]]
        if not unverified:
            break

        prompts = []
        for idx, claim in unverified:
            ctx = hypothesis_context[idx] if isinstance(hypothesis_context, list) else hypothesis_context
            prompt_text = user_prompt.replace("[PUT_CONTEXT_HERE]", ctx)
            prompt_text = prompt_text.replace("[PUT_CLAIM_HERE]", claim)
            prompt_text = prompt_text.replace("[PUT_VERIFICATION_CONTEXT_HERE]", window_text)
            prompts.append(prompt_text)

        claims_batch = [claim for _, claim in unverified]
        decisions = _request_score_batch(
            scorer,
            prompts=prompts,
            system_prompt=system_prompt,
            claims=claims_batch,
            contexts=[window_text] * len(claims_batch),
        )

        for (original_index, _), decision in zip(unverified, decisions):
            decision_traces[original_index].append(
                _trace(decision, window_index=window_index)
            )
            if decision.supported:
                verified[original_index] = True

    score = sum(1.0 for v in verified if v) / len(hypothesis_claims)
    if return_all_judgments:
        judgments = [
            {
                "claim": claim,
                "supported": verified[index],
                "decision_trace": decision_traces[index],
            }
            for index, claim in enumerate(hypothesis_claims)
        ]
        return score, judgments
    return score


def score_claims_reference_sentence_windowed(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_sentences: List[str],
    scorer,
    system_prompt: str,
    user_prompt: str,
    window_size: int = 50,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """Verify hypothesis claims against sliding windows of reference sentences.

    Like windowed, but windows over sentences (natural text units) rather than
    individual claims. A hypothesis claim is supported if ANY window supports it.
    """
    if not hypothesis_claims:
        return (0.0, []) if return_all_judgments else 0.0

    windows = []
    for start in range(0, len(reference_sentences), window_size):
        window_sents = reference_sentences[start:start + window_size]
        windows.append(" ".join(window_sents))

    verified = [False] * len(hypothesis_claims)
    decision_traces: List[List[Dict[str, Any]]] = [
        [] for _ in hypothesis_claims
    ]

    for window_index, window_text in enumerate(windows):
        unverified = [(i, hypothesis_claims[i]) for i in range(len(hypothesis_claims)) if not verified[i]]
        if not unverified:
            break

        prompts = []
        for idx, claim in unverified:
            ctx = hypothesis_context[idx] if isinstance(hypothesis_context, list) else hypothesis_context
            prompt_text = user_prompt.replace("[PUT_CONTEXT_HERE]", ctx)
            prompt_text = prompt_text.replace("[PUT_CLAIM_HERE]", claim)
            prompt_text = prompt_text.replace("[PUT_VERIFICATION_CONTEXT_HERE]", window_text)
            prompts.append(prompt_text)

        claims_batch = [claim for _, claim in unverified]
        decisions = _request_score_batch(
            scorer,
            prompts=prompts,
            system_prompt=system_prompt,
            claims=claims_batch,
            contexts=[window_text] * len(claims_batch),
        )

        for (original_index, _), decision in zip(unverified, decisions):
            decision_traces[original_index].append(
                _trace(decision, sentence_window_index=window_index)
            )
            if decision.supported:
                verified[original_index] = True

    score = sum(1.0 for v in verified if v) / len(hypothesis_claims)
    if return_all_judgments:
        judgments = [
            {
                "claim": claim,
                "supported": verified[index],
                "decision_trace": decision_traces[index],
            }
            for index, claim in enumerate(hypothesis_claims)
        ]
        return score, judgments
    return score


def score_claims_reference(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_context: str,
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """
    Scores claims against a reference context (text),
    returning the proportion of supported claims and optionally the judgment
    for each claim.

    Args:
        hypothesis_claims (List[str]): List of claims to verify.
        hypothesis_context (Union[str, List[str]]): Context where the claims came from.
            A single string applies to all claims; a list provides per-claim context.
        reference_context (str): Reference text to verify claims against.
        scorer (Text2TextHfScorer | Text2TextVLLMScorer): Scorer object to compute the support scores.
        system_prompt (str): The system prompt to use for evaluation.
        user_prompt (str): The prompt to use for evaluation.
        return_all_judgments (bool): Whether to return the judgment for each claim.
    Returns:
        score (float): Proportion of claims supported by the reference context.
        judgments (List[Dict[str, Any]]): List of judgments for each claim if return_all_judgments is True.
    """

    # prepare the prompts
    prompts = []
    claims = []
    verification_contexts = []
    for i, claim in enumerate(hypothesis_claims):
        ctx = hypothesis_context[i] if isinstance(hypothesis_context, list) else hypothesis_context
        prompt_text = user_prompt.replace("[PUT_CONTEXT_HERE]", ctx)
        prompt_text = prompt_text.replace("[PUT_CLAIM_HERE]", claim)
        prompt_text = prompt_text.replace("[PUT_VERIFICATION_CONTEXT_HERE]", reference_context)
        prompts.append(prompt_text)
        claims.append(claim)
        verification_contexts.append(reference_context)

    decisions = _request_score_batch(
        scorer,
        prompts=prompts,
        system_prompt=system_prompt,
        claims=claims,
        contexts=verification_contexts,
    )

    score = sum(1.0 for decision in decisions if decision.supported)
    if return_all_judgments:
        judgments = [
            {
                "claim": claim,
                "supported": decision.supported,
                "decision_trace": [_trace(decision)],
            }
            for claim, decision in zip(hypothesis_claims, decisions)
        ]

    # proportion of claims supported
    score = score / len(hypothesis_claims) if hypothesis_claims else 0.0

    if return_all_judgments:
        return score, judgments
    return score


def score_claims_collection_single_source(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_contexts: List[str],
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """
    Scores claims against a collection of reference contexts (text or video),
    returning the proportion of supported claims and optionally the judgment
    for each claim.

    Iterates through the reference contexts and if ANY context supports the claim,
    it is scored as supported.

    Args:
        hypothesis_claims (List[str]): List of claims to verify.
        hypothesis_context (Union[str, List[str]]): Context where the claims came from.
            A single string applies to all claims; a list provides per-claim context.
        reference_contexts (List[str]): List of reference contexts to verify claims against.
        scorer (Text2TextHfScorer | Text2TextVLLMScorer | Text2VideoVLLMScorer | Text2VideoHfScorer): Scorer object to compute the support scores.
        system_prompt (str): The system prompt to use for evaluation.
        user_prompt (str): The prompt to use for evaluation.
        return_all_judgments (bool): Whether to return the judgment for each claim.
    Returns:
        score (float): Proportion of claims supported by any of the reference contexts.
        judgments (List[Dict[str, Any]]): List of judgments for each claim if return_all_judgments is True.
    """

    # prepare the prompts
    prompts = []
    claims = []
    for i, claim in enumerate(hypothesis_claims):
        ctx = hypothesis_context[i] if isinstance(hypothesis_context, list) else hypothesis_context
        prompt_text = user_prompt.replace("[PUT_CONTEXT_HERE]", ctx)
        prompt_text = prompt_text.replace("[PUT_CLAIM_HERE]", claim)
        prompts.append(prompt_text)
        claims.append(claim)

    verified_prompt = [False] * len(prompts)
    decision_traces: List[List[Dict[str, Any]]] = [
        [] for _ in hypothesis_claims
    ]
    for context_index, context in enumerate(reference_contexts):
        unverified = [(i, prompts[i], claims[i]) for i in range(len(prompts)) if not verified_prompt[i]]
        if not unverified:
            break
        prompts_for_batch_inference = [p for _, p, _ in unverified]
        logger.info(f"Scoring {len(prompts_for_batch_inference)} claims against current context.")

        claims_for_batch = [claim for _, _, claim in unverified]
        decisions = _request_score_batch(
            scorer,
            prompts=prompts_for_batch_inference,
            system_prompt=system_prompt,
            claims=claims_for_batch,
            contexts=[context],
            context_path=context,
        )

        for (original_index, _, _), decision in zip(unverified, decisions):
            decision_traces[original_index].append(
                _trace(
                    decision,
                    context_index=context_index,
                    context_path=context,
                )
            )
            if decision.supported:
                verified_prompt[original_index] = True

        if all(verified_prompt):
            logger.info("All claims have been verified as supported; stopping further checks.")
            break

    # proportion of claims supported
    score = sum(1.0 for v in verified_prompt if v) / len(hypothesis_claims) if hypothesis_claims else 0.0

    if return_all_judgments:
        judgments = [
            {
                "claim": claim,
                "supported": verified_prompt[index],
                "decision_trace": decision_traces[index],
            }
            for index, claim in enumerate(hypothesis_claims)
        ]
        return score, judgments

    return score


def score_claims_collection_multi_source(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_contexts: List[str],
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    raise NotImplementedError("Multi-source scoring not implemented yet.")



def score_claims_collection(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_contexts: List[str],
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool = False,
    collection_type: str = "single_source"  # or "multi_source"
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """
    calls either single_source or multi_source based on the input
    """

    # first do a sanity check on the sources
    _sanity_check_sources(reference_contexts) # this raises an error if any source is invalid

    if collection_type == "single_source":
        return score_claims_collection_single_source(
            hypothesis_claims=hypothesis_claims,
            hypothesis_context=hypothesis_context,
            reference_contexts=reference_contexts,
            scorer=scorer,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            return_all_judgments=return_all_judgments
        )
    elif collection_type == "multi_source":
        return score_claims_collection_multi_source(
            hypothesis_claims=hypothesis_claims,
            hypothesis_context=hypothesis_context,
            reference_contexts=reference_contexts,
            scorer=scorer,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            return_all_judgments=return_all_judgments
        )
    else:
        raise ValueError(f"Unknown collection eval type: {collection_type}. Must be 'single_source' or 'multi_source'.")


def _sentence_occurrence_provenance(
    raw_occurrence: Any,
    *,
    source_id: Optional[str],
    sentence_group_index: int,
    sentence_occurrence_index: int,
) -> Optional[Dict[str, Any]]:
    """Normalize one Cite Recall sentence occurrence without deduplicating it."""

    if isinstance(raw_occurrence, str):
        sentence = raw_occurrence
        occurrence: Mapping[str, Any] = {}
    elif isinstance(raw_occurrence, Mapping):
        sentence = raw_occurrence.get("sentence", raw_occurrence.get("text"))
        occurrence = raw_occurrence
    else:
        raise TypeError(
            "Cite Recall sentence occurrences must be strings or mappings."
        )

    if not isinstance(sentence, str):
        raise TypeError("Each Cite Recall sentence occurrence must contain string text.")
    if not sentence.strip():
        return None

    provenance: Dict[str, Any] = {
        "sentence_group_index": sentence_group_index,
        "sentence_occurrence_index": sentence_occurrence_index,
        "sentence": sentence,
    }
    resolved_source = source_id
    if resolved_source is None:
        raw_source = occurrence.get(
            "source_id", occurrence.get("source", occurrence.get("video_id"))
        )
        if raw_source is not None:
            resolved_source = str(raw_source)
    if resolved_source is not None:
        provenance["source_id"] = resolved_source

    occurrence_id = occurrence.get(
        "occurrence_id", occurrence.get("sentence_occurrence_id", occurrence.get("id"))
    )
    if occurrence_id is not None:
        provenance["occurrence_id"] = str(occurrence_id)
    if "sentence_index" in occurrence:
        provenance["sentence_index"] = occurrence["sentence_index"]
    return provenance


def _normalize_sentence_evidence_groups(
    sentence_groups: Any,
    *,
    claim: str,
) -> List[Dict[str, Any]]:
    """Flatten source groups to ordered, independently judged occurrences.

    New callers pass groups shaped as ``{"source_id": ..., "occurrences": [...]}``.
    Legacy ``[[sentence, ...], ...]`` inputs remain accepted, but cannot provide
    source IDs or stable report-level occurrence IDs.
    """

    if not isinstance(sentence_groups, Sequence) or isinstance(
        sentence_groups, (str, bytes)
    ):
        raise TypeError(
            "Each Cite Recall claim must map to a sequence of source sentence groups."
        )

    flattened: List[Dict[str, Any]] = []
    for group_index, raw_group in enumerate(sentence_groups):
        source_id: Optional[str] = None
        if isinstance(raw_group, Mapping):
            raw_source = raw_group.get(
                "source_id", raw_group.get("source", raw_group.get("video_id"))
            )
            if raw_source is not None:
                source_id = str(raw_source)
            if "occurrences" in raw_group:
                raw_occurrences = raw_group["occurrences"]
            elif "sentence_occurrences" in raw_group:
                raw_occurrences = raw_group["sentence_occurrences"]
            elif "sentences" in raw_group:
                raw_occurrences = raw_group["sentences"]
            elif "sentence" in raw_group or "text" in raw_group:
                raw_occurrences = [raw_group]
            else:
                raise ValueError(
                    "Cite Recall source groups must contain occurrences or sentences."
                )
        else:
            raw_occurrences = raw_group

        if isinstance(raw_occurrences, (str, Mapping)):
            raw_occurrences = [raw_occurrences]
        elif not isinstance(raw_occurrences, Sequence):
            raise TypeError(
                "Cite Recall source-group occurrences must be a sequence."
            )

        group_had_evidence = False
        for occurrence_index, raw_occurrence in enumerate(raw_occurrences):
            provenance = _sentence_occurrence_provenance(
                raw_occurrence,
                source_id=source_id,
                sentence_group_index=group_index,
                sentence_occurrence_index=occurrence_index,
            )
            if provenance is not None:
                group_had_evidence = True
                flattened.append(provenance)
        if not group_had_evidence:
            logger.warning(
                "Empty sentence group for claim '%s', skipping citation",
                claim[:80],
            )
    return flattened


def score_claims_sentences(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    sentences_from_prediction: List[Any],
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """Score binary Cite Recall over individual sentence/source cells.

    For each reference claim, every prediction sentence occurrence that cites a
    valid source is a separate verification context.  The claim is supported
    when any occurrence is supported (the binary max over occurrences and
    sources).  Separate report sentences are never concatenated.  Evidence is
    visited in deterministic source/occurrence order and later cells are skipped
    after the first positive decision for that claim.
    """

    if len(sentences_from_prediction) != len(hypothesis_claims):
        raise ValueError(
            "sentences_from_prediction must contain one source-group sequence "
            "per hypothesis claim."
        )
    if isinstance(hypothesis_context, list) and len(hypothesis_context) != len(
        hypothesis_claims
    ):
        raise ValueError(
            "Per-claim hypothesis_context must be parallel to hypothesis_claims."
        )
    if not hypothesis_claims:
        return (0.0, []) if return_all_judgments else 0.0

    evidence_by_claim = [
        _normalize_sentence_evidence_groups(groups, claim=claim)
        for claim, groups in zip(hypothesis_claims, sentences_from_prediction)
    ]
    positions = [0] * len(hypothesis_claims)
    supported = [False] * len(hypothesis_claims)
    decision_traces: List[List[Dict[str, Any]]] = [
        [] for _ in hypothesis_claims
    ]
    evaluated_evidence: List[List[Dict[str, Any]]] = [
        [] for _ in hypothesis_claims
    ]
    skipped_evidence: List[List[Dict[str, Any]]] = [
        [] for _ in hypothesis_claims
    ]

    # Evaluate at most one next occurrence per unresolved claim in each batch.
    # This keeps batching across claims while making the early-stop order exact.
    while True:
        pending = []
        for claim_index, claim in enumerate(hypothesis_claims):
            if supported[claim_index] or positions[claim_index] >= len(
                evidence_by_claim[claim_index]
            ):
                continue
            evidence = evidence_by_claim[claim_index][positions[claim_index]]
            positions[claim_index] += 1
            claim_context = (
                hypothesis_context[claim_index]
                if isinstance(hypothesis_context, list)
                else hypothesis_context
            )
            prompt_text = user_prompt.replace("[PUT_CONTEXT_HERE]", claim_context)
            prompt_text = prompt_text.replace("[PUT_CLAIM_HERE]", claim)
            prompt_text = prompt_text.replace(
                "[PUT_VERIFICATION_CONTEXT_HERE]", evidence["sentence"]
            )
            pending.append((claim_index, claim, evidence, prompt_text))

        if not pending:
            break

        decisions = _request_score_batch(
            scorer,
            prompts=["" if scorer.model_name == "CLUE" else item[3] for item in pending],
            system_prompt=system_prompt,
            claims=[item[1] for item in pending],
            contexts=[item[2]["sentence"] for item in pending],
        )
        for (claim_index, _claim, evidence, _prompt), decision in zip(
            pending, decisions
        ):
            trace = _trace(decision, **evidence)
            decision_traces[claim_index].append(trace)
            evaluated_evidence[claim_index].append({
                **evidence,
                "supported": decision.supported,
                "decision": decision.to_dict(),
            })
            if decision.supported:
                supported[claim_index] = True
                skipped_evidence[claim_index] = [
                    dict(item)
                    for item in evidence_by_claim[claim_index][positions[claim_index]:]
                ]

    score = sum(1.0 for value in supported if value) / len(hypothesis_claims)
    if return_all_judgments:
        judgments = [
            {
                "claim": claim,
                "supported": supported[index],
                "decision_trace": decision_traces[index],
                "evaluated_evidence": evaluated_evidence[index],
                "skipped_evidence": skipped_evidence[index],
            }
            for index, claim in enumerate(hypothesis_claims)
        ]
        return score, judgments
    return score
