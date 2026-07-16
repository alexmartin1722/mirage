from typing import Any, Dict, List, Optional, Union
import logging

from mirage.prompts import (
    CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT, CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT, CLAIM_VERIFICATION_TEXT_USER_PROMPT,
)

from mirage.models import create_scorer

from mirage.scoring_functions import (
    score_claims_reference, score_claims_collection,
    score_claims_reference_paired, score_claims_reference_windowed,
    score_claims_reference_sentence_windowed,
)

logger = logging.getLogger(__name__)



def _score_with_strategy(
    strategy: str,
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    reference_context: str,
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool,
    reference_claims: Optional[List[str]] = None,
    reference_sentences: Optional[List[str]] = None,
    window_size: int = 100,
):
    """Dispatch to the right scoring function based on verification strategy."""
    if strategy == "paired":
        if reference_claims is None:
            logger.warning("paired strategy requires reference_claims; falling back to full_text")
            strategy = "full_text"
        else:
            return score_claims_reference_paired(
                hypothesis_claims=hypothesis_claims,
                hypothesis_context=hypothesis_context,
                reference_claims=reference_claims,
                scorer=scorer,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                return_all_judgments=return_all_judgments,
            )
    if strategy == "claim_window":
        if reference_claims is None:
            logger.warning("claim_window strategy requires reference_claims; falling back to full_text")
            strategy = "full_text"
        else:
            return score_claims_reference_windowed(
                hypothesis_claims=hypothesis_claims,
                hypothesis_context=hypothesis_context,
                reference_claims=reference_claims,
                scorer=scorer,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                window_size=window_size,
                return_all_judgments=return_all_judgments,
            )
    if strategy == "sentence_window":
        if reference_sentences is None:
            logger.warning("sentence_window strategy requires reference_sentences; falling back to full_text")
            strategy = "full_text"
        else:
            return score_claims_reference_sentence_windowed(
                hypothesis_claims=hypothesis_claims,
                hypothesis_context=hypothesis_context,
                reference_sentences=reference_sentences,
                scorer=scorer,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                window_size=window_size,
                return_all_judgments=return_all_judgments,
            )
    return score_claims_reference(
        hypothesis_claims=hypothesis_claims,
        hypothesis_context=hypothesis_context,
        reference_context=reference_context,
        scorer=scorer,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        return_all_judgments=return_all_judgments,
    )


def judge_inference_llm(
    predicted_claims: List[List[str]],
    predicted_contexts: List[str],
    reference_claims: List[List[str]],
    reference_contexts: List[str],
    eval_type: str,
    scorer: str,
    system_prompt: str = CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    user_prompt: str = CLAIM_VERIFICATION_TEXT_USER_PROMPT,
    unli_config: Optional[Dict[str, Any]] = None,
    api_config: Optional[Dict[str, Any]] = None,
    return_all_judgments: bool = False,
    precision_only: bool = False,
    predicted_claim_contexts: Optional[List[Union[str, List[str]]]] = None,
    reference_claim_contexts: Optional[List[Union[str, List[str]]]] = None,
    precision_system_prompt: Optional[str] = None,
    precision_user_prompt: Optional[str] = None,
    recall_system_prompt: Optional[str] = None,
    recall_user_prompt: Optional[str] = None,
    precision_verification_strategy: str = "full_text",
    recall_verification_strategy: str = "full_text",
    window_size: int = 100,
    predicted_sentences: Optional[List[List[str]]] = None,
    reference_sentences: Optional[List[List[str]]] = None,
    cached_recall_verdicts: Optional[List[Optional[Dict[str, bool]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Performs all inferences where LLM inference is needed.

    Recall always requires LLM inference, while precision may or may not
    depending on eval_type.

    *predicted_claim_contexts* / *reference_claim_contexts* override the
    hypothesis_context used for precision / recall respectively. Each entry
    is either a single string (shared across claims) or a list of per-claim
    strings. When ``None``, falls back to the full prediction / reference text.

    Per-direction prompt overrides (e.g. *precision_system_prompt*) let each
    direction use different prompts (e.g. no-context for precision, full for
    recall). When ``None``, falls back to *system_prompt* / *user_prompt*.

    Verification strategies control how the verification context is structured:
    - ``full_text``: pass the entire reference/prediction text (default)
    - ``paired``: verify claim-to-claim; supported if any single claim matches
    - ``claim_window``: group claims into windows of *window_size*
    - ``sentence_window``: group sentences into windows of *window_size*

    *cached_recall_verdicts*: optional list parallel to topics. Each element is
    a dict mapping claim text -> bool (supported) from a prior scope's recall
    judgments. Cached claims skip the LLM call entirely.
    """

    p_sys = precision_system_prompt or system_prompt
    p_usr = precision_user_prompt or user_prompt
    r_sys = recall_system_prompt or system_prompt
    r_usr = recall_user_prompt or user_prompt

    model = create_scorer(scorer, modality="text", api_config=api_config, unli_config=unli_config) if not precision_only else None
    scores = []
    for i, pred_claims in enumerate(predicted_claims):
        pred_context = predicted_contexts[i]
        ref_claims = reference_claims[i]
        ref_context = reference_contexts[i]

        prec_hyp_ctx = predicted_claim_contexts[i] if predicted_claim_contexts else pred_context
        rec_hyp_ctx = reference_claim_contexts[i] if reference_claim_contexts else ref_context

        pred_sents_i = predicted_sentences[i] if predicted_sentences else None
        ref_sents_i = reference_sentences[i] if reference_sentences else None

        precision = None
        precision_judgments = None
        if eval_type == "reference":
            result = _score_with_strategy(
                strategy=precision_verification_strategy,
                hypothesis_claims=pred_claims,
                hypothesis_context=prec_hyp_ctx,
                reference_context=ref_context,
                scorer=model,
                system_prompt=p_sys,
                user_prompt=p_usr,
                return_all_judgments=return_all_judgments,
                reference_claims=ref_claims,
                reference_sentences=ref_sents_i,
                window_size=window_size,
            )
            if return_all_judgments:
                precision, precision_judgments = result
            else:
                precision = result

        recall = None
        recall_judgments = None
        if not precision_only:
            topic_cache = cached_recall_verdicts[i] if cached_recall_verdicts else None

            uncached_claims = [c for c in ref_claims if not topic_cache or c not in topic_cache] if topic_cache else ref_claims

            if not uncached_claims and topic_cache:
                n_sup = sum(1.0 for c in ref_claims if topic_cache.get(c))
                recall = n_sup / len(ref_claims) if ref_claims else 0.0
                if return_all_judgments:
                    recall_judgments = [{"claim": c, "supported": bool(topic_cache.get(c))} for c in ref_claims]
                logger.info("recall: %d/%d claims fully cached", len(ref_claims), len(ref_claims))
            else:
                if topic_cache and uncached_claims:
                    logger.info("recall: %d/%d claims cached, %d need LLM",
                                len(ref_claims) - len(uncached_claims), len(ref_claims), len(uncached_claims))
                    if isinstance(rec_hyp_ctx, list):
                        uncached_ctx = [rec_hyp_ctx[j] for j, c in enumerate(ref_claims) if c not in topic_cache]
                    else:
                        uncached_ctx = rec_hyp_ctx
                else:
                    uncached_ctx = rec_hyp_ctx

                need_judgments = return_all_judgments or bool(topic_cache)
                result = _score_with_strategy(
                    strategy=recall_verification_strategy,
                    hypothesis_claims=uncached_claims,
                    hypothesis_context=uncached_ctx,
                    reference_context=pred_context,
                    scorer=model,
                    system_prompt=r_sys,
                    user_prompt=r_usr,
                    return_all_judgments=need_judgments,
                    reference_claims=pred_claims,
                    reference_sentences=pred_sents_i,
                    window_size=window_size,
                )

                if topic_cache:
                    _, fresh_judgments = result
                    fresh_verdicts = {j["claim"]: j["supported"] for j in fresh_judgments}
                    merged = []
                    n_sup = 0.0
                    for c in ref_claims:
                        supported = bool(topic_cache[c]) if c in topic_cache else bool(fresh_verdicts.get(c))
                        if supported:
                            n_sup += 1.0
                        merged.append({"claim": c, "supported": supported})
                    recall = n_sup / len(ref_claims) if ref_claims else 0.0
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
    predicted_claims: List[List[str]],
    predicted_contexts: List[str],
    reference_videos: List[List[str]],
    scorer: str,
    system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    user_prompt: str = CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
    collection_type: str = "single_source",
    unli_config: Optional[Dict[str, Any]] = None,
    api_config: Optional[Dict[str, Any]] = None,
    return_all_judgments: bool = False,
    predicted_claim_contexts: Optional[List[Union[str, List[str]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Performs all inferences where VLM inference is needed.
    """
    model = create_scorer(scorer, modality="video", api_config=api_config, unli_config=unli_config)

    scores = []
    for i, pred_claims in enumerate(predicted_claims):
        prec_hyp_ctx = predicted_claim_contexts[i] if predicted_claim_contexts else predicted_contexts[i]
        ref_videos = reference_videos[i]
        result = score_claims_collection(
            hypothesis_claims=pred_claims,
            hypothesis_context=prec_hyp_ctx,
            reference_contexts=ref_videos,
            scorer=model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            collection_type=collection_type,
            return_all_judgments=return_all_judgments,
        )
        if return_all_judgments:
            precision, precision_judgments = result
            scores.append({"precision": precision, "precision_judgments": precision_judgments})
        else:
            scores.append({"precision": result})

    return scores


def f1_score(
    predicted_claims: List[List[str]],
    predicted_contexts: List[str],
    reference_claims: List[List[str]],
    reference_contexts: List[str],
    relevant_videos: Optional[List[List[str]]] = None,
    eval_type: str = "reference",
    text_scorer: str = "Qwen/Qwen2.5-7B-Instruct",
    video_scorer: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    user_prompt: str = CLAIM_VERIFICATION_TEXT_USER_PROMPT,
    system_prompt: str = CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    unli_config: Optional[Dict[str, Any]] = None,
    api_config: Optional[Dict[str, Any]] = None,
    return_all_judgments: bool = False,
    precision_only: bool = False,
    predicted_claim_contexts: Optional[List[Union[str, List[str]]]] = None,
    reference_claim_contexts: Optional[List[Union[str, List[str]]]] = None,
    precision_system_prompt: Optional[str] = None,
    precision_user_prompt: Optional[str] = None,
    recall_system_prompt: Optional[str] = None,
    recall_user_prompt: Optional[str] = None,
    precision_video_system_prompt: Optional[str] = None,
    precision_video_user_prompt: Optional[str] = None,
    precision_verification_strategy: str = "full_text",
    recall_verification_strategy: str = "full_text",
    window_size: int = 100,
    predicted_sentences: Optional[List[List[str]]] = None,
    reference_sentences: Optional[List[List[str]]] = None,
    cached_recall_verdicts: Optional[List[Optional[Dict[str, bool]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Compute the info f1 score
    """

    # judge all LLM inferences for the evaluation
    judged_outputs_llm = judge_inference_llm(
        predicted_claims=predicted_claims,
        predicted_contexts=predicted_contexts,
        reference_claims=reference_claims,
        reference_contexts=reference_contexts,
        eval_type=eval_type,
        scorer=text_scorer,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        unli_config=unli_config,
        api_config=api_config,
        return_all_judgments=return_all_judgments,
        precision_only=precision_only,
        predicted_claim_contexts=predicted_claim_contexts,
        reference_claim_contexts=reference_claim_contexts,
        precision_system_prompt=precision_system_prompt,
        precision_user_prompt=precision_user_prompt,
        recall_system_prompt=recall_system_prompt,
        recall_user_prompt=recall_user_prompt,
        precision_verification_strategy=precision_verification_strategy,
        recall_verification_strategy=recall_verification_strategy,
        window_size=window_size,
        predicted_sentences=predicted_sentences,
        reference_sentences=reference_sentences,
        cached_recall_verdicts=cached_recall_verdicts,
    )

    # only need to service VLM inference if eval_type is "collection"
    if eval_type == "collection":
        v_sys = precision_video_system_prompt or CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT
        v_usr = precision_video_user_prompt or CLAIM_VERIFICATION_VIDEOS_USER_PROMPT
        judged_outputs_vlm = judge_inference_vlm(
            predicted_claims=predicted_claims,
            predicted_contexts=predicted_contexts,
            reference_videos=relevant_videos,
            scorer=video_scorer,
            system_prompt=v_sys,
            user_prompt=v_usr,
            unli_config=unli_config,
            api_config=api_config,
            return_all_judgments=return_all_judgments,
            predicted_claim_contexts=predicted_claim_contexts,
        )

    # merge the two judged outputs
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
