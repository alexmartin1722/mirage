import os
from typing import Any, Dict, List, Optional

from mirage.prompts import (
    CITATION_VERIFICATION_TEXT_SYSTEM_PROMPT, CITATION_VERIFICATION_TEXT_USER_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT, CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT, CLAIM_VERIFICATION_TEXT_USER_PROMPT
)

from mirage.models import create_scorer

from mirage.scoring_functions import (
    score_claims_reference, score_claims_collection,
    score_claims_sentences
)

import logging
logger = logging.getLogger(__name__)

ClaimToVideos = Dict[str, List[str]]
VideoToSentences = Dict[str, List[str]]
VideoToClaims = Dict[str, List[str]]




def judge_inference_llm(
    predicted_claims: List[ClaimToVideos],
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
) -> List[Dict[str, Any]]:

    """
    Performs inferences where LLM inference is needed.

    Recall always requires LLM inference, while precision may or may not
    depending on eval_type.

    *cached_recall_verdicts*: optional list parallel to topics. Each element is
    a dict mapping claim text -> bool (supported) from a prior scope's recall
    judgments. Cached claims skip the LLM call entirely.
    """
    model = create_scorer(scorer, modality="text", api_config=api_config, unli_config=unli_config) if not precision_only else None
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
            hypothesis_claims = []
            ref_claims_cited = []
            for claim in pred_claims:
                hypothesis_claims.append(claim)
                cited_videos = pred_claims[claim]
                for video in cited_videos:
                    ref_claims_for_vid = ref_videos_to_claims.get(video, [])

                    # format the claims s.t. it's `Claims from videoID: claim1. claim2. claim3.`
                    claims_as_sent = '. '.join(ref_claims_for_vid)
                    claims_as_sent = f"Claims from {video}: {claims_as_sent}."
                    if claims_as_sent not in ref_claims_cited:
                        ref_claims_cited.append(claims_as_sent)

            result = score_claims_reference(
                hypothesis_claims=hypothesis_claims,
                hypothesis_context=pred_context,
                reference_context=' '.join(ref_claims_cited),
                scorer=model,
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                return_all_judgments=return_all_judgments,
            )
            if return_all_judgments:
                precision, precision_judgments = result
            else:
                precision = result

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
                    recall_judgments = [{"claim": c, "supported": bool(topic_cache.get(c))} for c in all_ref_claim_texts]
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
                        pred_sentence_groups.append(sentences)
                    sentences_from_prediction.append(pred_sentence_groups)
                    hypothesis_claims.append(claim)

                need_judgments = return_all_judgments or bool(topic_cache)
                result = score_claims_sentences(
                    hypothesis_claims=hypothesis_claims,
                    sentences_from_prediction=sentences_from_prediction,
                    hypothesis_context=pred_context,
                    scorer=model,
                    user_prompt=user_prompt,
                    system_prompt=system_prompt,
                    return_all_judgments=need_judgments,
                )

                if topic_cache:
                    _, fresh_judgments = result
                    fresh_verdicts = {j["claim"]: j["supported"] for j in fresh_judgments}
                    merged = []
                    n_sup = 0.0
                    for c in all_ref_claim_texts:
                        supported = bool(topic_cache[c]) if c in topic_cache else bool(fresh_verdicts.get(c))
                        if supported:
                            n_sup += 1.0
                        merged.append({"claim": c, "supported": supported})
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
    predicted_claims: List[ClaimToVideos],
    predicted_contexts: List[str],
    scorer: str,
    unli_config: Optional[Dict[str, Any]] = None,
    api_config: Optional[Dict[str, Any]] = None,
    return_all_judgments: bool = False,
) -> List[Dict[str, Any]]:
    """
    Performs all inferences where VLM inference is needed.
    """
    model = create_scorer(scorer, modality="video", api_config=api_config, unli_config=unli_config)


    scores = []
    for i, pred_claims in enumerate(predicted_claims):
        pred_context = predicted_contexts[i]
        # Build reverse index: video -> claims that cited it
        video_to_citing_claims = {}
        for claim in pred_claims:
            cited_videos = pred_claims[claim]
            for video in cited_videos:
                if video not in video_to_citing_claims:
                    video_to_citing_claims[video] = []
                if claim not in video_to_citing_claims[video]:
                    video_to_citing_claims[video].append(claim)

        # Collect supported claims in a set to avoid double-counting claims
        # that cite multiple videos. score_claims_collection returns a
        # proportion, so we use return_all_judgments to get per-claim verdicts.
        supported_claims = set()
        for video in video_to_citing_claims:
            if not os.path.exists(video):
                logger.warning(f"Video {video} does not exist. Treating as not supported.")
                continue
            _, judgments = score_claims_collection(
                hypothesis_claims=video_to_citing_claims[video],
                hypothesis_context=pred_context,
                reference_contexts=[video],
                scorer=model,
                system_prompt=CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
                user_prompt=CLAIM_VERIFICATION_VIDEOS_USER_PROMPT,
                return_all_judgments=True,
            )
            for j in judgments:
                if j["supported"]:
                    supported_claims.add(j["claim"])

        precision = len(supported_claims) / len(pred_claims) if pred_claims else 0.0
        entry = {"precision": precision}
        if return_all_judgments:
            all_claims = list(pred_claims.keys())
            entry["precision_judgments"] = [
                {"claim": c, "supported": c in supported_claims} for c in all_claims
            ]
        scores.append(entry)

    return scores


def f1_score(
    predicted_contexts: List[str],
    predicted_claims: List[ClaimToVideos],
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
) -> List[Dict[str, Any]]:
    """
    Compute the F1 score for claim verification.
    """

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
    )

    if eval_type == "collection":
        judged_outputs_vlm = judge_inference_vlm(
            predicted_claims=predicted_claims,
            predicted_contexts=predicted_contexts,
            scorer=video_scorer,
            unli_config=unli_config,
            api_config=api_config,
            return_all_judgments=return_all_judgments,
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
