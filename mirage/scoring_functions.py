import os
from typing import List, Dict, Any, Optional, Tuple, Union

from mirage.utils import _sanity_check_sources

import logging
logger = logging.getLogger(__name__)


def _parse_verdict(generated_text, scorer_name):
    """Return True/False/None from a model response."""
    if scorer_name == "CLUE":
        return True if generated_text > 0.5 else False
    if "yes" in generated_text.lower():
        return True
    if "no" in generated_text.lower():
        return False
    return None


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

    for ref_claim in reference_claims:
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

        if scorer.model_name == "CLUE":
            claims_batch = [c for _, c in unverified]
            responses = scorer.score(claims=claims_batch, contexts=[ref_claim] * len(claims_batch))
        else:
            responses = scorer.score(prompts=prompts, system_prompt=system_prompt)

        for j, generated_text in enumerate(responses):
            verdict = _parse_verdict(generated_text, scorer.model_name)
            if verdict is True:
                verified[unverified[j][0]] = True
            elif verdict is None:
                logger.warning("Unclear response for claim '%s': '%s', treating as unsupported.",
                               hypothesis_claims[unverified[j][0]], generated_text)

    score = sum(1.0 for v in verified if v) / len(hypothesis_claims)
    if return_all_judgments:
        judgments = [{"claim": c, "supported": verified[i]} for i, c in enumerate(hypothesis_claims)]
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

    for window_text in windows:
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

        if scorer.model_name == "CLUE":
            claims_batch = [c for _, c in unverified]
            responses = scorer.score(claims=claims_batch, contexts=[window_text] * len(claims_batch))
        else:
            responses = scorer.score(prompts=prompts, system_prompt=system_prompt)

        for j, generated_text in enumerate(responses):
            verdict = _parse_verdict(generated_text, scorer.model_name)
            if verdict is True:
                verified[unverified[j][0]] = True
            elif verdict is None:
                logger.warning("Unclear response for claim '%s': '%s', treating as unsupported.",
                               hypothesis_claims[unverified[j][0]], generated_text)

    score = sum(1.0 for v in verified if v) / len(hypothesis_claims)
    if return_all_judgments:
        judgments = [{"claim": c, "supported": verified[i]} for i, c in enumerate(hypothesis_claims)]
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

    for window_text in windows:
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

        if scorer.model_name == "CLUE":
            claims_batch = [c for _, c in unverified]
            responses = scorer.score(claims=claims_batch, contexts=[window_text] * len(claims_batch))
        else:
            responses = scorer.score(prompts=prompts, system_prompt=system_prompt)

        for j, generated_text in enumerate(responses):
            verdict = _parse_verdict(generated_text, scorer.model_name)
            if verdict is True:
                verified[unverified[j][0]] = True
            elif verdict is None:
                logger.warning("Unclear response for claim '%s': '%s', treating as unsupported.",
                               hypothesis_claims[unverified[j][0]], generated_text)

    score = sum(1.0 for v in verified if v) / len(hypothesis_claims)
    if return_all_judgments:
        judgments = [{"claim": c, "supported": verified[i]} for i, c in enumerate(hypothesis_claims)]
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

    # get the responses from the model
    if scorer.model_name == "CLUE":
        responses = scorer.score(claims=claims, contexts=verification_contexts)
    else:
        responses = scorer.score(prompts=prompts, system_prompt=system_prompt)

    # evaluate the responses
    score = 0.0
    if return_all_judgments:
        judgments = []

    for generated_text, claim in zip(responses, hypothesis_claims):
        if scorer.model_name == "CLUE":
            score += 1 if generated_text > 0.5 else 0
            # score += generated_text
            if return_all_judgments:
                judgments.append({"claim": claim, "supported": True if generated_text > 0.5 else False})
        elif "yes" in generated_text.lower():
            score += 1.0
            if return_all_judgments:
                judgments.append({"claim": claim, "supported": True})
        elif "no" in generated_text.lower():
            if return_all_judgments:
                judgments.append({"claim": claim, "supported": False})
        else:

            logger.warning(f"Unclear response for claim '{claim}': '{generated_text}', treating as unsupported.")
            if return_all_judgments:
                judgments.append({"claim": claim, "supported": None})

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

    # get the responses from the model
    verified_prompt = [False] * len(prompts)
    for context in reference_contexts:
        unverified = [(i, prompts[i], claims[i]) for i in range(len(prompts)) if not verified_prompt[i]]
        prompts_for_batch_inference = [p for _, p, _ in unverified]
        logger.info(f"Scoring {len(prompts_for_batch_inference)} claims against current context.")

        if scorer.model_name == "CLUE":
            claims_for_batch = [c for _, _, c in unverified]
            responses = scorer.score(claims=claims_for_batch, contexts=[context])
        else:
            responses = scorer.score(
                prompts=prompts_for_batch_inference,
                context_path=context,
                system_prompt=system_prompt
            )

        for j, generated_text in enumerate(responses):
            original_index = unverified[j][0]
            if scorer.model_name == "CLUE":
                if generated_text > 0.5:
                    verified_prompt[original_index] = True
            elif "yes" in generated_text.lower():
                verified_prompt[original_index] = True
            elif "no" not in generated_text.lower():
                logger.warning(f"Unclear response for claim '{hypothesis_claims[original_index]}': '{generated_text}', treating as unsupported.")

        if all(verified_prompt):
            logger.info("All claims have been verified as supported; stopping further checks.")
            break

    # proportion of claims supported
    score = sum(1.0 for v in verified_prompt if v) / len(hypothesis_claims) if hypothesis_claims else 0.0

    if return_all_judgments:
        judgments = []
        for i, claim in enumerate(hypothesis_claims):
            if verified_prompt[i]:
                judgments.append({"claim": claim, "supported": True})
            else:
                judgments.append({"claim": claim, "supported": False})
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


def score_claims_sentences(
    hypothesis_claims: List[str],
    hypothesis_context: Union[str, List[str]],
    sentences_from_prediction: List[List[str]],
    scorer,
    system_prompt: str,
    user_prompt: str,
    return_all_judgments: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """
    Scores claims against a list of sentences.

    This function is unique to CiteF1 - Recall
    """

    score = 0.0
    if return_all_judgments:
        judgments = []

    for i, claim in enumerate(hypothesis_claims):
        prompts = []
        sentence_groups = sentences_from_prediction[i] # list of lists where each inner list is the sentences from a specific citation
        claims = []
        contexts = []
        for sentences in sentence_groups:
            if len(sentences) == 0:
                logger.warning(f"Empty sentence group for claim '{claim[:80]}', skipping citation")
                continue
            if scorer.model_name == "CLUE":
                sentences_from_citation = ' '.join(sentences)
                claims.append(claim)
                contexts.append(sentences_from_citation)
            else:
                sentences_from_citation = ' '.join(sentences)
                prompt_text = user_prompt.replace("[PUT_CONTEXT_HERE]", hypothesis_context)
                prompt_text = prompt_text.replace("[PUT_CLAIM_HERE]", claim)
                prompt_text = prompt_text.replace("[PUT_VERIFICATION_CONTEXT_HERE]", sentences_from_citation)
                prompts.append(prompt_text)

        if scorer.model_name == "CLUE":
            responses = scorer.score(claims=claims, contexts=contexts)
        else:
            responses = scorer.score(prompts=prompts, system_prompt=system_prompt)

        claim_supported = False
        for response in responses:
            if scorer.model_name == "CLUE":
                if response > 0.5:
                    score += 1.0
                    claim_supported = True
                    break
            elif "yes" in response.lower():
                score += 1.0
                claim_supported = True
                break

        if return_all_judgments:
            judgments.append({"claim": claim, "supported": claim_supported})

    score = score / len(hypothesis_claims) if hypothesis_claims else 0.0

    if return_all_judgments:
        return score, judgments
    return score
