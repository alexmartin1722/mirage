import re
from typing import List, Dict, Optional

from mirage.prompts import (
    CLAIM_DEDUP_SYSTEM_PROMPT,
    CLAIM_DEDUP_USER_PROMPT,
)

import logging
logger = logging.getLogger(__name__)


def deduplicate_claims_exact(claims: List[str]) -> List[str]:
    seen = set()
    result = []
    for claim in claims:
        if claim not in seen:
            seen.add(claim)
            result.append(claim)
    return result


def _parse_dedup_response(response: str) -> Optional[int]:
    """Parse model response: a claim number (1-indexed) or 'no'.

    Returns 0-indexed claim index if duplicate, None if not.
    """
    text = response.strip().lower()
    if "no" in text:
        return None
    match = re.search(r'\d+', text)
    if match:
        return int(match.group()) - 1
    logger.warning(f"Could not parse dedup response: '{response[:100]}', treating as not duplicate")
    return None


def deduplicate_claims_semantic(
    claims: List[str],
    scorer,
    system_prompt: str = CLAIM_DEDUP_SYSTEM_PROMPT,
    user_prompt: str = CLAIM_DEDUP_USER_PROMPT,
    return_matches: bool = False,
) -> "List[str] | tuple[List[str], List[dict]]":
    """Greedy semantic dedup: each claim is compared against all accepted claims.

    When return_matches=True, returns (accepted_claims, match_log) where
    match_log is a list of {"dropped": str, "matched": str} for each removed claim.
    """
    claims = deduplicate_claims_exact(claims)
    if len(claims) <= 1:
        return (claims, []) if return_matches else claims

    accepted = [claims[0]]
    match_log = []
    for claim in claims[1:]:
        claims_list = "\n".join(f"{i+1}. {c}" for i, c in enumerate(accepted))
        prompt = user_prompt.replace("[PUT_CLAIMS_LIST_HERE]", claims_list)
        prompt = prompt.replace("[PUT_CANDIDATE_HERE]", claim)

        responses = scorer.score(prompts=[prompt], system_prompt=system_prompt)
        match_idx = _parse_dedup_response(responses[0])

        if match_idx is not None and 0 <= match_idx < len(accepted):
            logger.info(f"Semantic duplicate: '{claim[:60]}' matches #{match_idx+1}: '{accepted[match_idx][:60]}'")
            match_log.append({"dropped": claim, "matched": accepted[match_idx]})
        else:
            accepted.append(claim)

    logger.info(f"Semantic dedup: {len(claims)} -> {len(accepted)} claims")
    return (accepted, match_log) if return_matches else accepted


def deduplicate_claim_dict_exact(
    claims_to_videos: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    return claims_to_videos


def deduplicate_claim_dict_semantic(
    claims_to_videos: Dict[str, List[str]],
    scorer,
    system_prompt: str = CLAIM_DEDUP_SYSTEM_PROMPT,
    user_prompt: str = CLAIM_DEDUP_USER_PROMPT,
) -> Dict[str, List[str]]:
    if len(claims_to_videos) <= 1:
        return claims_to_videos

    claim_keys = list(claims_to_videos.keys())
    accepted = [claim_keys[0]]
    result = {claim_keys[0]: claims_to_videos[claim_keys[0]]}

    for claim in claim_keys[1:]:
        claims_list = "\n".join(f"{i+1}. {c}" for i, c in enumerate(accepted))
        prompt = user_prompt.replace("[PUT_CLAIMS_LIST_HERE]", claims_list)
        prompt = prompt.replace("[PUT_CANDIDATE_HERE]", claim)

        responses = scorer.score(prompts=[prompt], system_prompt=system_prompt)
        match_idx = _parse_dedup_response(responses[0])

        if match_idx is not None and 0 <= match_idx < len(accepted):
            logger.info(f"Semantic duplicate: '{claim[:60]}' matches #{match_idx+1}: '{accepted[match_idx][:60]}'")
        else:
            accepted.append(claim)
            result[claim] = claims_to_videos[claim]

    logger.info(f"Semantic dict dedup: {len(claims_to_videos)} -> {len(result)} claims")
    return result


def create_text_scorer(scorer_name: str, api_config: Optional[dict] = None, unli_config: Optional[dict] = None):
    from mirage.models import create_scorer
    return create_scorer(scorer_name, modality="text", api_config=api_config, unli_config=unli_config)
