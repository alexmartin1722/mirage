"""Claim decomposition and decontextualization via LLM.

Decomposes compound sentences into atomic claims, optionally resolving
coreferences (decontextualization) so each claim stands alone.
"""

import concurrent.futures
import json
import getpass
import logging
import os
import re
import time
from typing import Dict, List, Optional, Set, Tuple, Union

from mirage.prompts import DECOMP_PROMPT, DECOMP_DECONTEXTUALIZE_PROMPT

logger = logging.getLogger(__name__)

_DECOMP_MAX_RETRIES = 3
_DECOMP_RETRY_BACKOFF = [10, 30, 60]


def _parse_decomp_response(response: str, decontextualize: bool = False):
    """Extract claim list from a decomposition LLM response.

    When *decontextualize* is False, returns ``List[str]`` (claim texts).
    When True, returns ``List[Dict[str, str]]`` with ``claim`` and
    ``decontextualized_claim`` keys.
    """
    match = re.search(r"\[.*\]", response, re.DOTALL)
    if not match:
        return None
    text = match.group()
    text = text.replace("{{", "{").replace("}}", "}")
    try:
        items = json.loads(text)
        if decontextualize:
            results = []
            for item in items:
                if isinstance(item, dict) and "claim" in item:
                    results.append({
                        "claim": item["claim"],
                        "decontextualized_claim": item.get("decontextualized_claim", item["claim"]),
                    })
            return results if results else None
        else:
            claims = [item["claim"] for item in items if isinstance(item, dict) and "claim" in item]
            return claims if claims else None
    except (json.JSONDecodeError, KeyError):
        return None


def _decompose_one(sentence: str, api_client, api_model: str,
                   temperature: float, max_tokens: int, user: str,
                   decontextualize: bool = False, context: str = ""):
    """Decompose one sentence into atomic claims via the API.

    When *decontextualize* is True, uses the decontextualize prompt with the
    surrounding *context* and returns ``List[Dict[str, str]]`` with ``claim``
    and ``decontextualized_claim`` keys.  Otherwise returns ``List[str]``.
    """
    if decontextualize:
        prompt = DECOMP_DECONTEXTUALIZE_PROMPT.replace("[claim]", sentence).replace("[context]", context)
    else:
        prompt = DECOMP_PROMPT.replace("[claim]", sentence)

    fallback = [{"claim": sentence, "decontextualized_claim": sentence}] if decontextualize else [sentence]

    last_text = ""
    for attempt in range(_DECOMP_MAX_RETRIES):
        try:
            response = api_client.chat.completions.create(
                model=api_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                user=user,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            msg = response.choices[0].message
            last_text = msg.content or getattr(msg, "reasoning_content", None) or ""
        except Exception as exc:
            logger.warning("Decomp API error for %r (attempt %d/%d): %s",
                           sentence[:60], attempt + 1, _DECOMP_MAX_RETRIES, exc)
            if attempt < _DECOMP_MAX_RETRIES - 1:
                time.sleep(_DECOMP_RETRY_BACKOFF[min(attempt, len(_DECOMP_RETRY_BACKOFF) - 1)])
                continue
            logger.error("Decomp failed after %d retries for %r — keeping original",
                         _DECOMP_MAX_RETRIES, sentence[:60])
            return fallback

        subclaims = _parse_decomp_response(last_text, decontextualize=decontextualize)
        if subclaims:
            if len(subclaims) > 1:
                logger.info("Decomposed: %r -> %d subclaims", sentence[:60], len(subclaims))
            return subclaims

        logger.warning("Decomp parse failed for %r (attempt %d/%d). Response: %s",
                       sentence[:60], attempt + 1, _DECOMP_MAX_RETRIES, last_text[:120])
        if attempt < _DECOMP_MAX_RETRIES - 1:
            time.sleep(_DECOMP_RETRY_BACKOFF[min(attempt, len(_DECOMP_RETRY_BACKOFF) - 1)])

    logger.error("Decomp parse failed after %d retries for %r — keeping original",
                 _DECOMP_MAX_RETRIES, sentence[:60])
    return fallback


def decompose_claims_per_sentence(
    sentences: List[str],
    claims_per_sentence: List[List[str]],
    api_base: str = "http://localhost:8000/v1",
    api_model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    concurrency: int = 32,
    pre_decomposed_indices: Optional[Set[int]] = None,
    decontextualize: bool = False,
    prediction_text: str = "",
):
    """Decompose each claim in claims_per_sentence into atomic subclaims via API.

    Sentences in *pre_decomposed_indices* are always skipped. For remaining
    sentences, those whose claims already differ from the sentence text are
    also skipped (they were pre-decomposed in the prediction file).

    When *decontextualize* is True, the decomposition prompt also resolves
    coreferences using *prediction_text* as context. Returns a tuple
    ``(claims_for_scoring, decontext_data)`` where *claims_for_scoring* is
    ``List[List[str]]`` of decontextualized claims and *decontext_data* is
    ``List[List[dict]]`` with both ``claim`` and ``decontextualized_claim``
    keys.

    When *decontextualize* is False, returns ``List[List[str]]``.
    """
    import openai

    client = openai.OpenAI(base_url=api_base, api_key="dummy")
    user = os.environ.get("EVAL_API_USER") or os.environ.get("USER") or getpass.getuser()

    pre_decomp = pre_decomposed_indices or set()

    needs_decomp = {}
    for si in range(len(claims_per_sentence)):
        needs_decomp[si] = si not in pre_decomp
    if pre_decomp:
        logger.info("Skipping decomposition for %d/%d pre-decomposed sentences",
                     len(pre_decomp), len(sentences))

    work = []
    for si, sent_claims in enumerate(claims_per_sentence):
        if not needs_decomp[si]:
            continue
        for ci, claim in enumerate(sent_claims):
            work.append((si, ci, claim))

    if not work:
        if decontextualize:
            identity = [[{"claim": c, "decontextualized_claim": c} for c in sc] for sc in claims_per_sentence]
            return claims_per_sentence, identity
        return claims_per_sentence

    label = "Decomposing + decontextualizing" if decontextualize else "Decomposing"
    logger.info("%s %d claims across %d sentences (concurrency=%d) ...",
                label, len(work), sum(needs_decomp.values()), concurrency)

    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_decompose_one, claim, client, api_model,
                        temperature, max_tokens, user,
                        decontextualize=decontextualize,
                        context=prediction_text): (si, ci)
            for si, ci, claim in work
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            results[futures[fut]] = fut.result()
            if i % 200 == 0:
                logger.info("  decomp %d / %d done", i, len(work))

    if decontextualize:
        out_claims: List[List[str]] = []
        out_dicts: List[List[dict]] = []
        n_decomposed = 0
        for si, sent_claims in enumerate(claims_per_sentence):
            if not needs_decomp[si]:
                out_claims.append(sent_claims)
                out_dicts.append([{"claim": c, "decontextualized_claim": c} for c in sent_claims])
                continue
            new_claims = []
            new_dicts = []
            for ci, claim in enumerate(sent_claims):
                subclaims = results.get((si, ci), [{"claim": claim, "decontextualized_claim": claim}])
                new_dicts.extend(subclaims)
                new_claims.extend(d["decontextualized_claim"] for d in subclaims)
                if len(subclaims) > 1:
                    n_decomposed += 1
            out_claims.append(new_claims)
            out_dicts.append(new_dicts)
        logger.info("Decomposition + decontextualization done. %d claims split.", n_decomposed)
        return out_claims, out_dicts
    else:
        out: List[List[str]] = []
        n_decomposed = 0
        for si, sent_claims in enumerate(claims_per_sentence):
            if not needs_decomp[si]:
                out.append(sent_claims)
                continue
            new_claims = []
            for ci, claim in enumerate(sent_claims):
                subclaims = results.get((si, ci), [claim])
                new_claims.extend(subclaims)
                if len(subclaims) > 1:
                    n_decomposed += 1
            out.append(new_claims)
        logger.info("Decomposition done. %d claims split into multiple subclaims.", n_decomposed)
        return out
