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
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from mirage.prompts import DECOMP_PROMPT, DECOMP_DECONTEXTUALIZE_PROMPT

logger = logging.getLogger(__name__)

_DECOMP_MAX_RETRIES = 3
_DECOMP_RETRY_BACKOFF = [10, 30, 60]
DECOMPOSITION_RESPONSE_PARSER = "claim-json-v2-tolerant-unescaped-quotes"


def _create_openai_client(openai_module, *, api_base: str, api_key: str,
                          timeout: float = 60.0):
    """Create the decomposition client with bounded transport retries.

    Calibration can submit tens of thousands of decompositions. The OpenAI
    SDK's long implicit retry/backoff obscures per-item progress and can stall
    a whole checkpoint batch. Semantic parse/API retries remain explicit in
    ``_decompose_one``; transport retries are therefore disabled here and each
    request is bounded to 60 seconds.
    """
    try:
        return openai_module.OpenAI(
            base_url=api_base,
            api_key=api_key,
            max_retries=0,
            timeout=timeout,
        )
    except TypeError:
        # Compatibility with lightweight test doubles and older clients.
        return openai_module.OpenAI(base_url=api_base, api_key=api_key)


def _decode_tolerant_json_string(value: str) -> str:
    """Decode a JSON string body after escaping only bare quote characters."""

    repaired = []
    for index, character in enumerate(value):
        if character == '"':
            backslashes = 0
            cursor = index - 1
            while cursor >= 0 and value[cursor] == "\\":
                backslashes += 1
                cursor -= 1
            if backslashes % 2 == 0:
                repaired.append("\\")
        repaired.append(character)
    return json.loads('"' + "".join(repaired) + '"')


def _repair_claim_only_json(response: str):
    """Parse claim-only arrays whose copied source quotes were not escaped.

    The fallback accepts only a complete list of objects containing exactly
    one ``claim`` string and fails closed on any unconsumed syntax.
    """

    container = re.search(r"\[(.*)\]", response, re.DOTALL)
    if not container:
        return None
    body = container.group(1)
    object_pattern = re.compile(
        r'\{\s*"claim"\s*:\s*"(.*?)"\s*\}', re.DOTALL
    )
    claims = []
    cursor = 0
    for match in object_pattern.finditer(body):
        separator = body[cursor : match.start()]
        if not re.fullmatch(r"\s*,?\s*", separator):
            return None
        try:
            claim = _decode_tolerant_json_string(match.group(1))
        except (json.JSONDecodeError, UnicodeError):
            return None
        if not isinstance(claim, str) or not claim.strip():
            return None
        claims.append(claim)
        cursor = match.end()
    if not claims or not re.fullmatch(r"\s*,?\s*", body[cursor:]):
        return None
    return claims


def _parse_decomp_response(
    response: str,
    decontextualize: bool = False,
    *,
    return_repair: bool = False,
    allow_empty_output: bool = False,
):
    """Extract claim list from a decomposition LLM response.

    When *decontextualize* is False, returns ``List[str]`` (claim texts).
    When True, returns ``List[Dict[str, str]]`` with ``claim`` and
    ``decontextualized_claim`` keys.
    """
    match = re.search(r"\[.*\]", response, re.DOTALL)
    if not match:
        return (None, None) if return_repair else None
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
            parsed = results if results else None
        else:
            if items == [] and allow_empty_output:
                return ([], None) if return_repair else []
            claims = [item["claim"] for item in items if isinstance(item, dict) and "claim" in item]
            parsed = claims if claims else None
        return (parsed, None) if return_repair else parsed
    except (json.JSONDecodeError, KeyError, TypeError):
        parsed = None
    repair = None
    if not decontextualize:
        parsed = _repair_claim_only_json(response)
        if parsed:
            repair = "escaped_unescaped_claim_quotes"
    return (parsed, repair) if return_repair else parsed


def _decompose_one(sentence: str, api_client, api_model: str,
                   temperature: float, max_tokens: int, user: str,
                   decontextualize: bool = False, context: str = "",
                   return_metadata: bool = False,
                   prompt_text: Optional[str] = None,
                   preserve_empty_output_as_identity: bool = False):
    """Decompose one sentence into atomic claims via the API.

    When *decontextualize* is True, uses the decontextualize prompt with the
    surrounding *context* and returns ``List[Dict[str, str]]`` with ``claim``
    and ``decontextualized_claim`` keys.  Otherwise returns ``List[str]``.
    """
    template = (
        prompt_text
        if prompt_text is not None
        else (DECOMP_DECONTEXTUALIZE_PROMPT if decontextualize else DECOMP_PROMPT)
    )
    if template.count("[claim]") != 1:
        raise ValueError("Decomposition prompt must contain exactly one [claim]")
    prompt = template.replace("[claim]", sentence)
    if decontextualize:
        prompt = prompt.replace("[context]", context)

    fallback = [{"claim": sentence, "decontextualized_claim": sentence}] if decontextualize else [sentence]

    last_text = ""
    last_error = None
    parse_attempted = False
    parse_repair = None

    def finish(value, *, status: str, parse_success: Optional[bool], attempts: int):
        if not return_metadata:
            return value
        if decontextualize:
            output_claims = [
                str(item.get("decontextualized_claim", item.get("claim", "")))
                for item in value
            ]
        else:
            output_claims = [str(item) for item in value]
        metadata: Dict[str, Any] = {
            "api_called": True,
            "status": status,
            "parse_attempted": parse_attempted,
            "parse_success": parse_success,
            "attempts": attempts,
            "identity_output": output_claims == [sentence],
            "identity_fallback": status.startswith("fallback_"),
            "output_claims": output_claims,
        }
        if last_error is not None:
            metadata["error_type"] = type(last_error).__name__
        if parse_repair is not None:
            metadata["parse_repair"] = parse_repair
            metadata["response_parser"] = DECOMPOSITION_RESPONSE_PARSER
        return value, metadata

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
            last_error = exc
            logger.warning("Decomp API error for %r (attempt %d/%d): %s",
                           sentence[:60], attempt + 1, _DECOMP_MAX_RETRIES, exc)
            if attempt < _DECOMP_MAX_RETRIES - 1:
                time.sleep(_DECOMP_RETRY_BACKOFF[min(attempt, len(_DECOMP_RETRY_BACKOFF) - 1)])
                continue
            logger.error("Decomp failed after %d retries for %r — keeping original",
                         _DECOMP_MAX_RETRIES, sentence[:60])
            return finish(
                fallback,
                status="fallback_api_error",
                parse_success=False if parse_attempted else None,
                attempts=attempt + 1,
            )

        parse_attempted = True
        subclaims, parse_repair = _parse_decomp_response(
            last_text,
            decontextualize=decontextualize,
            return_repair=True,
            allow_empty_output=preserve_empty_output_as_identity,
        )
        if subclaims is not None:
            if subclaims == [] and preserve_empty_output_as_identity:
                return finish(
                    fallback,
                    status="parsed_empty_identity",
                    parse_success=True,
                    attempts=attempt + 1,
                )
            if len(subclaims) > 1:
                logger.info("Decomposed: %r -> %d subclaims", sentence[:60], len(subclaims))
            return finish(
                subclaims,
                status="parsed",
                parse_success=True,
                attempts=attempt + 1,
            )

        logger.warning("Decomp parse failed for %r (attempt %d/%d). Response: %s",
                       sentence[:60], attempt + 1, _DECOMP_MAX_RETRIES, last_text[:120])
        if attempt < _DECOMP_MAX_RETRIES - 1:
            time.sleep(_DECOMP_RETRY_BACKOFF[min(attempt, len(_DECOMP_RETRY_BACKOFF) - 1)])

    logger.error("Decomp parse failed after %d retries for %r — keeping original",
                 _DECOMP_MAX_RETRIES, sentence[:60])
    return finish(
        fallback,
        status="fallback_parse_error",
        parse_success=False,
        attempts=_DECOMP_MAX_RETRIES,
    )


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
    contexts: Optional[List[str]] = None,
    request_timeout: float = 60.0,
    return_metadata: bool = False,
    prompt_text: Optional[str] = None,
    preserve_empty_output_as_identity: bool = False,
):
    """Decompose each claim in claims_per_sentence into atomic subclaims via API.

    Sentences in *pre_decomposed_indices* are always skipped. For remaining
    sentences, those whose claims already differ from the sentence text are
    also skipped (they were pre-decomposed in the prediction file).

    When *decontextualize* is True, the decomposition prompt also resolves
    coreferences using *prediction_text* as context. *contexts* overrides it
    per sentence, so one call may span sentences drawn from different reports;
    without it every sentence in the call shares *prediction_text*, which is
    only correct when the call covers a single report. Returns a tuple
    ``(claims_for_scoring, decontext_data)`` where *claims_for_scoring* is
    ``List[List[str]]`` of decontextualized claims and *decontext_data* is
    ``List[List[dict]]`` with both ``claim`` and ``decontextualized_claim``
    keys.

    When *decontextualize* is False, returns ``List[List[str]]``.

    *prompt_text* optionally supplies a task-specific prompt template.  It
    must contain exactly one ``[claim]`` marker.  Omitting it preserves the
    historical MiRAGE prompt and therefore the WikiVideo behavior.

    *preserve_empty_output_as_identity* is an opt-in safety semantic.  When
    true, an exact model response of ``[]`` is recognized as successfully
    parsed but preserves the original nonempty input as one claim with status
    ``parsed_empty_identity``.  The default remains false, so historical and
    WikiVideo decomposition continue treating an empty array as a parse
    failure.

    If *return_metadata* is true, an additional final value contains one
    entry per input sentence and claim.  It records whether the API was
    called, whether parsing actually succeeded, and whether an identity
    result was a failure fallback.  The ordinary return shapes are unchanged
    when metadata is not requested.
    """
    import openai

    client = _create_openai_client(
        openai, api_base=api_base, api_key="dummy", timeout=request_timeout
    )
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
        metadata = []
        for si, sent_claims in enumerate(claims_per_sentence):
            metadata.append({
                "sentence_index": si,
                "calls": [
                    {
                        "claim_index": ci,
                        "input_claim": claim,
                        "api_called": False,
                        "status": "skipped_predecomposed",
                        "parse_attempted": False,
                        "parse_success": None,
                        "attempts": 0,
                        "identity_output": True,
                        "identity_fallback": False,
                        "output_claims": [claim],
                    }
                    for ci, claim in enumerate(sent_claims)
                ],
            })
        if decontextualize:
            identity = [[{"claim": c, "decontextualized_claim": c} for c in sc] for sc in claims_per_sentence]
            if return_metadata:
                return claims_per_sentence, identity, metadata
            return claims_per_sentence, identity
        if return_metadata:
            return claims_per_sentence, metadata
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
                        context=(contexts[si] if contexts is not None
                                 else prediction_text),
                        return_metadata=return_metadata,
                        prompt_text=prompt_text,
                        preserve_empty_output_as_identity=(
                            preserve_empty_output_as_identity
                        )): (si, ci)
            for si, ci, claim in work
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            results[futures[fut]] = fut.result()
            if i % 200 == 0:
                logger.info("  decomp %d / %d done", i, len(work))

    call_metadata: List[Dict[str, Any]] = []
    if return_metadata:
        for si, sent_claims in enumerate(claims_per_sentence):
            sentence_calls = []
            for ci, claim in enumerate(sent_claims):
                if not needs_decomp[si]:
                    sentence_calls.append({
                        "claim_index": ci,
                        "input_claim": claim,
                        "api_called": False,
                        "status": "skipped_predecomposed",
                        "parse_attempted": False,
                        "parse_success": None,
                        "attempts": 0,
                        "identity_output": True,
                        "identity_fallback": False,
                        "output_claims": [claim],
                    })
                    continue
                _, metadata = results[(si, ci)]
                sentence_calls.append({
                    "claim_index": ci,
                    "input_claim": claim,
                    **metadata,
                })
            call_metadata.append({
                "sentence_index": si,
                "calls": sentence_calls,
            })

    def result_value(si: int, ci: int, fallback_value):
        value = results.get((si, ci), fallback_value)
        return value[0] if return_metadata else value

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
                subclaims = result_value(
                    si, ci,
                    [{"claim": claim, "decontextualized_claim": claim}],
                )
                new_dicts.extend(subclaims)
                new_claims.extend(d["decontextualized_claim"] for d in subclaims)
                if len(subclaims) > 1:
                    n_decomposed += 1
            out_claims.append(new_claims)
            out_dicts.append(new_dicts)
        logger.info("Decomposition + decontextualization done. %d claims split.", n_decomposed)
        if return_metadata:
            return out_claims, out_dicts, call_metadata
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
                subclaims = result_value(si, ci, [claim])
                new_claims.extend(subclaims)
                if len(subclaims) > 1:
                    n_decomposed += 1
            out.append(new_claims)
        logger.info("Decomposition done. %d claims split into multiple subclaims.", n_decomposed)
        if return_metadata:
            return out, call_metadata
        return out
