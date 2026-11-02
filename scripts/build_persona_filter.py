#!/usr/bin/env python3
"""Persona-filter a unioned reference: keep only what each persona needs.

Takes the per-unit unioned reference and asks a judge, for each persona, which
reference items that persona actually needs answered. The surviving items
become that persona's reference, so recall is measured against a persona-scoped
denominator rather than the whole unit's.

Works for both reference shapes:
  * nugget groups ({question: {operator, answers}})  -- RAGTIME, NeuCLIR.
    Filtering is at the QUESTION level: a question is the denominator unit, so
    dropping individual answer variants would silently change what counts as
    recalling it.
  * plain claim lists                                -- QMSum.

Judgements are cached by (persona, item) so re-runs and overlapping units cost
nothing, and a resumed run never re-asks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from openai import OpenAI

SYSTEM_PROMPT = (
    "You are a relevance assessor for an information retrieval evaluation system. "
    "Your task is to determine whether a factual claim is relevant to a specific "
    "analyst's query. Answer with only YES or NO - no explanation."
)

USER_PROMPT = """\
Analyst role: {title}
Role description: {background}

Query: {query}

Claim: {claim}

Is this claim relevant to answering this analyst's query? A claim is relevant \
if it would help inform, support, or contextualize a response to this query, \
given both the specific question asked and the analyst's professional perspective \
and information needs.

Answer YES or NO."""


def cache_key(persona, item):
    blob = "\x00".join([persona["title"], persona["background"], persona["query"], item])
    return hashlib.sha256(blob.encode()).hexdigest()


def judge(client, model, persona, item, timeout):
    resp = client.chat.completions.create(
        model=model, max_tokens=10, temperature=0.0,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": USER_PROMPT.format(
                      title=persona["title"], background=persona["background"],
                      query=persona["query"], claim=item)}],
        # qwen-* are reasoning models: without this they spend the whole token
        # budget on a hidden trace and return content=None.
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        timeout=timeout,
    )
    content = resp.choices[0].message.content
    if content is None:
        raise RuntimeError(f"empty response (finish_reason="
                           f"{resp.choices[0].finish_reason})")
    answer = content.strip().upper()
    if not answer.startswith(("YES", "NO")):
        raise RuntimeError(f"unparseable verdict {answer!r}")
    return answer.startswith("YES")


def persona_of(instance_id):
    """Instance ids are '<unit>|<report_persona>|ref=<reference_persona>'."""
    m = re.match(r"^(.*)\|([^|]*)\|ref=([^|]*)$", instance_id)
    if not m:
        raise SystemExit(f"unexpected instance id: {instance_id!r}")
    return m.group(1), m.group(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--personas", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-model", default="qwen-27b")
    ap.add_argument("--api-key", default="dummy")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--checkpoint", type=int, default=250)
    args = ap.parse_args()

    reference = json.loads(args.reference.read_text())
    personas = json.loads(args.personas.read_text())
    cache = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    client = OpenAI(base_url=args.api_base, api_key=args.api_key)

    out, asked, hits, dropped_units = {}, 0, 0, []
    for iid, entry in reference.items():
        unit, ref_persona = persona_of(iid)
        persona = (personas.get(unit) or {}).get(ref_persona)
        if persona is None:
            dropped_units.append((unit, ref_persona))
            out[iid] = entry          # no persona definition: leave unfiltered
            continue
        claims = entry["claims"]
        items = list(claims) if isinstance(claims, dict) else list(claims)
        keep = []
        for item in items:
            k = cache_key(persona, item)
            if k in cache:
                hits += 1
            else:
                cache[k] = judge(client, args.api_model, persona, item, args.timeout)
                asked += 1
                if asked % args.checkpoint == 0:
                    args.cache.write_text(json.dumps(cache))
                    print(f"    {asked} judged ({hits} cached)", flush=True)
            if cache[k]:
                keep.append(item)
        # Never emit an empty reference: recall against zero items is undefined
        # and would silently score 0. Fall back to the unfiltered set and say so.
        if not keep:
            print(f"    WARN {iid}: filter kept 0 of {len(items)}; keeping unfiltered")
            out[iid] = entry
            continue
        out[iid] = {
            "article": entry["article"],
            "claims": ({q: claims[q] for q in keep} if isinstance(claims, dict) else keep),
        }

    args.cache.write_text(json.dumps(cache))
    args.output.write_text(json.dumps(out, indent=1))
    sizes_before = [len(v["claims"]) for v in reference.values()]
    sizes_after = [len(v["claims"]) for v in out.values()]
    print(f"  judged {asked} new, {hits} from cache ({len(cache)} total cached)")
    print(f"  items per instance: {sum(sizes_before)/len(sizes_before):.1f} -> "
          f"{sum(sizes_after)/len(sizes_after):.1f} "
          f"({100*sum(sizes_after)/sum(sizes_before):.0f}% retained)")
    if dropped_units:
        print(f"  {len(dropped_units)} instances had no persona definition (left unfiltered)")
        if len(dropped_units) == len(reference):
            raise SystemExit(
                "every instance failed its persona lookup -- the instance-id "
                "scheme and personas.json keys disagree. Nothing was filtered.")
    print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
