#!/usr/bin/env python3
"""Build RAGTIME persona-eval inputs for InfoF1.

A RAGTIME *pair* is one subject addressed by two personas, each a RAGTIME topic
with its own nuggets. Every report is scored against *every* persona in its
pair, so a report written for persona A is also scored against persona B --
that cross-persona matrix is the point of the experiment.

Scoring that matrix with one driver invocation needs one instance per
(report, reference-persona) cell, so instance ids are composite:

    <pair>|<report_topic>:<system>|ref=<reference_topic>

Three reference versions are emitted:

  unfiltered  one reference per pair: the union of both personas' nuggets.
              Every cell of a pair shares it, so persona cannot affect recall.
  gold        each persona's own RAGTIME nuggets. Human-assigned, free, and the
              natural ceiling for any automatic persona filter.
  (filtered   produced separately by build_persona_filter.py, which asks a judge
              which of the unioned nuggets each persona actually needs.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SRC = Path("/exp/kmccormick/persona_work/ragtime_eval")
REF = REPO / "data/ragtime/ragtime_reference.json"


def sentences_of(report: str):
    """RAGTIME reports are newline-separated paragraphs."""
    return [s.strip() for s in report.split("\n") if s.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "data/persona_eval/ragtime")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="dir holding predictions/ragtime_predictions.json and "
                         "ragtime_pairs_index.json")
    args = ap.parse_args()

    preds = json.loads((args.src / "predictions/ragtime_predictions.json").read_text())["pairs"]
    index = json.loads((args.src / "ragtime_pairs_index.json").read_text())["pairs"]
    ref = json.loads(REF.read_text())

    predictions, unfiltered, gold, personas = {}, {}, {}, {}
    missing = []
    for pair, pdata in preds.items():
        personas_list = sorted(index[pair]["personas"])     # the pair's topic ids
        absent = [t for t in personas_list if t not in ref]
        if absent:
            missing.append((pair, absent))
            continue
        # Union of both personas' nuggets. The two personas of a pair often
        # share a question but accept DIFFERENT answers, so a plain dict update
        # would silently drop one persona's variants. Merge the answer lists
        # instead, de-duplicating by answer text: under OR the question is then
        # recalled by any answer either persona would accept.
        union = {}
        for t in personas_list:
            for question, group in ref[t]["claims"].items():
                tgt = union.setdefault(
                    question, {"operator": group.get("operator", "OR"), "answers": []}
                )
                seen = {a["answer"] for a in tgt["answers"]}
                for variant in group["answers"]:
                    if variant["answer"] not in seen:
                        tgt["answers"].append(variant)
                        seen.add(variant["answer"])
                if group.get("operator") != tgt["operator"]:
                    raise SystemExit(
                        f"{pair}/{question!r}: operator differs between personas "
                        f"({tgt['operator']} vs {group.get('operator')}); merging "
                        f"would change the denominator semantics")
        union_article = "\n\n".join(ref[t]["article"] for t in personas_list)

        personas[pair] = {
            t: {"title": f"{index[pair]['title']} -- RAGTIME topic {t}",
                "background": index[pair]["personas"][t]["background"],
                "query": index[pair]["personas"][t]["problem_statement"]}
            for t in personas_list
        }
        for report_topic, systems in pdata["predictions"].items():
            for system, report in systems.items():
                for ref_topic in personas_list:
                    # keep ids 3-field (unit|report|ref=persona) so every
                    # dataset parses identically downstream
                    iid = f"{pair}|{report_topic}:{system}|ref={ref_topic}"
                    sents = sentences_of(report)
                    predictions[iid] = {
                        "prediction": report,
                        "sentences": sents,
                        # one claim per sentence: decomposition splits these. An empty
                        # list would mean "pre-decomposed, zero claims" and
                        # silently score precision as 0.
                        "claims": [[s] for s in sents],
                    }
                    unfiltered[iid] = {"article": union_article, "claims": union}
                    gold[iid] = {
                        "article": ref[ref_topic]["article"],
                        "claims": ref[ref_topic]["claims"],
                    }

    if missing:
        raise SystemExit(f"topics absent from {REF}: {missing}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "predictions.json").write_text(json.dumps(predictions, indent=1))
    (args.out_dir / "reference_unfiltered.json").write_text(json.dumps(unfiltered, indent=1))
    (args.out_dir / "reference_gold_persona.json").write_text(json.dumps(gold, indent=1))
    (args.out_dir / "personas.json").write_text(json.dumps(personas, indent=1))

    pairs = len(preds)
    reports = sum(len(s) for p in preds.values() for s in p["predictions"].values())
    print(f"  pairs {pairs} | reports {reports} | instances {len(predictions)}")
    nug = {p: len({q for t in sorted(index[p]['personas']) for q in ref[t]['claims']})
           for p in preds}
    for p, n in nug.items():
        per = {t: len(ref[t]["claims"]) for t in sorted(index[p]["personas"])}
        print(f"    {p:28s} union {n:3d} nuggets | per-persona {per}")
    print(f"  wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
