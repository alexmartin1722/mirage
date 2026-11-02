#!/usr/bin/env python3
"""Build NeuCLIR persona-eval inputs for InfoF1.

A NeuCLIR *unit* is a topic instance (request x language). Each has two
personas: the `real` NIST topic persona and a `synthetic` sibling persona
generated for the same subject. Every report is scored against both.

References are the NIST assessor nuggets, converted to RAGTIME's grouped form:
each nugget question becomes one OR group whose variants are its gold answers,
so a nugget is recalled when the report supports ANY acceptable phrasing and
contributes exactly one denominator item.

NOTE: gold nuggets exist only for the REAL persona -- they are the assessors'
nuggets for the original topic. The synthetic persona has no gold of its own,
so both personas share this nugget pool and differ only under filtering. The
synthetic persona's recall denominator is therefore borrowed, which belongs in
any writeup.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SRC = Path("/exp/kmccormick/persona_work/neuclir_eval")
DEFAULT_BANK = Path("/exp/scale25/neuclir/eval/"
                    "neuclir24-test-nist-qced-merged-assessor-bank.jsonl.gz")


def load_nuggets(bank):
    """{request_id: {question_text: {operator, answers}}} from the assessor bank."""
    out = {}
    for line in gzip.open(bank, "rt"):
        rec = json.loads(line)
        groups = out.setdefault(str(rec["query_id"]), {})
        for item in rec["items"]:
            question = " ".join(str(item["question_text"]).split())
            answers = [a for a in (item.get("gold_answers") or []) if str(a).strip()]
            if not question or not answers:
                continue
            group = groups.setdefault(question, {"operator": "OR", "answers": []})
            seen = {a["answer"] for a in group["answers"]}
            for ans in answers:
                ans = " ".join(str(ans).split())
                if ans not in seen:
                    group["answers"].append({"answer": ans, "sources": []})
                    seen.add(ans)
    return out


def render_article(groups):
    parts = []
    for question, group in groups.items():
        variants = "\n".join(f"- {a['answer']}" for a in group["answers"])
        parts.append(f"Question: {question}\nAccepted answers "
                     f"({group['operator']}):\n{variants}")
    return "\n\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "data/persona_eval/neuclir")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="dir holding the NeuCLIR predictions, topic index and personas")
    ap.add_argument("--bank", type=Path, default=DEFAULT_BANK,
                    help="NIST assessor nugget bank (.jsonl.gz)")
    args = ap.parse_args()

    preds = json.loads((args.src / "predictions/neuclir_predictions.json").read_text())["topic_instances"]
    index = json.loads((args.src / "neuclir_topic_index.json").read_text())["topic_instances"]
    synth = json.loads((args.src / "neuclir_synthetic_personas.json").read_text())["personas"]
    nuggets = load_nuggets(args.bank)

    predictions, unfiltered, personas = {}, {}, {}
    skipped = []
    for unit, pdata in preds.items():
        meta = index.get(unit)
        if meta is None:
            skipped.append((unit, "not in topic index")); continue
        rid = str(meta["request_id"])
        groups = nuggets.get(rid)
        if not groups:
            skipped.append((unit, f"no gold nuggets for request {rid}")); continue
        article = render_article(groups)
        available = list(pdata["predictions"])
        for report_persona, entry in pdata["predictions"].items():
            text = entry.get("prediction")
            if not text:
                skipped.append((f"{unit}/{report_persona}", "empty prediction")); continue
            for ref_persona in available:
                iid = f"{unit}|{report_persona}|ref={ref_persona}"
                sents = [s.strip() for s in text.split("\n") if s.strip()]
                predictions[iid] = {
                    "prediction": text,
                    "sentences": sents,
                    # one claim per sentence: decomposition splits these. An empty
                        # list would mean "pre-decomposed, zero claims" and
                        # silently score precision as 0.
                        "claims": [[s] for s in sents],
                }
                unfiltered[iid] = {"article": article, "claims": groups}
        # persona definitions, for the filtering pass
        personas[unit] = {
            "real": {
                "title": f"NeuCLIR topic {rid} ({meta['lang']}) -- real persona",
                "background": meta["real_persona"]["background"],
                "query": meta["real_persona"]["problem_statement"],
            },
        }
        if rid in synth:
            personas[unit]["synthetic"] = {
                "title": f"NeuCLIR topic {rid} ({meta['lang']}) -- synthetic persona",
                "background": synth[rid]["background"],
                "query": synth[rid]["problem_statement"],
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "predictions.json").write_text(json.dumps(predictions, indent=1))
    (args.out_dir / "reference_unfiltered.json").write_text(json.dumps(unfiltered, indent=1))
    (args.out_dir / "personas.json").write_text(json.dumps(personas, indent=1))

    sizes = [len(v["claims"]) for v in unfiltered.values()]
    print(f"  units {len(preds)} | instances {len(predictions)} | skipped {len(skipped)}")
    print(f"  nuggets per unit: min {min(sizes)} median {sorted(sizes)[len(sizes)//2]} max {max(sizes)}")
    print(f"  persona definitions: {sum(len(v) for v in personas.values())} across {len(personas)} units")
    for s in skipped[:5]:
        print(f"    skipped {s}")
    print(f"  wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
