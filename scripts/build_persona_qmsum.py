#!/usr/bin/env python3
"""Build QMSum persona-eval inputs for InfoF1.

A QMSum *unit* is a meeting; its personas are the roles present (Project
Manager, Marketing, Industrial Designer, User Interface). Each role has gold
query/answer pairs written for it, so -- as with RAGTIME -- a human-assigned
per-persona reference exists for free alongside the unioned one.

Unlike RAGTIME and NeuCLIR the gold here is prose, not nugget Q/A groups, so
these use the generic `infof1.py` driver with reference claims taken as the
sentences of the gold answers. There is no OR-group structure to preserve.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_SRC = Path("/exp/kmccormick/persona_work/qmsum_eval")

_SENT = re.compile(r"(?<=[.!?])\s+")


def claims_of(answers):
    """Sentences of the gold answers, de-duplicated, order preserved."""
    out, seen = [], set()
    for ans in answers:
        for sent in _SENT.split(" ".join(str(ans).split())):
            sent = sent.strip()
            if len(sent) > 1 and sent not in seen:
                out.append(sent)
                seen.add(sent)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "data/persona_eval/qmsum")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="dir holding the QMSum predictions and product index")
    args = ap.parse_args()

    preds = json.loads((args.src / "predictions/qmsum_product_predictions.json").read_text())["meetings"]
    index = json.loads((args.src / "qmsum_product_index.json").read_text())

    predictions, unfiltered, gold, personas = {}, {}, {}, {}
    skipped = []
    for meeting, pdata in preds.items():
        meta = index.get(meeting)
        if meta is None:
            skipped.append((meeting, "not in index")); continue
        roles = meta["personas"]
        available = [p for p in pdata["predictions"] if p in roles]
        # per-persona gold, and the union across the meeting's personas
        per = {p: claims_of(q["answer"] for q in roles[p]["queries"]) for p in roles}
        union, seen = [], set()
        for p in sorted(per):
            for c in per[p]:
                if c not in seen:
                    union.append(c); seen.add(c)
        union_article = "\n\n".join(" ".join(q["answer"] for q in roles[p]["queries"])
                                    for p in sorted(roles))
        for report_persona, entry in pdata["predictions"].items():
            text = entry.get("prediction")
            if not text:
                skipped.append((f"{meeting}/{report_persona}", "empty prediction")); continue
            for ref_persona in available:
                iid = f"{meeting}|{report_persona}|ref={ref_persona}"
                sents = [s.strip() for s in _SENT.split(" ".join(text.split())) if s.strip()]
                predictions[iid] = {
                    "prediction": text,
                    "sentences": sents,
                    # one claim per sentence: decomposition splits these. An empty
                        # list would mean "pre-decomposed, zero claims" and
                        # silently score precision as 0.
                        "claims": [[s] for s in sents],
                }
                unfiltered[iid] = {"article": union_article, "claims": union}
                gold[iid] = {
                    "article": " ".join(q["answer"] for q in roles[ref_persona]["queries"]),
                    "claims": per[ref_persona],
                }
        personas[meeting] = {
            p: {"title": roles[p]["role"],
                "background": f"{roles[p]['role']} in an AMI product-design meeting.",
                "query": " ".join(q["query"] for q in roles[p]["queries"])}
            for p in roles
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "predictions.json").write_text(json.dumps(predictions, indent=1))
    (args.out_dir / "reference_unfiltered.json").write_text(json.dumps(unfiltered, indent=1))
    (args.out_dir / "reference_gold_persona.json").write_text(json.dumps(gold, indent=1))
    (args.out_dir / "personas.json").write_text(json.dumps(personas, indent=1))

    u = [len(v["claims"]) for v in unfiltered.values()]
    g = [len(v["claims"]) for v in gold.values()]
    print(f"  meetings {len(preds)} | instances {len(predictions)} | skipped {len(skipped)}")
    print(f"  union claims per unit:  min {min(u)} median {sorted(u)[len(u)//2]} max {max(u)}")
    print(f"  gold claims per persona: min {min(g)} median {sorted(g)[len(g)//2]} max {max(g)}")
    for s in skipped[:5]: print(f"    skipped {s}")
    print(f"  wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
