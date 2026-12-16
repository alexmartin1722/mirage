"""Stage the full WikiVideo reference and convert the benchmark reports into
MiRAGE prediction files.

The repository ships ``human_eval_subset.json`` -- the 10 topics that carry
human judgments. It is an exact subset of the 56-topic release, so the full
reference is a drop-in once its keys are normalised to the underscore spelling
the predictions use.

System reports live as ``<caption_source>/<generator>.json`` holding
``{topic: {query, article}}``. MiRAGE wants ``{topic: {prediction, sentences,
claims, citations}}``, so each article is split into sentences and seeded with
one claim per sentence -- never an empty list, which the drivers read as
"pre-decomposed, zero claims" and score as zero precision. Pass
``--decompose_claims`` with a decomposition cache to expand the seeds.

The reports carry no citations, so ``citations`` is empty: InfoF1 is
meaningful, CiteF1 is not. See the WikiVideo README.
"""

import argparse
import json
import re
from pathlib import Path

_ABBREV = {
    "u.s", "u.k", "u.n", "e.g", "i.e", "etc", "vs", "approx", "no",
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "gen", "sen",
    "rep", "gov", "lt", "col", "capt", "sgt", "mt", "ft", "inc", "ltd",
    "co", "corp", "dept", "est", "fig", "a.m", "p.m", "b.c", "a.d",
}
_BOUNDARY = re.compile(r"(?<=[.!?])(\s+)")


def normalise_topic(topic):
    """The release spells topics with spaces, the predictions with underscores."""
    return topic.replace(" ", "_")


def split_sentences(text):
    """Split a report into sentences, newlines acting as hard boundaries."""
    text = re.sub(r"</?lead>", "", text or "").strip()
    if not text:
        return []
    out = []
    for line in text.split("\n"):
        if line.strip():
            out.extend(_split_line(line.strip()))
    return out


def _split_line(text):
    parts, buf = [], ""
    for piece in _BOUNDARY.split(text):
        if piece.isspace():
            tail = buf.rstrip()
            last = tail.split()[-1] if tail.split() else ""
            stem = last[:-1].lower() if last.endswith(".") else ""
            # Veto boundaries that close an abbreviation, an initial, or a
            # numbered list marker ("1. **Bold"); a year still ends a sentence.
            is_marker = stem.isdigit() and tail == last
            if stem in _ABBREV or is_marker or (len(stem) == 1 and stem.isalpha()):
                buf += piece
                continue
            if buf.strip():
                parts.append(buf.strip())
            buf = ""
        else:
            buf += piece
    if buf.strip():
        parts.append(buf.strip())
    return parts


def build_prediction(article):
    sentences = split_sentences(article)
    return {
        "prediction": " ".join(sentences),
        "sentences": sentences,
        "claims": [[s] for s in sentences],
        "citations": [[] for _ in sentences],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, required=True,
                    help="final_data_2015-2025.json, the 56-topic release")
    ap.add_argument("--articles", type=Path, required=True,
                    help="model_outputs/articles directory")
    ap.add_argument("--reference-out", type=Path, required=True)
    ap.add_argument("--predictions-out", type=Path, required=True)
    a = ap.parse_args()

    release = json.loads(a.release.read_text())
    reference = {normalise_topic(k): v for k, v in release.items()}
    if len(reference) != len(release):
        raise SystemExit("topic names collide once normalised")
    a.reference_out.parent.mkdir(parents=True, exist_ok=True)
    a.reference_out.write_text(json.dumps(reference, indent=2))
    print(f"reference: {len(reference)} topics -> {a.reference_out}")

    a.predictions_out.mkdir(parents=True, exist_ok=True)
    known = set(reference)
    total = 0
    for src in sorted(a.articles.glob("*/*.json")):
        name = f"{src.parent.name}__{src.stem}"
        reports = json.loads(src.read_text())
        preds, unknown = {}, []
        for topic, entry in reports.items():
            key = normalise_topic(topic)
            article = entry.get("article") if isinstance(entry, dict) else None
            if not article:
                continue
            if key not in known:
                unknown.append(key)
                continue
            preds[key] = build_prediction(article)
        out = a.predictions_out / f"{name}.json"
        out.write_text(json.dumps(preds, indent=2))
        n_sent = sum(len(p["sentences"]) for p in preds.values())
        flag = f"  [{len(unknown)} off-release]" if unknown else ""
        print(f"  {name:62} {len(preds):3d} topics {n_sent:5d} sentences{flag}")
        total += 1
    print(f"converted {total} systems")


if __name__ == "__main__":
    main()
