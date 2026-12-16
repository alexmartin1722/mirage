"""Build MiRAGE predictions for the WikiVideo runs that carry citations.

Most WikiVideo benchmark reports are stored as plain text with no citations,
so only InfoF1 is meaningful for them. Three runs were post-processed into
per-sentence citations and are stored as one ``<key>_claims.json`` per topic
holding ``lead_section`` (sentences), ``lead_citations`` (one list per
sentence) and ``lead_claims``. For those three, CiteF1 is meaningful too.

Citations are written as ``"<video_id>.mp4,<relevance>"``; the drivers want a
video reference, so the trailing score is dropped and the id is rendered in
the ``videos/<id>.mp4`` form the shipped predictions use.

``lead_claims`` is deliberately ignored: those claims came from a different
decomposer, and the official settings decompose with our own judge so that
every run is scored against byte-identical claims.
"""

import argparse
import json
from pathlib import Path

SUFFIX = "_claims.json"


def normalise_citation(raw):
    """``"abc.mp4,0.34"`` -> ``"videos/abc.mp4"``; ignore unusable entries."""
    if not isinstance(raw, str):
        return None
    vid = raw.split(",")[0].strip()
    if not vid:
        return None
    if not vid.endswith(".mp4"):
        vid += ".mp4"
    return vid if vid.startswith("videos/") else f"videos/{vid}"


def flatten(cites):
    """One run nests its citation lists one level deeper than the others."""
    out = []
    stack = list(cites or [])
    while stack:
        item = stack.pop(0)
        if isinstance(item, list):
            stack = list(item) + stack
        else:
            got = normalise_citation(item)
            if got and got not in out:
                out.append(got)
    return out


def build(src_dir, key_to_topic):
    preds, unmapped = {}, 0
    for path in sorted(Path(src_dir).glob(f"*{SUFFIX}")):
        key = path.name[: -len(SUFFIX)]
        topic = key_to_topic(key)
        if topic is None:
            unmapped += 1
            continue
        data = json.loads(path.read_text())
        sents = [s.strip() for s in (data.get("lead_section") or []) if s and s.strip()]
        if not sents:
            continue
        cites = list(data.get("lead_citations") or [])
        cites += [[]] * (len(sents) - len(cites))
        preds[topic] = {
            "prediction": " ".join(sents),
            "sentences": sents,
            "claims": [[s] for s in sents],
            "citations": [flatten(c) for c in cites[: len(sents)]],
        }
    return preds, unmapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--topic-keyed", nargs="*", default=[], metavar="NAME=DIR",
                    help="source directory whose files are named by topic")
    ap.add_argument("--query-keyed", nargs="*", default=[], metavar="NAME=DIR",
                    help="source directory whose files are named by query id")
    a = ap.parse_args()

    reference = json.loads(a.reference.read_text())
    known = set(reference)
    by_query = {str(v.get("query_id")): t for t, v in reference.items()
                if v.get("query_id") is not None}

    a.out.mkdir(parents=True, exist_ok=True)
    for spec, keyed in ((a.topic_keyed, "topic"), (a.query_keyed, "query")):
        for item in spec:
            name, _, src = item.partition("=")
            if keyed == "topic":
                resolve = lambda k: (k if k in known
                                     else (k.replace(" ", "_")
                                           if k.replace(" ", "_") in known else None))
            else:
                resolve = by_query.get
            preds, unmapped = build(src, resolve)
            out = a.out / f"{name}.json"
            out.write_text(json.dumps(preds, indent=2))
            n_cite = sum(len(c) for p in preds.values() for c in p["citations"])
            n_sent = sum(len(p["sentences"]) for p in preds.values())
            flag = f"  [{unmapped} off-release]" if unmapped else ""
            print(f"  {name:62} {len(preds):3d} topics {n_sent:5d} sentences "
                  f"{n_cite:5d} citations{flag}")


if __name__ == "__main__":
    main()
