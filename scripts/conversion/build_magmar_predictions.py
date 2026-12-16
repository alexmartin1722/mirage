"""Convert MAGMaR 2026 shared-task submissions into MiRAGE prediction files.

Submissions arrive in two shapes:

``generation``  JSONL, one row per query, ``{metadata: {query_id, run_id},
                responses: [{text, citations}], references: [...]}``. This is
                the submission spec; most runs use it.
``sections``    JSON, one record per query, ``{query_id, sections: [{text,
                citation: {video_id, ...}}]}``.

Both become ``{query_id: {prediction, sentences, claims, citations}}``. Claims
are seeded one per response -- never an empty list, which the drivers read as
"pre-decomposed, zero claims" and score as zero precision. Pass
``--decompose_claims`` with a decomposition cache to expand the seeds.

Retrieval-only submissions carry no report text and are skipped: MiRAGE scores
reports, not ranked lists.
"""

import argparse
import json
from pathlib import Path


def _load_rows(path):
    """Read JSON or JSONL; several submissions carry the wrong extension."""
    text = path.read_text()
    try:
        data = json.loads(text)
        return list(data.values()) if isinstance(data, dict) else data
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def _units(row):
    """Yield (text, citations) pairs from either submission shape."""
    if isinstance(row.get("responses"), list):
        for r in row["responses"]:
            yield r.get("text", ""), list(r.get("citations") or [])
    elif isinstance(row.get("sections"), list):
        for s in row["sections"]:
            cite = s.get("citation") or {}
            vid = cite.get("video_id")
            yield s.get("text", ""), ([vid] if vid else [])


def _query_id(row):
    meta = row.get("metadata") or {}
    return str(meta.get("query_id", row.get("query_id", "")))


def convert(path, known):
    preds, skipped = {}, 0
    for row in _load_rows(path):
        if not isinstance(row, dict):
            skipped += 1
            continue
        qid = _query_id(row)
        units = [(t, c) for t, c in _units(row) if t and t.strip()]
        if not qid or not units:
            skipped += 1
            continue
        if known and qid not in known:
            skipped += 1
            continue
        sents = [t.strip() for t, _ in units]
        preds[qid] = {
            "prediction": " ".join(sents),
            "sentences": sents,
            "claims": [[s] for s in sents],
            "citations": [c for _, c in units],
        }
    return preds, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", type=Path, nargs="+", required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    known = set(json.loads(a.reference.read_text()))
    a.out.mkdir(parents=True, exist_ok=True)
    kept = 0
    for path in sorted(a.submissions):
        try:
            preds, skipped = convert(path, known)
        except Exception as exc:                       # noqa: BLE001
            print(f"  {path.name:58} FAILED {type(exc).__name__}: {exc}")
            continue
        if not preds:
            print(f"  {path.name:58} no report text -- skipped")
            continue
        name = path.stem if path.stem != "submission_generation" else path.parent.name
        (a.out / f"{name}.json").write_text(json.dumps(preds, indent=2))
        n_sent = sum(len(p["sentences"]) for p in preds.values())
        n_cite = sum(len(c) for p in preds.values() for c in p["citations"])
        print(f"  {name:58} {len(preds):3d} queries {n_sent:4d} units "
              f"{n_cite:4d} citations" + (f"  [{skipped} skipped]" if skipped else ""))
        kept += 1
    print(f"converted {kept} runs")


if __name__ == "__main__":
    main()
