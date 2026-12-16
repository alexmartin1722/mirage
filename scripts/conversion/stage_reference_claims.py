"""Stage reference claims so they can be decontextualized from a frozen cache.

``recall_claim_context: decontextualize`` rewrites the *reference* claims as
well as the prediction sentences, so those rewrites must come from the same
frozen artifact -- otherwise each system's run decontextualizes the reference
again and the recall denominators drift apart, which is exactly what the cache
exists to prevent.

``build_decomposition_cache.py`` only reads prediction files, so this writes
the reference claims out in prediction shape. The cache key is
``sha256(claim \\x00 " ".join(claims))``, and the builder assembles that report
context from the record's own sentences, so presenting the claim list as
``sentences`` reproduces the keys the drivers look up.

The two drivers group the reference differently -- InfoF1 over ``claims``,
CiteF1 over the keys of ``claims_to_supporting_videos`` -- so each needs its
own record.
"""

import argparse
import json
import pathlib
from pathlib import Path

def resolved_claim_lists(reference_path, aliases_path, topics):
    """Reproduce the claim list the drivers actually decontextualize.

    Every driver -- WikiVideo and MAGMaR, InfoF1 and CiteF1 -- builds it with
    ``prepare_reference_source_mappings``, which canonicalizes source ids and
    drops claims with no attesting source. It is much narrower than the raw
    ``claims_to_supporting_videos`` keys (74 claims down to 6 on one WikiVideo
    topic), and the cache key hashes each claim against the join of that exact
    list, so an approximation misses every lookup. Call the real function.

    Only ``topics`` are resolved, mirroring the drivers, which iterate the
    predictions: some reference entries carry source ids that the resolver
    rejects outright, and those entries are never reached in a real run.
    """
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from mirage.driver_common import (
        build_task_source_resolver, prepare_reference_source_mappings)

    reference = json.loads(pathlib.Path(reference_path).read_text())
    aliases = (json.loads(pathlib.Path(aliases_path).read_text())
               if aliases_path else None)
    resolver = build_task_source_resolver(reference, video_dir=None,
                                          aliases=aliases)
    out = {}
    for qid in topics:
        claim_to_sources, _, _ = prepare_reference_source_mappings(
            reference[qid], resolver, instance_id=qid)
        out[qid] = list(claim_to_sources)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--aliases", type=Path, default=None)
    ap.add_argument("--predictions-dir", type=Path, required=True,
                    help="scopes staging to the instances a run will score")
    a = ap.parse_args()

    reference = json.loads(a.reference.read_text())
    topics = sorted({t for p in sorted(a.predictions_dir.glob("*.json"))
                     if not p.name.startswith("_")
                     for t in json.loads(p.read_text()) if t in reference})
    resolved = resolved_claim_lists(a.reference, a.aliases, topics)
    staged, total = {}, 0
    for topic in topics:
        claims = list(resolved.get(topic) or [])
        claims = [str(c) for c in claims if str(c).strip()]
        if not claims:
            continue
        staged[topic] = {
            "prediction": " ".join(claims),
            "sentences": claims,
            "claims": [[c] for c in claims],
            "citations": [[] for _ in claims],
        }
        total += len(claims)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(staged, indent=2))
    print(f"{len(staged)} instances, {total} resolved reference claims -> {a.out}")


if __name__ == "__main__":
    main()
