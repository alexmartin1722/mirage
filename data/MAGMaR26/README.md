# MAGMaR 2026 shared task evaluation

This directory contains the MAGMaR 2026 inputs used by the MAGMaR-specific
MiRAGE drivers. MAGMaR is a video-report task: systems answer a persona-scoped
query with a report and cite the videos supporting it. Use `infof1_magmar.py`
and `citef1_magmar.py`.

The **videos** are not in this repository: point `--video_dir` at your copy of
the MAGMaR videos (collection evaluation only).

The **system predictions** are. MAGMaR 2026 is a shared task, and the
participating teams have given permission to distribute their submissions, so
`model_preds/` holds one JSON file per run, named `<team>__<run_id>`, converted
from the submitted format by
`scripts/conversion/build_magmar_predictions.py`. `releases/magmar.tar.gz`
packages them alongside the MiRAGE scores computed from them. Point
`--prediction` at one of them, or at your own file in the same format.

## Official settings

| Setting | Config | Precision evidence |
|---------|--------|--------------------|
| Reference | `configs/magmar_reference.json` | Reference claims for the query |
| Collection | `configs/magmar_collection.json` | The query's videos |

```bash
python infof1_magmar.py --config configs/magmar_reference.json \
    --prediction model_preds/<submission>.json

python citef1_magmar.py --config configs/magmar_collection.json \
    --prediction model_preds/<submission>.json \
    --video_dir /path/to/magmar/videos
```

`configs/magmar_*_clue.json` run the same evaluations with the CLUE judge.
`configs/magmar_api.json` is retained as a legacy alias for the reference config.

## Files

| Path | Contents |
|------|----------|
| `MAGMaR2026_queries.jsonl` | The 19 queries: `query_id`, `query_type`, `language`, `title`, `persona_title`, `background` |
| `topic_video_mapping.json` | Topic to video ID list |
| `magmar_reference.json` | Reference as distributed: 19 queries, 92 videos, 6,376 claims |
| `magmar_reference.union.json` | Repaired reference (see below): 19 queries, 89 videos, 6,010 claims |
| `source_id_aliases.json` | Citation spelling to canonical video ID, 83 entries |
| `human_preference/` | Report-preference judgments from three annotators |

Reference entries are keyed by `query_id` and hold `article` (the gold report),
`claims_to_supporting_videos` (the claim to video mapping that defines the recall
denominator), `videos`, and the query metadata.

Predictions are keyed by the same query IDs, each with `prediction`, `sentences`,
`claims` (per-sentence claim lists), and `citations` (per-sentence cited video
paths or IDs). Submissions generally carry per-sentence `claims`, so the drivers
treat them as pre-decomposed and skip the decomposition model.

## Which reference to use

`magmar_reference.json` is the distributed reference. Some of its declared videos
are not reachable on disk, and some claims are supported only by those videos, so
evaluating against it either fails or silently loses claims.

`magmar_reference.union.json` is the repaired reference and is what the official
configs use. It was built by taking the union of each query's declared videos and
the videos actually referenced by `claims_to_supporting_videos`, then dropping
videos absent on disk (alias-aware) and any claim left without a reachable
supporting video. Every entry records its own provenance under
`reference_repair`:

```json
"reference_repair": {
  "union_with_claim_supporting_videos": true,
  "videos_added_by_union": [],
  "videos_dropped_unreachable_on_disk": [],
  "alias_aware": true,
  "claims_dropped_no_reachable_video": 0
}
```

Summed over queries the repair added 24 video slots, dropped 26 unreachable ones,
and dropped 366 claims — 92 to 89 distinct videos and 6,376 to 6,010 claims. The
per-query fields let you see exactly what changed for a given query rather than
trusting the totals.

## Citation identifiers — read this before trusting a zero

Submissions cite videos inconsistently. Many cite a file path with a segment
suffix, `.../<video_id>_0.mp4`, while the reference registers the bare
`<video_id>`. The source resolver deliberately does **not** strip such suffixes
on its own, because doing so could silently merge genuinely different sources; it
keeps the unrecognized ID and scores the citation as unavailable.

The consequence is a failure mode that looks like a result: **every citation
misses, every CiteF1 is `0.0`, and nothing raises an error.** One submission
scored zero across all 19 queries for exactly this reason.

`source_id_aliases.json` maps the observed spellings to canonical IDs and is
pinned in the official configs. Of its 83 entries, 82 are segment-suffixed
spellings (`<id>_<n>` to `<id>`) and one is a documented legacy ID correction.
Every alias target is a real reference video, which is what makes the mapping
auditable rather than a guess — no on-disk video name ends in `_<digits>`, so
collapsing the suffix cannot merge distinct videos.

If a whole metric column is zero, check identifier resolution before believing
the number.

## Human judgments

`human_preference/human_pref_annotation_{1,2,3}.json` — one file per annotator,
keyed by topic then question. Each entry holds `query_id`, `query`, `persona`,
`predictions` (the report text per system), `scores` (a 1-4 rating per system),
and `preferred_system`.

This is MAGMaR's only human signal, and it is **extrinsic**: a holistic judgment
of whether a report is a good answer to the query. It is not a claim-level
verification, so it measures something different from what CiteF1 and InfoF1
measure. Expect weak correlation, and read a low value as a construct difference
rather than a metric failure.

Details that matter when using these files:

- **Higher is better.** `preferred_system` carries the maximum score in 54 of 57
  annotator-by-query cells and the minimum in none.
- **The design is not fully balanced.** 17 systems appear, but only **14** are
  scored in all 57 cells; `reports_qa_iter_q_baseline` and
  `reports_qa_iter_q_ginger` appear in 36 and `4_7_all_reports_Mahesh_Bhosale`
  in 48. Averaging a system's score over only the cells where it appears makes
  system means incomparable, so restrict to a fixed system pool when ranking.
- **Averaging order changes the answer.** Averaging annotator scores before
  ranking is not the same as computing a correlation per annotator and averaging
  those. Pick the convention the analysis calls for and state it.

## Rebuilding the reference

`scripts/conversion/build_magmar_reference.py` builds a reference from the
organizer notes:

```bash
python scripts/conversion/build_magmar_reference.py \
    --notes_dir /path/to/notes \
    --queries data/MAGMaR26/MAGMaR2026_queries.jsonl \
    --video_mapping data/MAGMaR26/topic_video_mapping.json \
    --output data/MAGMaR26/magmar_reference.json
```

Pass `--source_id_aliases` to apply the alias map during the build.
