# MultiVENT-Raw / MicroVent

Inputs for evaluating **report generation** on MultiVENT-Raw. A system answers a
query using a collection of videos and cites the videos supporting each claim,
so both MiRAGE metrics apply:

| Metric | Driver | Question it answers |
|--------|--------|---------------------|
| InfoF1 | `infof1_multivent.py` | Is the information in the report correct and complete? |
| CiteF1 | `citef1_multivent.py` | Are the citations attached to each claim correct? |

## What this directory provides

```
microvent/          32 queries    annotations/
multivent-mixed/   222 queries    annotations/ + predictions/example_prediction.json
rag-{mixed,raw}-{retriever}-{10,20}/      16 retrieval partitions
                                          annotations -> ../multivent-mixed/annotations
```

`annotations/` holds the queries, qrels, and the reference claim sets at four
claim granularities:

```
reference-claims-query.json     222 claim sets, one per query
reference-claims-persona.json   129 claim sets, keyed by persona_id
reference-claims-event.json     130 claim sets
reference-claims-video.json     130 claim sets
```

Granularity selects which reference a run is scored against and changes nothing
else, so the four are directly comparable. The 16 `rag-*` partitions share one
query set and one reference and differ only in which videos the retriever
returned (2 conditions x 4 retrievers x 2 depths).

Each reference is keyed by whatever identifier suits its granularity --
`topic_id` for query/event/video, `persona_id` for persona -- and the drivers
resolve all three, so every `reference-claims-*.json` works as-is with no
preprocessing. Several queries share a persona, so persona claim sets are
matched many-to-one by design.

## System predictions

The MultiVENT-Raw system runs are distributed with this repository, with the
permission of the systems' authors. Each `*/predictions/` directory holds one
JSON file per system for that retrieval setting; `releases/multivent-raw.tar.gz`
packages them alongside the MiRAGE scores computed from them.

You can equally bring your own predictions.
`predictions/example_prediction.json` shows the expected format -- a mapping from query id to a list of sentences:

```json
{
  "multivent-raw-query-1": [
    {"text": "...", "citations": ["Qt9wptXj3HL1N0OJ_0000", "..."]},
    {"text": "...", "citations": ["..."]}
  ]
}
```

`citations` may be omitted for InfoF1, which ignores them, but CiteF1 requires
them. Claims are decomposed at evaluation time; predictions should carry raw
sentences, not pre-decomposed claims.

## Videos are not in this repository

MultiVENT-Raw is ~4.1 TB of video and MicroVent ~27 GB, so neither is
distributed here. Download them separately and point `--video_dir` at your copy.
Only the **collection** setting reads video; the **reference** setting scores
against reference claims and needs no video at all.

## Running

```bash
# reference setting -- no video required
python infof1_multivent.py --config configs/multivent_raw_reference.json \
    --prediction /path/to/your_run.json

# collection setting -- video-grounded precision
python citef1_multivent.py --config configs/multivent_raw_reference.json \
    --eval_type collection \
    --prediction /path/to/your_run.json \
    --video_dir /path/to/multivent-raw/videos
```

To score a different claim granularity, point `--reference` at the
corresponding `reference-claims-*.json`.
