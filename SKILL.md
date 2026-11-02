---
name: mirage-eval
description: Run MiRAGE (CiteF1/InfoF1) evaluations on RAGTIME, WikiVideo, MAGMaR, or MicroVent. Use when asked to score generated reports against text or video evidence, host a judge server, compare judges, or debug an evaluation run.
---

# Running MiRAGE evaluations

MiRAGE scores generated reports against evidence with two metrics, each having a
precision and a recall side:

- **CiteF1** — precision: is a claim supported by *the source it cites*?
  recall: grouped citation recall.
- **InfoF1** — precision: is a claim supported by the evidence at all?
  recall: nugget/question coverage.

`--eval_type` selects the evidence:

- `reference` — Q+A nugget proxies
- `collection` — the full document or video

**`eval_type` changes precision only.** Recall is computed outside that branch,
so recall scores are identical across the two settings by construction. If a
recall number differs between `reference` and `collection`, that is a bug or run
noise, not a finding.

## Invocation

One driver per (metric, dataset), all sharing `mirage/driver_common.py`:

```bash
python citef1_ragtime.py   --config configs/ragtime_reference.json \
                           --prediction <predictions>.json \
                           --api_base http://<judge-host>:<port>/v1
python infof1_wikivideo.py --config configs/wikivideo_collection.json ...
python citef1_magmar.py    --config configs/magmar_reference.json ...
python infof1_multivent.py --config configs/multivent_mixed_reference.json ...
```

`infof1_multivent.py` / `citef1_multivent.py` serve both MultiVENT partitions;
only the config differs (`microvent_*` vs `multivent_mixed_*`). They read the
query-stage claim sets, keyed by `query_id`.

CLI flags override config keys. Shipped configs use placeholder values for
`api_base`, `output_dir`, and the prediction/video paths — fill those in.

## Judges

| judge | `model_name` | verdict |
|---|---|---|
| prompt-based LLM (e.g. served via vLLM) | `api` | generated yes/no token, or logits |
| CLUE (Qwen2.5-Omni + LoRA) | `clue_api` | its own calibrated probability; `verdict_method` auto-resolves to `native` |

`configs/*_clue.json` are the same evaluation settings with the CLUE judge.
Server wrappers live in `scripts/servers/`.

Never force `verdict_method: generated_token` on a CLUE config — it discards the
calibrated score that is the reason to use CLUE.

## Claim decomposition — get this right first

Decomposition is not perfectly stable even at temperature 0, so CiteF1 and
InfoF1, and the two `eval_type` settings, would each score slightly different
claims. That confounds any comparison between runs. Build the claims once:

```bash
python scripts/build_decomposition_cache.py \
    --predictions-dir <dir> --output <cache>.json \
    --api-base http://<judge-host>:<port>/v1 --max-tokens 2048
```

and reference it from every config:

```json
{"decomposition_cache": "<cache>.json", "allow_uncached_decompositions": false}
```

`allow_uncached_decompositions: false` makes a cache miss fail loudly instead of
silently falling back to a live call. This is also what lets two different
judges score *byte-identical* claims, which is the only way a judge comparison
measures the judge rather than decomposition drift.

Notes:

- **`--max-tokens 2048`.** At 1024, long sentences hit `finish_reason=length`
  and surface as parse failures rather than a clear truncation error.
- A sentence is treated as **already decomposed** unless it carries exactly one
  claim identical to the sentence text, so predictions shipping per-sentence
  `claims` pass through untouched. Check this before assuming a decomposition
  run is needed — some datasets need almost none.

## Failure modes worth knowing

- **Citations that do not resolve produce silent zeros.** If a submission cites
  `<path>/<id>_0.mp4` while the reference registers bare `<id>`, every citation
  misses, every CiteF1 is `0.0`, and nothing raises. Map the spellings with
  `source_id_aliases` in the config. **If a whole metric column is zero, suspect
  ID resolution before believing the number.**
- **bf16 logprob ties.** `yes` and `no` logprobs can be exactly equal.
  `verdict_tie_policy` defaults to `error`; `conservative_negative` resolves to
  unsupported, records `tie_resolution`, and never returns `supported=True`.
- **Batch nondeterminism.** Without a batch-invariant serving configuration,
  logprobs shift with batch composition (order ~0.1 nats), which is enough to
  flip near-tie verdicts between runs.
- **Multimodal encoder budget.** For video collection evaluation the server's
  max batched tokens is also the encoder budget; if it is smaller than the
  longest video's token count, those requests fail. Size it above the longest
  input, but not so large that it forces high-memory GPUs. On an 80 GB card a
  27B model needs `TP=2` to reach a 65,536-token budget; `TP=1` OOMs while
  profiling the KV cache, long before any video is sent.
- **Video preprocessing is host-RAM and thread hungry.** A judge server doing
  video needs real memory and bounded OpenMP threads; the default small
  allocations produce `MemoryError` or `libgomp: Thread creation failed` only
  once video work starts, long after the server looks healthy.
- **Prefix caching for collection eval.** Scoring many claims against one video
  re-encodes the video per claim unless prefix caching is enabled. Check for it
  before concluding the judge is simply slow.
- **Never share one endpoint between decomposition and video collection eval.**
  Video prefills are enormous, so decomposition requests queue behind them and
  the cache build crawls. Measured on one endpoint: 512 sentences per 10 min
  while collection cells ran, 7,168 per 10 min once they were moved off -- a
  14x difference with no other change. Build caches first, or give the builder
  its own endpoint.
- **Drivers can silently bypass the decomposition cache.** A driver that
  constructs its own decomposition `Namespace` rather than passing `args`
  through will drop `decomposition_cache` / `allow_uncached_decompositions` and
  decompose live -- against whatever `--api_base` names, which for a CLUE run is
  a server with no completions route. Check the `_decomp_report.json` for
  `decomposition_cache_hit` before trusting a judge comparison.

## Comparing judges or settings

Only compare runs that differ in the one dimension under study:

- identical claims (shared decomposition cache),
- identical evaluation settings (same config apart from the judge),
- one serving configuration per test set — serving settings affect numerics, so
  mixing them within a dataset makes runs non-comparable.
