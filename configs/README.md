# Config Files for Running MiRAGE

## Evaluation configs

The task configs in this directory use the same names as command-line flags.
Values loaded from JSON act as defaults; an explicitly supplied CLI flag takes
precedence. The bundled WikiVideo, MAGMaR, MicroVent, and RAGTIME evaluation
configs pin the safe claim-context policy explicitly:

```json
{
    "precision_claim_context": "none",
    "recall_claim_context": "none"
}
```

These two settings control auxiliary context about the claim being judged;
they do not remove the reference, collection item, cited source, or cited
prediction sentence used as verification evidence. Direction-specific settings
override the shared fallback:

```json
{
    "claim_context": "sentence",
    "precision_claim_context": "none",
    "recall_claim_context": "full"
}
```

The effective precedence is direction-specific setting, then
`claim_context`, then `none`. Valid modes are listed below.

This precedence is semantic and applies across JSON and CLI values. Therefore,
with a bundled config that pins both direction-specific keys to `none`, this is
the explicit way to opt into full context for both directions:

```bash
python infof1_wikivideo.py \
    --config configs/wikivideo_reference.json \
    --precision_claim_context full \
    --recall_claim_context full
```

Alternatively, edit or remove the direction-specific keys in a copy of the
config and use `claim_context` as the shared fallback. Passing only
`--claim_context full` does not supersede direction-specific values already
pinned by the config.

| Mode | Verification-time behavior |
|------|----------------------------|
| `none` | No auxiliary claim context (default) |
| `sentence` | The claim's originating sentence |
| `full` | The complete text from which the claim originated |
| `decontextualize` | A self-contained claim verified without auxiliary context |

Use `sentence` or `full` only as an intentional evaluation variant. They can
help a judge interpret pronouns or elliptical claims, but they can also reveal
the target fact—especially when evaluating recall with the reference as full
claim context. Calibrate context-bearing settings with unsupported as well as
supported examples. For CiteF1, context settings do not change which citations
count as evidence; `citation_evidence_mode` controls multi-citation handling
for Cite Precision only. Cite Recall always judges each individual
prediction-sentence occurrence under each valid source separately and takes a
binary maximum; it never concatenates separate report sentences.

`clue` and `clue_api` have a claim/evidence interface with no separate
auxiliary-context field. They therefore implement `none` and
`decontextualize` at verification time. A config requesting `sentence` or
`full` remains valid and can be reused with another backend, but CLUE ignores
the auxiliary context and logs an explicit warning; its effective behavior is
`none`, without changing the verification evidence.

Effective precision and recall context modes are included in output filenames,
including the default `none`, so runs using different evidence boundaries do
not overwrite one another.

## Video collection evidence policies

Video collection evaluation has two independent binary-only controls:

| Setting | Compatibility default | Official Microvent/WikiVideo Collection |
|---|---|---|
| `video_stream_policy` | `container` | `visual_only` |
| `video_verification_policy` | `default` | `strict_visual` |

`container` preserves the historical behavior and passes the original media
value to the backend. `visual_only` instead requires a regular local file and
creates a content-addressed MP4 containing exactly one video stream. It maps
only the first video stream; drops audio, subtitle, data, attachment, chapter,
and container metadata; and removes every SEI NAL unit where hidden captions
can be carried. The lossless remux implementation accepts only H.264 and HEVC,
whose in-band caption locations are covered by the configured bitstream
filters. Any other codec, missing `ffmpeg`/`ffprobe`, failed command, invalid
probe response, residual stream, or advertised closed-caption payload stops
the evaluation. The original container is never used as a fallback.

The output is cached by source path and SHA-256, transform version, tool
versions, and bitstream filter, so same-basename files and changed source bytes
cannot reuse one another's artifact. The active configs persist these files at
`outputs/<task>/visual_only_cache`; each MP4 has a neighboring
`*.provenance.json` sidecar containing input/output hashes, stream types,
codec/filter, exact tool paths and versions, and cache material. Collection
verdict traces link each evaluated source to its derived path and sidecar. The
policy names are also included in output filenames. `outputs/` is ignored by
Git, but retain the cache with the corresponding run when an audit is needed.

`strict_visual` tells the binary judge to use only visible sampled frames and
text rendered in those frames. Audio, hidden captions, filenames, container
metadata, outside knowledge, and plausibility are excluded. A `yes` requires
direct support for every material element, including identities, roles,
places, dates, times, quantities, relationships, and negation; partial or
merely topical support is `no`. `fps` still controls which rendered frames the
judge sees and should be calibrated separately.

The two policies are configurable independently. Their defaults remain
`container` and `default` for backward compatibility. `visual_only` is
incompatible with audio/AV scoring by design; use a dedicated audio/AV run
with `container`, rather than expecting stripped media to retain audio.
`strict_visual` also requires a prompt-based video judge; collection runs fail
explicitly if it is selected with CLUE/CLUE API, whose native interface has no
place to supply this policy prompt.

## Binary verdict settings

The active hosted RAGTIME, Microvent, and WikiVideo configs pin the binary
judge behavior:

```json
{
    "verdict_method": "generated_token",
    "verdict_max_retries": 2,
    "verdict_logits_mode": "top_logprobs",
    "stream": false
}
```

`generated_token` asks the prompt-based judge for exactly one lowercase `yes`
or `no` token. The response parser requires an anchored answer; an explanation,
punctuation, an ambiguous response, or an empty response is malformed. Only
malformed verdicts use `verdict_max_retries`. Exhausting those retries stops
the evaluation instead of silently scoring the claim unsupported.

`verdict_logits_mode` is dormant while `verdict_method` remains
`generated_token`. The active hosted configs nevertheless pin
`top_logprobs` so that an explicit `--verdict_method logits` audit uses the
path validated for the configured Qwen3.5-27B proxy. That proxy
intermittently ignored a singleton forced token in `forced_pair`; the
one-request `top_logprobs` path completed the live task probes and validates
the emitted label, its logprob, and both raw candidates. The configs also pin
`stream: false`, which is required because the current streaming response path
does not retain token logprobs. This endpoint-specific choice does not change
the general CLI default or require other model/server configs to use
`top_logprobs`.

The other public setting is `logits`. It compares the first-token score of
`yes` with `no`, normalizes that binary mass into `probability_yes`, and retains
the raw scores as provenance while the current metrics use only the resulting
Boolean decision. `verdict_logits_mode` selects one of two deterministic vLLM
extraction paths:

- `forced_pair` (default) makes two requests, separately forcing exact
  lowercase `yes` and `no`, and compares their raw logprobs.
- `top_logprobs` sends both exact token IDs as the generation allowlist, then
  makes one request with temperature 0, one output token, thinking disabled,
  and `top_logprobs=20`. It retains raw full-vocabulary candidates and accepts
  only exact lowercase `yes` and `no` bytes/text (no leading spaces or case
  aliases). The emitted label and its position logprob must match its candidate;
  missing, duplicated, nonfinite, inconsistent, or tied values fail closed.

This mode requires vLLM, including for `model_name: api`: the remote endpoint
must be a compatible vLLM server. MiRAGE raises an error when the selected
capability is unavailable. It never silently switches extraction modes or
falls back from logits to generated output.

The API scorer normally discovers lowercase `yes` and `no` IDs through the
vLLM `/tokenize` endpoint. A proxy that exposes chat completions and raw
logprobs but not `/tokenize` can provide the IDs explicitly:

```json
{
  "verdict_method": "logits",
  "verdict_logits_mode": "top_logprobs",
  "verdict_token_ids": {"yes": 9405, "no": 2083}
}
```

The mapping is strict: it must contain exactly `yes` and `no`, with distinct
nonnegative integer values. The example IDs are verified for the
Qwen3.5-27B tokenizer and are not portable to other tokenizers. Supplying them
bypasses discovery only. `forced_pair` still makes the two separately forced
requests; `top_logprobs` sends the two IDs together as an allowlist but compares
their raw full-vocabulary candidate logprobs. Without explicit IDs, either mode
requires `/tokenize`; the allowlist is never silently omitted. Output filenames
record this example as the compact tag
`verdict_token_ids-yes9405-no2083`.

The CLI default, `auto`, resolves to `generated_token` for prompt-based models
and to `native` for `clue` and `clue_api`. CLUE's calibrated probability is
thresholded into the same binary decision shape; its probability is retained
as provenance. `native` is a resolved internal value, not a selectable config
value. Output filenames include the resolved method and retry count, and
`dump_claim_verdicts` retains the available method, resolved `logits_mode`, raw
output, probability/logprobs, and attempt count for individual judgments.

Set `dump_decompositions` to `true` to retain the corresponding preprocessing
audit. InfoF1 and CiteF1 write it beside the score file as
`*_decomp_report.json`. It includes every prediction sentence's input claims,
decomposed/evidence claims, precision claims after optional
decontextualization, and explicit API/parse/skip/fallback status. When
`recall_claim_context` is `decontextualize`, each instance also has an additive
`reference_decontextualization` block. That block records the full input
context, every original reference hypothesis, every transformed output and
scoring claim, per-call attempts/status/fallback, and occurrence-preserving
lineage from each output back to its input claim. This is particularly
important for auditing plausible-looking but unsupported details introduced
while rewriting a reference claim. Reports produced in `none` mode retain the
original version-1 prediction-only shape. A `null` `parse_success` means parsing
was not performed or its provenance was not available; it must not be
interpreted as success. This diagnostic flag does not alter the score filename
or metric behavior. A config with
`decompose_claims: true` can be overridden from the command line with
`--no-decompose_claims`.

Use an explicit override to run a vLLM logit audit from an official config:

```bash
python infof1_wikivideo.py \
    --config configs/wikivideo_reference.json \
    --verdict_method logits \
    --verdict_logits_mode top_logprobs
```

## WikiVideo configs

The WikiVideo Reference and Collection configs decompose predicted sentences,
preserve repeated claim occurrences, use no auxiliary claim context in either
direction, and use independent citation evidence. Reference Info Precision uses
the full reference proxy, while Collection Info Precision uses the declared
gold videos. Info Recall searches the prediction's atomic claims in windows of
at most 100 claims rather than passing an arbitrarily long submission as one
verification context; this is the task's context-rot guard. The Collection
config pins the hosted video path to 1 frame per second. Supply the local
`video_dir` separately when running Collection evaluation. The Collection
config also pins `visual_only` plus `strict_visual` and retains its prepared
media audit under `outputs/wikivideo/visual_only_cache`.

## WikiVideo and MAGMaR source identifiers

The WikiVideo and MAGMaR drivers separate citation identity from media
location. Reference CiteF1 obtains canonical source IDs from
`supporting_videos`; WikiVideo InfoF1 collection precision instead uses the
ordered keys of the topic's `videos` metadata object as its authoritative gold
collection. Prediction citations may be bare IDs, filenames, relative or
absolute paths, `file://` URIs, or Windows-style paths; the drivers normalize
unambiguous forms to the reference ID and deduplicate aliases in citation
order.

The recognized media suffixes are `.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`, and
`.avi`, case-insensitively. Normalization removes one known suffix only; it
does not strip arbitrary suffixes or guess that a MAGMaR ID ending in `_0`
refers to the ID without `_0`. Recognized YouTube watch/short URLs are reduced
to their video ID.

Unknown submitted IDs remain visible as unavailable CiteF1 evidence instead
of aborting the run. Only ambiguous aliases fail: selecting one of several
known sources would otherwise change the citation judgment.

Use `source_id_aliases` only for a verified dataset-specific correction. It is
an inline JSON object from submitted/local ID to canonical reference ID. The
MAGMaR configs pin the known workshop/media spelling explicitly:

```json
{
    "source_id_aliases": {
        "S0C0crjCBvM": "S0C0crjCBvM3"
    }
}
```

This setting does not turn on suffix heuristics. In particular,
`S0C0crjCBvM3_0` remains its own unknown ID unless it is separately declared.

`video_dir` in the collection configs is only the local media root. Collection
evaluation resolves each canonical source ID to a unique file beneath that
root before invoking the media judge. A submission's machine-specific path is
therefore never used as the collection path. Reference evaluation does not
need `video_dir`. Missing gold collection media is an error rather than a
warning followed by evaluation against a smaller collection. Collection
verdict dumps retain the canonical ID separately from the resolved local media
path.

No config switch is required for this behavior. Prefer canonical bare source
IDs in new predictions. If basename or stem matching could select more than
one reference source or media file, evaluation fails explicitly. Use unique
canonical IDs or an explicit verified alias/manifest, and rename/disambiguate
colliding media files; directory prefixes are not used to guess between
colliding basenames.

Each topic/query is validated before scoring: every source in
`supporting_videos` must also appear in its declared `videos` collection. The
bundled MAGMaR reference violates this invariant for query IDs 7, 8, 10, and
11. QIDs 7/8 contain stale Canadian-election claims/sources mixed into the
Liberation-Day-tariffs reference. QIDs 10/11 use source attributions from an
incompatible older Alaska video pool for every Alaska claim. The drivers name
the affected query and missing IDs and stop; they do not silently create
unattainable Cite Recall judgments or shrink InfoF1's collection.

The checked-in MAGMaR configs can be used for scoped runs over valid query IDs.
Do not report a full-run aggregate as the official MAGMaR setting until QIDs
7/8 are cleaned and QIDs 10/11 are re-attested against the official pool (or
rebuilt from matching notes). The explicit `S0C0crjCBvM` alias above fixes a
verified spelling mismatch only; it does not resolve these cross-version data
errors.

## RAGTIME configs

RAGTIME has separate official configs because its reference and collection
settings use different precision evidence:

| Config | Setting | Precision evidence |
|--------|---------|--------------------|
| `ragtime_reference.json` | Reference | Grouped Q+A nugget proxies |
| `ragtime_collection.json` | Collection | Raw RAGTIME document text |
| `ragtime_api.json` | Reference | Legacy alias for `ragtime_reference.json` |

Run either InfoF1 or CiteF1 with the same setting config:

```bash
python infof1_ragtime.py --config configs/ragtime_reference.json
python citef1_ragtime.py --config configs/ragtime_reference.json

python infof1_ragtime.py --config configs/ragtime_collection.json
python citef1_ragtime.py --config configs/ragtime_collection.json
```

The converted reference preserves each top-level question as a grouped
nugget. In the official checked-in subset, the denominator is 543 OR groups,
not the 1,072 evaluable Q+A variants. Three malformed empty answer entries are
excluded from Q+A judging, while their document IDs remain in the gold
collection as unattributed sources. A group receives binary recall credit when
any accepted answer is supported. Sources remain attached to individual
answers so Cite Recall cannot attribute one answer through a document that
attests only another answer. For each answer and valid source, its citing
prediction-sentence occurrences are judged one at a time; separate report
sentences are never pooled to construct support.

Both configs explicitly select no auxiliary precision or recall claim context,
enable predicted-sentence decomposition, retain repeated claim occurrences,
and use independent citation evidence. The reference InfoF1 config uses paired
proxy evidence for precision. Both settings perform Info Recall over atomic
prediction claims in windows of at most 100 claims. Collection InfoF1 checks
complete raw documents as overlapping 6,000-character chunks with
500-character overlap. Cite Collection checks only the documents cited by each
predicted claim occurrence.

Alternative prompt profiles for these boundaries live under
[`prompts/ragtime/`](prompts/ragtime/); pass a directory with `--prompts` to
override the built-in prompts. Record the prompt text and its digest with any
result: prompt edits change judgments, so a filename alone is not sufficient
provenance.

For Info Collection, `collection_document_scope=gold` is the official policy:
the evidence set is the union of documents attesting the topic's reference
answers. `retrieved` instead uses the run-level document list retained during
conversion and should be labeled as a run-context faithfulness variant. The
scope flag does not affect CiteF1, which always follows occurrence-local
citations.

The official collection config sets `missing_gold_document_policy=error`, so a
lookup that lacks required gold evidence stops instead of silently shrinking
InfoF1's collection. It sets `missing_cited_document_policy=warn`, so missing
submitted citations remain visible in Cite verdict provenance and score
unsupported without aborting the run. The deprecated `missing_document_policy`
is accepted as a fallback for older configs. A reference answer with no
attesting source is different: it can still count for Info Recall, but it
cannot earn Cite Recall attribution and is not removed from the denominator.

Build or extend `data/ragtime/cited_docs.json` before collection evaluation:

```bash
python scripts/conversion/build_ragtime_docs_lookup.py \
    --reference data/ragtime/ragtime_reference.json \
    --preds_dir data/ragtime/predictions \
    --corpus /path/to/mlirtrans-docs-even-date.jsonl \
    --existing_lookup data/ragtime/cited_docs.json \
    --output data/ragtime/cited_docs.json
```

See [`data/ragtime/README.md`](../data/ragtime/README.md) for the canonical
nugget schema, conversion commands, document-scope distinction, joint citation
variant, and missing-source caveats.

## Microvent configs

Microvent prediction, query, reference, and media locations are intentionally
not hardcoded in the public configs. Supply the portable task inputs when
running either metric:

```bash
python infof1_multivent.py \
    --config configs/microvent_reference.json \
    --prediction /path/to/prediction.json \
    --reference /path/to/reference-claims-query.json \
    --queries /path/to/queries.jsonl

python citef1_multivent.py \
    --config configs/microvent_collection.json \
    --prediction /path/to/prediction.json \
    --reference /path/to/reference-claims-query.json \
    --queries /path/to/queries.jsonl \
    --video_dir /path/to/extracted/chunks
```

References can be topic-scoped or query-scoped. The drivers and selective
chunk-extraction utility first look for the mapped topic ID, then fall back to
the prediction query ID. When preparing only the required collection media,
run:

```bash
python scripts/microvent_needed_chunks.py \
    --reference /path/to/reference-claims-query.json \
    --queries /path/to/queries.jsonl \
    --prediction /path/to/prediction.json \
    --catalog /path/to/catalog.csv \
    --manifest_dir /path/to/manifests
```

The utility stops if a predicted query has no mapping/reference or if any gold
chunk is absent from the catalog. Missing submitted citations are reported but
may remain unavailable so the citation can score unsupported. CiteF1 retains
bare canonical chunk IDs in prediction and recall mappings, while a separate
collection map contains only the existing local `{chunk_id}.mp4` paths. Thus a
missing file appears in verdict provenance as `unavailable_sources`; it is not
silently removed or replaced by a filesystem path. The collection config makes
a single `video` pass through the generic hosted API; `all` is not used because
audio/AV collection selection is currently implemented only by the CLUE API
backend. That video pass uses the `visual_only` container policy and
`strict_visual` prompt described above, with its persistent audit cache at
`outputs/microvent/visual_only_cache`.

Both official configs decompose predicted sentences, preserve repeated claim
occurrences with `deduplicate_claims: none`, and use no auxiliary claim
context. Occurrence preservation is important for Cite Precision: identical
claim text in two sentences can carry different citations, and every
sentence-local claim/citation occurrence must remain eligible for judgment.
Exact and semantic deduplication remain available as explicit experimental
variants. For InfoF1, the configs verify precision against the full reference
text and recall in 100-claim windows. CiteF1 follows the citation/source
mappings instead, so the shared verification-strategy fields do not alter that
metric. Both drivers emit verdict and decomposition audit artifacts.

## Legacy local VLM model configs

This directory contains config files for running mirage. These config files specify settings for LLM and VLM inference and are formatted as follows:

```json
{
    "vlm_name": "model name",
    "llm_name": "model name",
    "fps": 1,  
    "cache_dir": "dir/to/cache", 
    "max_videos": 1, 
    "max_retries": 10, 
    "devices": -1
}
```

### specific config notes
- `vlm_name`  and `llm_name` are any model supported by huggingface and vLLM. 
- `fps` is the frames per second to sample from each video. In our paper, we use 1 fps, but this can be adjusted based on video length and available compute.
- `cache_dir` is the directory to cache downloaded models.
- `max_videos` is the number of videos that are supported in a (claim,videos) entailment judgment. In our paper we use 1, however, this can be increased to N. 
- `max_retries` is specifically tied to `max_videos`. We uniformly downsample the framerate of each video until they fit on device memory. If we cannot fit the videos on device memory after `max_retries` attempts, we treat this as not being supported (i.e. return False for that (claim,videos) judgment).
- `devices` is the number of GPUs to use for inference. You can provide any positive number or -1 for all available GPUs.


### Paper config
The experiments from the paper are run on an H200 node for the 1fps framerate for long (10min) videos. 
```json
{
    "vlm_name": "Qwen/Qwen2.5-7B-Instruct",
    "llm_name": "Qwen/Qwen2.5-VL-7B-Instruct",
    "fps": 1,  
    "cache_dir": "dir/to/cache", 
    "max_videos": 1,
    "devices": -1
}
```

### Config for inference on an L40 (46Gb Vram)
You can get results on a single L40 GPU using the following config (also in `vlm_config_minimal.json`)
```json
{
    "vlm_name": "Qwen/Qwen2.5-7B-Instruct",
    "llm_name": "Qwen/Qwen2.5-VL-7B-Instruct",
    "fps": 0.25,  
    "cache_dir": "dir/to/cache", 
    "max_videos": 1, 
    "max_retries": 10, 
    "devices": -1
}
```


### Selecting other VLMs 
