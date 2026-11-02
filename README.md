# MiRAGE: Multimodal Retrieval-Augmented Generation Evaluation

<div align="center">
<a href="https://arxiv.org/abs/2510.24870" target="_blank"><img src=https://img.shields.io/badge/arXiv-2510.24870-b5212f.svg?logo=arxiv></a>
<!-- <a href="" target="_blank"><img src=https://img.shields.io/badge/HuggingFace-Evaluate-FF6D00?logo=huggingface></a> -->
</div>

MiRAGE: Multimodal Retrieval-Augmented Generation Evaluation. 

## Contents
* [Features](#features)
* [Supported Datasets](#supported-datasets)
* [Installation](#installation)
* [Quick Start](#quick-start)
* [MiRAGE Usage](#mirage-usage)
  * [Generic Evaluation](#generic-evaluation)
  * [WikiVideo Evaluation](#wikivideo-evaluation)
  * [MAGMaR Shared Task Evaluation](#magmar-shared-task-evaluation)
  * [MultiVENT Evaluation (MicroVent / MultiVENT-mixed)](#multivent-evaluation-microvent--multivent-mixed)
  * [RAGTIME Evaluation](#ragtime-evaluation)
  * [Config Files](#config-files)
  * [Scorer Models](#scorer-models)
  * [Binary Judge Verdicts](#binary-judge-verdicts)
  * [Visual-Only Collection Evidence](#visual-only-collection-evidence)
* [Preprocessing Options](#preprocessing-options)
  * [Claim Decomposition](#claim-decomposition)
  * [Claim Decontextualization](#claim-decontextualization)
  * [Claim Deduplication](#claim-deduplication)
  * [Citation Evidence Modes](#citation-evidence-modes)
  * [Verification Strategies](#verification-strategies)
  * [Claim Context Modes](#claim-context-modes)
  * [Gist Mode](#gist-mode)
* [Citation](#citation)
* [Contact](#contact)


## Features
- Evaluating retrieval-augmented generation systems over any source type (text, video, audio, documents).
- Dataset-specific drivers for WikiVideo, MAGMaR, MicroVent, and RAGTIME, plus generic drivers for custom data.
- Multiple scorer backends: local vLLM models, remote API servers, CLUE NLI models.
- Claim decomposition and decontextualization for fine-grained evaluation.
- Claim deduplication (exact and semantic) for cleaner evaluation.
- Configurable verification strategies (full text, paired, windowed) with per-direction overrides.
- Configurable claim context with no auxiliary context as the safe default for both precision and recall.
- Per-modality evaluation breakdowns (audio, video, audiovisual) via configurable modality trees.
- Gist mode (`--max_claims`) for fast approximate scoring.
- Recall caching across evaluation scopes for efficient multi-pass evaluation.
- JSON config file support for reproducible evaluations.

## Supported Datasets

| Dataset | Domain | Eval Types | Drivers |
|---------|--------|------------|---------|
| **Generic** | Any RAG system | Reference | `infof1.py` / `citef1.py` |
| **[WikiVideo](https://github.com/alexmartin1722/wikivideo)** | Video RAG | Reference, Collection | `infof1_wikivideo.py` / `citef1_wikivideo.py` |
| **[MAGMaR](https://nlp.jhu.edu/magmar/)** (WikiVideo-25) | Video RAG | Reference, Collection | `infof1_magmar.py` / `citef1_magmar.py` |
| **[RAGTIME](https://trec-ragtime.github.io/)** | Text RAG | Reference, Collection | `infof1_ragtime.py` / `citef1_ragtime.py` |
| **MicroVent** | Multilingual event video RAG | Reference, Collection | `infof1_multivent.py` / `citef1_multivent.py` |
| **MultiVENT-mixed** | Multilingual event video RAG | Reference, Collection | `infof1_multivent.py` / `citef1_multivent.py` |

## Installation

```bash
# Basic install (API-based scoring — no GPU needed):
pip install -e .

# With video processing support:
pip install -e ".[video]"

# With local vLLM scorer (requires GPU):
pip install -e ".[vllm]"

# Everything:
pip install -e ".[all]"
```

<details><summary><b>From Scratch with Conda</b></summary>

```bash
conda create -n mirage python=3.12 -y 
conda activate mirage
pip install -e ".[all]"
```
</details>

## Quick Start

```python
from mirage.metrics.infof1 import f1_score

scores = f1_score(
    predicted_claims=[["The sky is blue.", "Grass is green."]],
    predicted_contexts=["The sky is blue. Grass is green."],
    reference_claims=[["The sky is blue.", "Water is wet."]],
    reference_contexts=["The sky is blue. Water is wet."],
    eval_type="reference",
    text_scorer="API",
    api_config={"api_base": "http://localhost:8000/v1", "api_model": "Qwen/Qwen2.5-7B-Instruct"},
)
print(scores)  # [{"precision": ..., "recall": ..., "f1": ...}]
```

Or from the command line:
```bash
python infof1.py \
    --prediction predictions.json \
    --reference reference.json \
    --model_name api \
    --api_base http://localhost:8000/v1 \
    --api_model Qwen/Qwen2.5-7B-Instruct
```

## MiRAGE Usage

### Generic Evaluation

The generic drivers (`infof1.py` and `citef1.py`) work with any source type — documents, videos, web pages, etc. They perform purely text-based reference evaluation using an LLM scorer.

<details><summary><b>Data Format</b></summary>

**Predictions** (JSON, keyed by instance ID):
```json
{
  "<id>": {
    "prediction": "Generated text ...",
    "claims": [["claim 1a", "claim 1b"], ["claim 2a"]]
  }
}
```
For CiteF1, predictions also need `sentences` and `citations`:
```json
{
  "<id>": {
    "prediction": "Generated text ...",
    "sentences": ["Sentence 1.", "Sentence 2."],
    "claims": [["claim 1a", "claim 1b"], ["claim 2a"]],
    "citations": [["source_id_1"], ["source_id_2"]]
  }
}
```

**References** (JSON, keyed by instance ID):

For InfoF1, references can use a simple claim list:
```json
{
  "<id>": {
    "article": "Reference text ...",
    "claims": ["ref claim 1", "ref claim 2"]
  }
}
```

For CiteF1 with citation checking, map claims to their sources:
```json
{
  "<id>": {
    "article": "Reference text ...",
    "claims": {
      "ref claim 1": {"sources": ["source_id_1"]},
      "ref claim 2": {"sources": ["source_id_2", "source_id_3"]}
    }
  }
}
```

</details>

<details><summary><b>Running</b></summary>

```bash
python infof1.py \
    --prediction path/to/predictions.json \
    --reference path/to/reference.json \
    --output_dir outputs \
    --model_name qwen_7b
```

```bash
python citef1.py \
    --prediction path/to/predictions.json \
    --reference path/to/reference.json \
    --output_dir outputs \
    --model_name qwen_7b
```

</details>

### WikiVideo Evaluation

See the [WikiVideo data guide](data/wikivideo/README.md) for the directory
layout, the three human judgment types and how they differ, and the visual-only
collection policy.

<details><summary><b>Data Prep</b></summary>

When evaluating VideoRAG, you will need the following data:

- predictions, 
- references, 
- video directory, containing all the videos possible to use in RAG (for collection eval only),

#### WikiVideo Data 
We provide everything needed to evaluate WikiVideo RAG systems in `data/wikivideo`
- Human judgments for grounding `data/wikivideo/human_judgments/grounding_judgments`
- Human preference judgments (EQJs in the paper) `data/wikivideo/human_preference`
- Metric preference judgments (ICJs in the paper) `data/wikivideo/metric_preference`
- Model predictions for various systems in `data/wikivideo/model_preds/`
- Eval subset from WikiVideo used in the human eval and paper `data/wikivideo/human_eval_subset.json`

For any collection evaluation, you'll need to download the videos used in WikiVideo, which can be found on [huggingface](https://huggingface.co/datasets/hltcoe/wikivideo).

#### Custom data
To run our code as is, you'll need to format your data and system predictions in the following formats:

- **System Predictions**: A JSON file where each entry's key is the topic ID and the values associated with that ID are
  - `prediction`: The generated text from the RAG system. We recommend stripping the citations from this so it is pure text. 
  - `sentences`: The sentence tokenized version of the prediction.
  - `claims`: A list where each index corresponds to a sentence and at each index is the subclaims for that sentence
  - `citations`: A list where each index corresponds to a sentence and at each index contains that sentence's source identifiers. Prefer the stable video IDs used by `supporting_videos`; filename and path forms are accepted for compatibility.
    
    Example:
    ```json
    {
      "Topic_ID" : {
        "prediction": "Generated text here...",
        "sentences": ["Generated sentence 1.", "Generated sentence 2."],
        "claims": [["Subclaim 1 for sentence 1.", "Subclaim 2 for sentence 1."], ["Subclaim 1 for sentence 2."]],
        "citations": [["video_id_1", "video_id_2"], ["video_id_3"]]
      }
    }
    ```

- **References**: A JSON file where each entry's key is the topic ID and the values associated with that ID are 
  - `article`: The ground truth text for the topic written by a human. 
  - `claims_to_supporting_videos`: a mapping between the claims of the reference and the videos that support those claims. This is a dictionary formatted s.t. each key is a claim and the values are (1) supporting videos and (2) the modalities from the videos that support the claim.
  
    Example:
    ```json
    {
      "Topic_ID" : {
        "article": "Ground truth article text here...",
        "claims_to_supporting_videos": {
          "Claim 1": {
            "supporting_videos": ["video_id", "video_id"],
            "videos_modalities": {
              "video_id": ["video", "audio"],
              "video_id": ["video"]
            }
          },
          "Claim 2": {
            "supporting_videos": ["video_id"],
            "videos_modalities": {
              "video_id": ["video", "audio", "ocr"]
            }
          }
        }
    }
    ```

#### Source IDs and collection media paths

WikiVideo citations are matched by canonical dataset source ID, not by literal
filesystem path. For example, if a reference names source `abc123`, the
prediction forms `abc123`, `abc123.mp4`, `videos/abc123.mp4`, an absolute path
ending in `abc123.mp4`, and an equivalent `file://` URI all identify the same
source. Windows path separators are accepted as well. Repeated aliases in one
sentence are canonicalized and deduplicated while preserving first-citation
order.

Known media suffixes are `.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`, and `.avi`
(case-insensitive); exactly one such suffix is removed for ID matching.
Arbitrary suffixes and MAGMaR occurrence-like endings such as `_0` are not
guessed away. Recognized YouTube watch and short URLs are matched by their `v`
video ID, including the legacy `watch?v=...` values in the WikiVideo reference.
An unknown submitted ID is retained and appears as unavailable in CiteF1
provenance; it does not abort the entire run. Ambiguity between known IDs is a
separate error because choosing either source would change the attribution.

Reference CiteF1 uses only the canonical IDs. In collection evaluation,
`--video_dir` is a separate media-loading concern: after citation matching, the
driver resolves each canonical ID to a unique media file below that directory
and passes that filesystem path to the video judge. Thus a path recorded on the
machine that produced a submission does not need to exist on the evaluation
machine. Verdict provenance keeps the canonical citation ID and the resolved
evaluator-local media path as separate fields.

#### Visual-only collection evidence

The official WikiVideo and Microvent Collection configs use
`video_stream_policy: visual_only` and
`video_verification_policy: strict_visual`. Before either Info or Cite
collection judgment, MiRAGE uses `ffmpeg` and `ffprobe` to build and validate a
content-addressed MP4 with one video stream and no audio, subtitle, data,
attachment, metadata, or hidden H.264/HEVC caption SEI payloads. Unsupported
codecs or preparation/probe failures stop the run; the original container is
never substituted. Install both command-line tools on the execution node.

Derived media and `*.provenance.json` sidecars persist under
`outputs/<task>/visual_only_cache`. Verdict traces link to the sidecar and
record the source/output hashes. The strict prompt treats only sampled visible
frames and rendered on-screen text as evidence and requires every material
claim element. Audio, hidden captions, filenames, metadata, outside knowledge,
and plausibility cannot establish support. These settings remain optional;
the CLI compatibility defaults are `container` and `default`. See
[`configs/README.md`](configs/README.md#video-collection-evidence-policies) for
the exact guarantees, cache provenance, and AV limitation.

For WikiVideo InfoF1 collection precision, the authoritative gold collection
is the ordered set of keys in the topic's `videos` object. Its values are video
metadata, not paths. The `supporting_videos` mappings determine claim support
for reference/Cite evaluation but are not an exhaustive replacement for that
gold collection. Every gold collection ID must resolve under `--video_dir`;
missing media stops the run instead of silently shrinking the evidence set.

Use bare canonical IDs in new predictions when possible. If two reference
sources or two files under `--video_dir` would have the same basename/stem
alias, a shortened citation is ambiguous and evaluation stops with an error;
use unique canonical IDs or an explicit verified alias/manifest, and
rename/disambiguate colliding media files. Directory prefixes are not used to
guess between colliding basenames.

</details>

<details><summary><b>Evaluation</b></summary>

WikiVideo evaluation uses the dataset-specific drivers `infof1_wikivideo.py` and `citef1_wikivideo.py`, which support both reference and collection evaluation modes.

#### InfoF1:
```bash
python infof1_wikivideo.py \
    --eval_type [reference|collection] \
    --prediction [path_to_system_prediction] \
    --reference [path_to_human_eval_json] \
    --video_dir [path_to_videos] \
    --output_dir [path_to_output_directory] \
    --model_name [qwen_7b|qwen_72b|api|clue|clue_api]
```
```bash
python infof1_wikivideo.py \
    --eval_type reference \
    --prediction data/wikivideo/model_preds/qwen_72b_cag_relevant_citations.json \
    --reference data/wikivideo/human_eval_subset.json \
    --output_dir outputs/wikivideo \
    --model_name qwen_7b
```
#### CiteF1:
```bash
python citef1_wikivideo.py \
    --eval_type [reference|collection] \
    --prediction [path_to_system_prediction] \
    --reference [path_to_human_eval_json] \
    --video_dir [path_to_videos] \
    --output_dir [path_to_output_directory] \
    --model_name [qwen_7b|qwen_72b|api|clue|clue_api]
```
```bash
python citef1_wikivideo.py \
    --eval_type reference \
    --prediction data/wikivideo/model_preds/qwen_72b_cag_relevant_citations.json \
    --reference data/wikivideo/human_eval_subset.json \
    --output_dir outputs/wikivideo \
    --model_name qwen_7b
```

You can also run with a config file instead of specifying all arguments on the command line:
```bash
python infof1_wikivideo.py --config configs/wikivideo_reference.json
```

</details>

### MAGMaR Shared Task Evaluation

See the [MAGMaR data guide](data/MAGMaR26/README.md) for the directory layout,
which of the two reference files to use, the citation-identifier pitfall that
silently produces zero scores, and the report-preference judgments.

<details><summary><b>Data Prep</b></summary>

MAGMaR uses the WikiVideo-25 dataset for query-driven evaluation over multi-video topics. The reference data is keyed by `query_id`, with each query mapping to a topic's annotated claims and supporting videos.

#### Building the Reference
If you have access to the raw MAGMaR notes (per-topic JSONs mapping `video_id -> [claims]`), you can build the reference file using the provided script:

```bash
python scripts/conversion/build_magmar_reference.py \
    --notes_dir /path/to/magmar/notes \
    --queries data/MAGMaR26/MAGMaR2026_queries.jsonl \
    --video_mapping data/MAGMaR26/topic_video_mapping.json \
    --source_id_aliases data/MAGMaR26/source_id_aliases.json \
    --output data/MAGMaR26/magmar_reference.json
```

#### Data Format
The MAGMaR reference follows the same schema as WikiVideo but is keyed by `query_id` instead of topic name. Each entry also includes the query metadata (`query`, `title`, `query_type`, `persona_title`).

System predictions should follow the same format as WikiVideo, keyed by `query_id`:
```json
{
  "1": {
    "prediction": "Generated text here...",
    "sentences": ["Sentence 1.", "Sentence 2."],
    "claims": [["Claim 1a.", "Claim 1b."], ["Claim 2a."]],
    "citations": [["video_id_1"], ["video_id_2"]]
  }
}
```

MAGMaR uses the same canonical source-ID policy as WikiVideo. Keep the video
IDs from `supporting_videos` in prediction citations. Legacy filename,
relative-path, absolute-path, `file://`, and Windows-path forms are normalized
to those IDs when unambiguous; collection evaluation resolves the canonical ID
against `--video_dir` only when loading media. Ambiguous basename/stem aliases
raise an error instead of being guessed.

The drivers also require every source named by `supporting_videos` to belong to
that query's declared `videos` collection. The bundled MAGMaR reference
currently fails this invariant for query IDs 7, 8, 10, and 11:

- QIDs 7 and 8 contain stale Canadian-election claims/sources mixed into the
  Liberation-Day-tariffs reference.
- QIDs 10 and 11 contain Alaska claims whose source attributions all come from
  an incompatible older Alaska video pool, not the declared official pool.

The full MAGMaR drivers therefore stop with the affected query and missing
source IDs. This is intentional: otherwise Cite Recall would be structurally
impossible and collection InfoF1 would use a different source universe.
Scoped evaluation of valid query IDs works, but the bundled full MAGMaR configs
must not be described as official aggregate settings until QIDs 7/8 are cleaned
and QIDs 10/11 are re-attested against the official video pool (or regenerated
from matching notes).

The checked-in MAGMaR configs declare the verified legacy identifier correction
explicitly:

```json
"source_id_aliases": {
  "S0C0crjCBvM": "S0C0crjCBvM3"
}
```

Alias keys are submitted/local identifiers and values are canonical reference
IDs. This maps the actual media/workshop form to the pool/reference form. It
does not enable fuzzy matching: identifiers such as `S0C0crjCBvM3_0` remain
distinct unless separately declared. This verified spelling alias does not
repair the unrelated cross-version reference problems above.

</details>

<details><summary><b>Evaluation</b></summary>

MAGMaR evaluation uses the dataset-specific drivers `infof1_magmar.py` and `citef1_magmar.py`:

#### InfoF1:
```bash
python infof1_magmar.py \
    --eval_type reference \
    --prediction /path/to/magmar_predictions.json \
    --reference data/MAGMaR26/magmar_reference.json \
    --output_dir outputs/magmar \
    --model_name qwen_7b
```

#### CiteF1:
```bash
python citef1_magmar.py \
    --eval_type reference \
    --prediction /path/to/magmar_predictions.json \
    --reference data/MAGMaR26/magmar_reference.json \
    --output_dir outputs/magmar \
    --model_name qwen_7b
```

Or with config files:
```bash
python infof1_magmar.py --config configs/magmar_reference.json
python citef1_magmar.py --config configs/magmar_reference.json
```

</details>

### RAGTIME Evaluation

<details><summary><b>Data Prep</b></summary>

[RAGTIME](https://trec-ragtime.github.io/) is a text RAG benchmark with
grouped question-and-answer nuggets and document citations. The official 2025
judged subset has 543 top-level OR nugget groups across 34 odd-numbered topics;
the 1,072 evaluable Q+A variants are alternatives within those groups, not
separate denominator items. Three additional empty answer entries are excluded
from judging while their document provenance remains in the gold collection.
See the [official RAGTIME task guide](data/ragtime/README.md) for the canonical
schema and detailed evidence policy.

```bash
# Convert one run and the official judged topic subset:
python scripts/conversion/convert_ragtime.py \
    --nuggets_dir /path/to/nuggets/ \
    --run /path/to/run_file.jsonl \
    --topics /path/to/topics.jsonl \
    --topic_selection odd \
    --output_dir data/ragtime

# Batch convert runs. Add --scores_dir to keep only runs with score files:
python scripts/conversion/convert_ragtime_batch.py \
    --nuggets_dir /path/to/nuggets/ \
    --runs_dir /path/to/runs/ \
    --scores_dir /path/to/human-scores/ \
    --topic_selection odd \
    --output_dir data/ragtime
```

Reference evaluation uses the grouped Q+A nuggets. Collection evaluation uses
raw documents and requires a complete compact lookup:

```bash
python scripts/conversion/build_ragtime_docs_lookup.py \
    --reference data/ragtime/ragtime_reference.json \
    --preds_dir data/ragtime/predictions \
    --corpus /path/to/mlirtrans-docs-even-date.jsonl \
    --existing_lookup data/ragtime/cited_docs.json \
    --output data/ragtime/cited_docs.json
```

</details>

<details><summary><b>Evaluation</b></summary>

The official configs use no auxiliary claim context in either direction,
decompose predicted sentences, preserve repeated claim occurrences, split
complete documents into overlapping bounded chunks, and use independent
multi-citation evidence by default.

| Metric | Reference precision | Collection precision | Recall in both settings |
|--------|---------------------|----------------------|-------------------------|
| InfoF1 | Q+A nugget proxies | Gold nugget-attesting documents | OR over accepted answers for each grouped nugget |
| CiteF1 | Q+A proxies attested by the occurrence's cited sources | Raw text of the occurrence's cited documents | The same Q+A variant must be attested in a sentence citing one of that variant's sources |

```bash
# Reference setting:
python infof1_ragtime.py --config configs/ragtime_reference.json
python citef1_ragtime.py --config configs/ragtime_reference.json

# Collection setting (build cited_docs.json first):
python infof1_ragtime.py --config configs/ragtime_collection.json
python citef1_ragtime.py --config configs/ragtime_collection.json
```

For Info Collection, `collection_document_scope=gold` is the official setting;
`retrieved` is an optional run-context faithfulness variant. Cite Collection
always uses the documents cited by each claim occurrence. Missing raw document
text for a gold Info collection source is an error; missing submitted
citations warn, remain visible as unavailable, and score unsupported.
Reference answers without a valid source remain in the denominator and cannot
earn Cite Recall credit.

`configs/ragtime_api.json` remains as a legacy alias for
`configs/ragtime_reference.json`.

</details>

### MultiVENT Evaluation (MicroVent / MultiVENT-mixed)

<details><summary><b>Data Prep</b></summary>

The MultiVENT reference data is a four-stage claim pipeline
(`video` -> `event` -> `persona` -> `query`) over multilingual event video.
MiRAGE evaluates against the **query** stage, `reference-claims-query.json`,
which holds the facts that answer one persona's specific query. Two partitions
ship with that schema:

| Partition | Topics | Queries | Gold chunks | Second axis |
|-----------|--------|---------|-------------|-------------|
| `microvent` | 24 | 32 | 200 | 1-2 **personas** per topic |
| `multivent-mixed` | 130 | 222 | 717 | 1-2 **queries** per topic (`biased` / `unbiased`) |

`multivent-mixed` is the partition of MultiVENT-raw that carries a manifest;
its query IDs are `multivent-raw-query-N`.

Claim sets are keyed by `meta.query_id`, so a topic evaluated under several
personas or queries contributes one claim set per pair. `mirage/../microvent.py`
keys the loaded reference by query ID for exactly this reason; predictions are
keyed by the same IDs, and every citation is a bare `chunk_id`.

Wire a partition up as `data/multivent/<partition>/` with three links:

```bash
mkdir -p data/multivent/microvent
ln -s /path/to/multivent-raw/data/microvent   data/multivent/microvent/annotations
ln -s /path/to/predictions/microvent          data/multivent/microvent/predictions
ln -s /path/to/datasets/microvent/videos      data/multivent/microvent/videos
```

**Query-stage negative assertions carry no evidence** (101 in `microvent`, 184
in `multivent-mixed`: "No information is available about ...") and are dropped
from the recall denominator, since no source can attest them. Recall is
therefore computed over the evidence-bearing gold claims only.

**Per-modality breakdowns are only meaningful on `multivent-mixed`.** A claim's
evidence maps each chunk to modality labels (`audio-speech`, `audio-non-speech`,
`video-text`, `video-non-text`), but the label lists are frequently empty. In
`multivent-mixed` essentially every evidenced query-stage claim carries labels
(8,124 of 8,126); in `microvent` only 587 of 2,542 do (23%), and some queries
have none at all, which reports `ref_claims: 0` for every modality bucket. The
headline `--modality all` scores are unaffected; treat the `microvent`
per-modality recall as covering a small, non-random subset.

Reference evaluation needs no media. Collection evaluation scores claims
against the topic's chunks, which ship as `{chunk_id}.mp4` inside
`videos/shard_*.tar`. Extract only the chunks an eval touches:

```bash
# Emit one shard_NNNNNN.members list per shard holding a needed chunk.
python scripts/microvent_needed_chunks.py \
    --reference data/multivent/microvent/annotations/reference-claims-query.json \
    --queries   data/multivent/microvent/annotations/queries.jsonl \
    --prediction data/multivent/microvent/predictions/*.json \
    --catalog   data/multivent/microvent/videos/catalog.csv \
    --manifest_dir $TMPDIR/manifests

# Then untar selectively (see .scripts_internal/extract_multivent_chunks.sbatch
# for the array-job form):
tar -xf videos/shard_000000.tar -C $VIDEO_DIR --occurrence=1 \
    -T $TMPDIR/manifests/shard_000000.members
```

A gold chunk that does not resolve through the catalog is **fatal** -- silently
dropping it would change the collection being evaluated. A missing *submitted*
citation only warns, stays visible as unavailable, and scores unsupported.

</details>

<details><summary><b>Evaluation</b></summary>

The configs mirror the RAGTIME/WikiVideo settings: no auxiliary claim context in
either direction, decomposed predicted sentences, no deduplication, independent
multi-citation evidence, and `visual_only` / `strict_visual` collection media.

| Metric | Reference precision | Collection precision | Recall in both settings |
|--------|---------------------|----------------------|-------------------------|
| InfoF1 | Gold query-stage claims | The topic's gold video chunks | Gold claims attested in the prediction |
| CiteF1 | Gold claims attested by the occurrence's cited chunks | The video of the occurrence's cited chunk | Gold claims attested in a sentence citing one of their evidence chunks |

Predictions ship as raw sentences with no `claims` field, so decomposition is
required. Build it once per partition and pin it, so both metrics, both
`eval_type` settings, and both judges score byte-identical claims:

```bash
python scripts/build_decomposition_cache.py \
    --predictions-dir data/multivent/microvent/predictions \
    --output outputs/multivent/microvent/decomposition_cache.json \
    --api-base http://<judge-host>:<port>/v1 --max-tokens 2048
```

```bash
# Reference setting:
python infof1_multivent.py --config configs/microvent_reference.json \
    --prediction data/multivent/microvent/predictions/cag.json \
    --api_base http://<judge-host>:<port>/v1
python citef1_multivent.py --config configs/microvent_reference.json ...

# Collection setting (extract the chunks first):
python infof1_multivent.py --config configs/microvent_collection.json ...

# Same settings with the CLUE judge:
python infof1_multivent.py --config configs/microvent_reference_clue.json \
    --api_base http://<clue-host>:<port>
```

Both partitions use the same pair of drivers; only the config differs
(`multivent_mixed_*` for `multivent-mixed`). The eight shipped configs are
`{microvent,multivent_mixed}_{reference,collection}{,_clue}.json`.

The two collection configs differ in one place by necessity. Both prepare the
same `visual_only` media, so each judge sees byte-identical video, but CLUE has
no prompt interface and so cannot consume the `strict_visual` evidence prompt --
`microvent_collection_clue.json` therefore sets
`video_verification_policy: default`, exactly as
`configs/wikivideo_collection_clue.json` does. A CLUE config left on
`strict_visual` stops with an error rather than silently downgrading.

Serving note: the 65,536-token encoder budget these video configs need does not
fit a 27B model on one 80 GB card. Serve with `TP=2` there, or use an
80 GB-plus card; `TP=1` at that budget OOMs during KV-cache profiling.

</details>

### Config Files

All drivers support `--config` to load settings from a JSON file. CLI arguments override config values. See `configs/` for examples.
The bundled evaluation configs explicitly set both `precision_claim_context`
and `recall_claim_context` to `none`; this makes the evidence boundary visible
and keeps results reproducible if library defaults change later. See
[`configs/README.md`](configs/README.md) for precedence, alternatives, and
context-leakage cautions.

Because direction-specific settings take precedence over the shared setting,
`--claim_context full` alone does not override those pinned config values. To
change both directions for a config-backed run, pass both
`--precision_claim_context full --recall_claim_context full`, or edit/remove
the two direction-specific keys in a copy of the config.

The test suite under `tests/` covers the metric calculations, decomposition, deduplication, judge verdicts, and every context, verification, citation aggregation, and verdict branch. Run it with `python -m pytest tests/ -q`.

| Config | Description |
|--------|-------------|
| `configs/wikivideo_reference.json` | WikiVideo reference evaluation |
| `configs/wikivideo_collection.json` | WikiVideo collection evaluation |
| `configs/wikivideo_api.json` | WikiVideo with remote API scorer |
| `configs/magmar_reference.json` | MAGMaR reference evaluation |
| `configs/magmar_collection.json` | MAGMaR collection evaluation |
| `configs/magmar_api.json` | MAGMaR with remote API scorer |
| `configs/microvent_reference.json` | MicroVent reference evaluation |
| `configs/microvent_collection.json` | MicroVent collection evaluation |
| `configs/microvent_reference_clue.json` | MicroVent reference evaluation, CLUE judge |
| `configs/microvent_collection_clue.json` | MicroVent collection evaluation, CLUE judge |
| `configs/multivent_mixed_reference.json` | MultiVENT-mixed reference evaluation |
| `configs/multivent_mixed_collection.json` | MultiVENT-mixed collection evaluation |
| `configs/multivent_mixed_reference_clue.json` | MultiVENT-mixed reference evaluation, CLUE judge |
| `configs/multivent_mixed_collection_clue.json` | MultiVENT-mixed collection evaluation, CLUE judge |
| `configs/ragtime_reference.json` | Official RAGTIME grouped-nugget reference evaluation |
| `configs/ragtime_collection.json` | Official RAGTIME raw-document collection evaluation |
| `configs/ragtime_api.json` | Legacy alias for `ragtime_reference.json` |

### Scorer Models

MiRAGE supports multiple scorer backends via `--model_name`:

| Model Name | Text Verifier | Video Verifier | Notes |
|------------|--------------|----------------|-------|
| `qwen_7b` | Qwen2.5-7B-Instruct | Qwen2.5-VL-7B-Instruct | Default. Good balance of speed and accuracy. |
| `qwen_72b` | Qwen2.5-72B-Instruct | Qwen2.5-VL-72B-Instruct | Higher accuracy, requires more compute. |
| `qwen_3_5` | Qwen3.5-9B | Qwen3.5-9B | Unified text+video scorer. |
| `qwen3_omni` | API (Qwen3-Omni) | API (Qwen3-Omni) | Unified omni scorer with audio support. |
| `clue` | CLUE | CLUE | Local CLUE NLI model. Requires `--model_path` and `--lora_path`. Supports no-context verification; see [Claim Context Modes](#claim-context-modes). |
| `clue_api` | CLUE_API | CLUE_API | Remote CLUE server. Requires `--api_base`. Supports no-context verification; see [Claim Context Modes](#claim-context-modes). |
| `api` | API | API | Remote OpenAI-compatible server. Requires `--api_base` and `--api_model`. |

### Binary Judge Verdicts

InfoF1 and CiteF1 currently consume binary support decisions. Use
`--verdict_method` to select how a judge produces each decision:

| Setting | Behavior |
|---------|----------|
| `auto` (CLI default) | Resolve to CLUE's `native` probability for `clue`/`clue_api`, and to `generated_token` for prompt-based scorers. |
| `generated_token` | Generate one lowercase `yes` or `no` token and parse it as an exact, anchored answer. Malformed output is retried up to `--verdict_max_retries` times (default: 2), then the run fails. |
| `logits` | Compare the first-token scores for `yes` and `no`, normalize those two scores into `probability_yes`, and use the larger score as the binary decision. |

`logits` is a vLLM-only mode. `--verdict_logits_mode` controls its deterministic
extraction path:

| Setting | Behavior |
|---------|----------|
| `forced_pair` (default) | Make two requests, separately force exact lowercase `yes` and `no`, and compare their raw logprobs. |
| `top_logprobs` | Allow only the exact `yes`/`no` token IDs for generation, then make one temperature-0, one-token request with thinking disabled and `top_logprobs=20`; compare the labels' raw full-vocabulary logprobs. |

#### Logprob ties

With bf16 logits the `yes` and `no` logprobs can come back *exactly* equal, so
there is no larger score to pick. `--verdict_tie_policy` decides what happens:

| Setting | Behavior |
|---------|----------|
| `error` (default) | Fail the run. A tie is genuinely undecidable, so it is surfaced rather than guessed. |
| `conservative_negative` | Resolve to unsupported, record `tie_resolution: "conservative_negative"` and `probability_yes: 0.5` on the decision, and continue. |

A recorded tie can never be `supported=True`, and the resolution is written into
the verdict record so tie-affected judgments stay auditable after the fact.

Ties are not merely theoretical: they were measured at roughly 0.5% of decisions
on one sweep. Note also that batch composition can change these logprobs by
around ±0.125 nats unless the server is started with `VLLM_BATCH_INVARIANT=1`
and a deterministic attention backend.

Neither path samples stochastically. Leading-space tokens, uppercase aliases,
missing labels, duplicates, invalid values, and ties fail closed. The emitted
token must itself be exact lowercase `yes` or `no`, and its position logprob
must match the corresponding candidate. A remote `api` scorer must point to a
compatible vLLM server. Both logits modes discover the two token IDs from the
server's `/tokenize` endpoint. If an OpenAI-compatible proxy does not expose
that route, set
`verdict_token_ids` to an object containing exactly the integer `yes` and `no`
IDs from the endpoint's exact tokenizer:

```json
{
  "verdict_method": "logits",
  "verdict_logits_mode": "forced_pair",
  "verdict_token_ids": {"yes": 9405, "no": 2083}
}
```

Those IDs are the verified lowercase-label IDs for the Qwen3.5-27B tokenizer;
they must not be copied to a server using a different model or tokenizer. The
equivalent CLI form is
`--verdict_token_ids '{"yes": 9405, "no": 2083}'`. Explicit IDs bypass only
token discovery: `forced_pair` still sends separate forced `yes` and `no`
requests, while `top_logprobs` sends the two IDs together as the generation
allowlist. The latter still requires raw full-vocabulary candidates: the
allowlist constrains the emitted label, not the candidate logprobs being
compared. If a local model, API endpoint, tokenizer, or server configuration
cannot provide the selected capability, evaluation stops with an error; it
does not silently omit the allowlist or fall back to another extraction path
or token generation.

CLUE has its own calibrated confidence-token output, exposed as the resolved
`native` method. It is selected with `--verdict_method auto`; prompt-token and
vLLM-logit methods are not substitutes for CLUE's native scorer.

All three resolved paths are binary-normalized before the metric sees them.
Generated text, native probability, or yes/no logprobs are retained only as
judgment provenance; the current metric formulas still average Boolean support
decisions. With `--dump_claim_verdicts`, that provenance includes the resolved
method, `logits_mode`, and available raw token, probability/logprob, and attempt
metadata. Output filenames always include the resolved verdict method, logits
extraction mode, and retry setting, so runs using different judge behavior
cannot overwrite one another. When explicit IDs are configured, filenames add
a compact tag such as
`verdict_token_ids-yes9405-no2083` rather than embedding the JSON object.

The active RAGTIME, Microvent, and WikiVideo configs deliberately keep the
stable generated-token verdict setting. They also record the one-pass logits
path validated for the hosted Qwen3.5-27B endpoint; that field is dormant until
`verdict_method` is changed to `logits`:

```json
{
  "verdict_method": "generated_token",
  "verdict_max_retries": 2,
  "verdict_logits_mode": "top_logprobs",
  "stream": false
}
```

The library default remains `forced_pair` for compatibility with other vLLM
deployments. On the configured hosted endpoint, a singleton forced-token
request was not reliable, while the fail-closed `top_logprobs` path completed
the RAGTIME, Microvent, and WikiVideo live probes without a malformed verdict.

To audit logits without changing an official config, override it explicitly:

```bash
python infof1_ragtime.py \
    --config configs/ragtime_reference.json \
    --verdict_method logits \
    --verdict_logits_mode top_logprobs
```

### Hosting Scorer Servers

For remote evaluation (no local GPU needed on the eval machine), you can host scorer models on a GPU node and connect to them from the eval drivers.

<details><summary><b>vLLM Server (LLM / VLM)</b></summary>

Host any HuggingFace model as an OpenAI-compatible API using [vLLM](https://github.com/vllm-project/vllm):

```bash
# Text-only LLM for reference evaluation:
MODEL=Qwen/Qwen2.5-7B-Instruct PORT=8000 bash scripts/servers/serve_vllm.sh

# Vision-Language Model for collection evaluation:
MODEL=Qwen/Qwen2.5-VL-7B-Instruct PORT=8001 bash scripts/servers/serve_vllm.sh

# Larger model with tensor parallelism across 4 GPUs:
MODEL=Qwen/Qwen2.5-72B-Instruct PORT=8000 TP=4 bash scripts/servers/serve_vllm.sh
```

If using SLURM:
```bash
sbatch scripts/servers/serve_vllm.sh
```

Once the server is ready, run evaluation against it:
```bash
python infof1_wikivideo.py \
    --model_name api \
    --api_base http://<hostname>:8000/v1 \
    --api_model Qwen/Qwen2.5-7B-Instruct \
    --prediction data/wikivideo/model_preds/qwen_72b_cag_relevant_citations.json \
    --reference data/wikivideo/human_eval_subset.json \
    --output_dir outputs/wikivideo
```

</details>

<details><summary><b>CLUE Server (NLI Scorer)</b></summary>

CLUE (Calibrated Latent Uncertainty Estimation) is an NLI-based scorer that uses Qwen2.5-Omni with a LoRA adapter. It supports text, audio, and video modalities.

Prerequisites:
- The CLUE repository
- Qwen2.5-Omni base model weights
- CLUE LoRA adapter weights

```bash
# Set paths to your CLUE installation:
export CLUE_PATH=/path/to/CLUE
export CLUE_MODEL_PATH=/path/to/CLUE/model
export CLUE_LORA_PATH=/path/to/CLUE/lora

# Start the server:
bash scripts/servers/serve_clue.sh

# Or submit via SLURM:
sbatch scripts/servers/serve_clue.sh
```

Once the server is ready, run evaluation against it:
```bash
python infof1_wikivideo.py \
    --model_name clue_api \
    --api_base http://<hostname>:8092 \
    --eval_type collection \
    --prediction data/wikivideo/model_preds/qwen_72b_cag_relevant_citations.json \
    --reference data/wikivideo/human_eval_subset.json \
    --video_dir /path/to/videos \
    --output_dir outputs/wikivideo
```

The CLUE server exposes:
- `POST /score` — score claims against contexts (text, audio, video, or audiovisual)
- `GET /health` — check server status

Environment variables for tuning:
| Variable | Default | Description |
|----------|---------|-------------|
| `CLUE_CACHE_DIR` | `/tmp/clue_cache` | Directory for caching decoded media files |
| `CLUE_KV_CACHE_ENABLED` | `0` | Set to `1` to enable KV-prefix caching (faster batch scoring) |
| `CLUE_KV_CACHE_MAX` | `4` | Max entries in the KV-prefix cache |

</details>

## Preprocessing Options

### Claim Decomposition

Break compound sentences into atomic claims before scoring:

```bash
python infof1_multivent.py --decompose_claims --prediction predictions.json ...
```

This calls an LLM (via `--api_base` / `--api_model`) to split multi-fact sentences into individual claims. Control concurrency with `--decomp_concurrency` (default: 32) and max tokens with `--decomp_max_tokens` (default: 1024).

Set `--decomp_max_tokens 2048` for long inputs. At 1024, long sentences (for
example RAGTIME's ticker-table rows) hit `finish_reason=length` and surface as
parse failures rather than as a clear truncation error. The shipped dataset
configs use 2048.

A sentence is treated as already decomposed unless it carries exactly one claim
identical to the sentence text, so predictions that ship per-sentence `claims`
are passed through untouched.

#### Frozen decomposition artifacts

Decomposition is not perfectly stable even at temperature 0, so CiteF1 and
InfoF1 — and the `reference` and `collection` settings of each — would otherwise
score slightly different claims, confounding any comparison between them. Build
the claims once and have every run consume them:

```bash
python scripts/build_decomposition_cache.py \
    --predictions-dir data/ragtime/predictions \
    --output prediction_decomposition_cache.json \
    --api-base http://<judge-host>:<port>/v1 \
    --max-tokens 2048 --concurrency 16 --resume
```

Then point the config at it:

```json
{
  "decomposition_cache": "prediction_decomposition_cache.json",
  "allow_uncached_decompositions": false
}
```

The artifact is keyed by the SHA-256 of the exact sentence text and records the
decomposition prompt hash, so a changed prompt invalidates it rather than
silently mixing claim sets. With `allow_uncached_decompositions: false` a cache
miss aborts the run instead of quietly falling back to a live call. Identity
fallbacks are never cached: a truncated or unparseable response fails the build
rather than becoming "the sentence itself".

This is also what lets two different judges score *byte-identical* claims, which
is the only way a judge comparison measures the judge rather than decomposition
drift.

#### Custom prompts

`--prompts <dir>` overrides the built-in prompt for any role, reading
`<role>.system.txt` / `<role>.user.txt` (see `configs/prompts/` for worked
examples). Overrides are validated against the sentinels the template must
contain, so a prompt that drops a required field is rejected at load time
instead of silently degrading every verdict.

Predictions that already include a `claims` field per sentence are left as-is.
When a config enables decomposition, pass `--no-decompose_claims` to disable it
for a comparison run without editing the config.

Use `--dump_decompositions` when auditing a run. It writes a sibling
`*_decomp_report.json` file without changing the score filename. The report is
keyed by instance and sentence and records the input sentence and claims, the
decomposed claims used as recall evidence, and the final precision claims after
any decontextualization. Each operation records whether it was requested,
whether the API was actually called, and its parse/fallback status. In
particular, a successfully parsed identity response is distinguishable from an
identity result caused by an API or JSON-parse failure. A skipped
pre-decomposed input has `parse_success: null`; unavailable provenance is also
reported as `null`, never guessed to be successful. If
`recall_claim_context=decontextualize`, the same instance also contains a
`reference_decontextualization` block with every original reference
hypothesis, every transformed output and scoring claim, call attempts and
fallback status, and occurrence-preserving output-to-input lineage. This makes
unsupported details introduced during a reference rewrite visible even though
only transformed claims reach verification. The block is additive: version-1
reports from `none` mode retain their prediction-only shape.

Score filenames remain fully descriptive when they fit. Names longer than 180
UTF-8 bytes retain their readable prefix and end in a deterministic
`_cfg-<hash>` tag computed from the complete name. This prevents collisions
while leaving room beneath common 255-byte filesystem limits for
`_claim_verdicts`, `_dedup_report`, and `_decomp_report` sidecars.

### Claim Decontextualization

Resolve pronouns and coreferences so each claim stands alone:

```bash
python infof1_multivent.py --claim_context decontextualize --prediction predictions.json ...
```

This implies `--decompose_claims` and uses the full prediction text as context for coreference resolution. The decontextualized claims are then verified without the surrounding context.

Decontextualization and verification context are separate decisions. A
decontextualization-capable preprocessing path may use the source text to
rewrite a claim into a self-contained form, but that source text is not then
passed to the verification judge. If a dataset driver does not perform this
rewrite, provide already decontextualized claims or select `sentence`/`full`
context intentionally.

### Claim Deduplication

Use `--deduplicate_claims` to remove duplicate predicted claims before scoring:

- `none` (default): Keep all claims.
- `exact`: Remove claims with identical text.
- `semantic`: Use the scorer LLM to detect paraphrased duplicates.

When deduplication is enabled, a dedup report JSON is written alongside the scores.

### Citation Evidence Modes

CiteF1 precision evaluates each predicted subclaim using only the citations
attached to the sentence from which that subclaim was decomposed. Citations
from other sentences or claim occurrences are never pooled into its evidence.
An uncited claim, or a claim whose citations cannot be resolved, is unsupported.

Use `--citation_evidence_mode` to choose how a sentence's multiple citations
are evaluated for **Cite Precision**:

| Mode | Behavior |
|------|----------|
| `independent` (default) | Verify the subclaim against each cited source separately, in citation order. The binary verdict is `yes` if any source supports it, and evaluation stops after the first `yes`. |
| `joint` | Combine the cited textual evidence into one verification context, with each source placed in a separate labeled `<source id="...">...</source>` block, and make one binary judgment. |

```bash
python citef1.py \
    --prediction predictions.json \
    --reference reference.json \
    --citation_evidence_mode independent \
    --model_name api
```

The same setting can be placed in a JSON config:

```json
{
  "citation_evidence_mode": "joint"
}
```

With `--deduplicate_claims none`, repeated claim text in different sentences
remains separate claim occurrences and keeps each sentence's citations. Exact
and semantic deduplication retain the first occurrence and its citations.

`joint` is currently supported only for textual reference evidence. Raw-media
collection evaluation must use `independent`; combining multiple videos or
other media into a single inference is not yet supported. These modes use
binary support judgments. Scalar support scoring is not implemented yet.

Cite Recall does not use `citation_evidence_mode`. For each reference claim,
MiRAGE independently judges every prediction-sentence occurrence that cites a
source valid for that claim, then takes the binary maximum over sentence
occurrences and valid sources. Separate report sentences are never
concatenated into one verification context. Evaluation follows deterministic
source/occurrence order and stops after the first supporting occurrence; the
judgment trace records the source ID, stable occurrence ID (when supplied),
sentence index, and all evaluated or skipped occurrences.

### Verification Strategies

Control how claims are matched against the reference text:

| Strategy | Description |
|----------|-------------|
| `full_text` (default) | Pass the entire reference/prediction text |
| `paired` | Verify claim-to-claim (supported if any single claim matches) |
| `claim_window` | Group claims into windows of `--window_size` |
| `sentence_window` | Group sentences into windows of `--window_size` |

```bash
python infof1.py --verification_context paired ...
```

Per-direction overrides:
```bash
python infof1.py \
    --precision_verification_context paired \
    --recall_verification_context full_text ...
```

### Claim Context Modes

Claim context is auxiliary text describing where the *hypothesis claim* came
from. It is separate from the evidence against which that claim is verified.
By default, neither precision nor recall supplies auxiliary claim context.

| Mode | Description |
|------|-------------|
| `none` (default) | Supply no auxiliary claim context |
| `sentence` | Supply only the source sentence from which the claim originated |
| `full` | Supply the complete source text from which the claim originated |
| `decontextualize` | Verify a self-contained/decontextualized claim without auxiliary context |

```bash
python infof1.py --claim_context sentence ...
```

The shared setting applies to both directions. Direction-specific values take
precedence over it, so this command uses no context for precision and full
context for recall:

```bash
python infof1.py \
    --claim_context sentence \
    --precision_claim_context none \
    --recall_claim_context full ...
```

The effective order is:

```text
direction-specific setting -> shared claim_context -> none
```

The source of optional claim context and the actual verification evidence are:

| Judgment | Optional claim context comes from | Verification evidence |
|----------|-----------------------------------|-----------------------|
| Info Precision | The prediction | The reference text/claims or collection |
| Info Recall | The reference | The prediction |
| Cite Precision | The predicted claim's originating sentence (or prediction for `full`) | Only that occurrence's cited source evidence |
| Cite Recall | The reference claim/reference | Each individual prediction-sentence occurrence carrying a source valid for that reference claim |

For Cite Precision, `sentence` is tied to the exact claim occurrence, so two
identical claims in different sentences keep their own sentence contexts and
citations. Cite Recall never pools separate prediction sentences: it takes the
binary maximum over the individual sentence/source occurrences. For Cite
Recall, `full` uses the reference text—not the prediction—as the reference
claim's origin context.

`full` and `sentence` remain valid for claims that are not independently
interpretable, but they are leakage-sensitive. In particular, recall with
`full` context places the target reference information in auxiliary context and
can make an overly permissive judge say “supported” even when the prediction
does not attest it. Treat context-bearing results as a separately named eval
setting, calibrate the judge on negative controls, and do not compare them to
the default no-context scores as if the settings were identical.

#### CLUE compatibility

The current `clue` and `clue_api` scorer interfaces accept a claim and its
verification evidence, but do not have a separate field for auxiliary claim
context. Consequently, they support `none` and `decontextualize` at
verification time. MiRAGE still accepts `full` or `sentence` so configs remain
portable across scorer backends, but CLUE ignores that auxiliary context and
emits an explicit warning; the effective verification behavior is `none`.
Reference, collection, and cited-source evidence are unchanged.

Output filenames record the requested context modes. When a CLUE warning is
present, retain the run log with the scores because it records that the
backend's effective context behavior differed from the requested mode. Use a
prompt-based scorer backend if a run must actually include `full` or `sentence`
auxiliary context.

Claim context is orthogonal to [verification strategy](#verification-strategies):
the former describes the hypothesis claim, while the latter partitions the
evidence searched for support. It is also orthogonal to
[`citation_evidence_mode`](#citation-evidence-modes), which controls how
multiple citations on one predicted sentence are combined for Cite Precision
only.

### Gist Mode

Truncate claims for fast approximate scoring:

```bash
python infof1.py --max_claims 10 ...
```

The limit is applied after claim decomposition and deduplication. WikiVideo
and MicroVent retain the first *N* predicted claim occurrences and the first
*N* flat reference claims; aligned claim contexts, citations, and paired
evidence are sliced with those claims. The full prediction/reference text and
sentence-window evidence are not truncated. RAGTIME likewise limits predicted
claim occurrences, but leaves its grouped nugget reference denominator intact.

### Additional Options

| Flag | Description |
|------|-------------|
| `--dump_claim_verdicts` | Write per-claim verification verdicts to a separate JSON file |
| `--dump_decompositions` | Write sentence-level decomposition and decontextualization provenance to `*_decomp_report.json` |
| `--verdict_method` | Binary judge path: `auto`, `generated_token`, or vLLM-only `logits` |
| `--verdict_logits_mode` | Logits extraction: two-request `forced_pair` (default) or one-request fail-closed `top_logprobs` |
| `--verdict_max_retries` | Retries for malformed generated-token answers (default: 2) |
| `--precision_only` | Skip recall computation (use with `--ref_scores` to copy recall from a prior run) |
| `--collection_modality` | Override modality for collection scoring: `video`, `audio`, `av`, or `all` |
| `--modality` | Filter reference claims by modality (e.g. `audio`, `video`, `audiovisual`) |
| `--modality_exclusive` | Only include claims exclusively supported by the specified modality |
| `--enable_thinking` | Enable chain-of-thought mode for API scorer |
| `--fps` | Frames per second for video sampling (default: 1.0) |
| `--stream` | Use streaming mode for API calls (required by some proxy endpoints) |


## Reproducing the Published Agreement Tables

The agreement tables report Kendall's tau between MiRAGE components and the human
judgments that exist for each dataset, for two judges (Qwen3.5-27B and CLUE).

**Configs.** `configs/<dataset>_<eval_type>.json` are the exact settings used,
with machine-specific paths left as placeholders. `configs/<dataset>_<eval_type>_clue.json`
are the same settings with the CLUE judge. Fill in `prediction`/`preds_dir`,
`output_dir`, `api_base`, and (for collection) `video_dir`.

**Pipeline.**

1. Host a judge (see [Hosting Scorer Servers](#hosting-scorer-servers)) and set
   `api_base`.
2. Build the frozen decomposition artifact once per dataset and reference it
   from every config (see [Frozen decomposition artifacts](#frozen-decomposition-artifacts)),
   so both judges score identical claims.
3. Run all four quadrants per dataset: `{citef1,infof1} x {reference,collection}`.
4. Correlate the resulting per-topic scores with the human judgments, following
   each dataset's published convention below.

**Each dataset uses its own agreement convention**, matching its published
reference implementation. They are not interchangeable:

| Dataset | Human signals | Convention |
|---|---|---|
| RAGTIME | sentence/source support; question attestation | system-level tau over 38-39 systems |
| WikiVideo | EQJ, ICJ (3 annotators each), GJ | per-topic tau computed per annotator, then averaged; all annotators reported |
| MAGMaR | report preference (3 annotators) | annotators averaged *first*, then ranked once, over the canonical 11-system list |

**Interpretation notes.**

- `eval_type` affects precision only; recall is identical by construction, so
  collection tables repeat the reference recall values.
- CLUE saturates precision on RAGTIME collection (mean InfoP ~0.92), compressing
  between-system variance and weakening those precision cells.
- WikiVideo collection under CLUE uses `video_verification_policy=default`
  rather than `strict_visual`, because CLUE's native claim/media interface
  cannot consume the strict visual-evidence prompt.


## Citation
If you find MiRAGE useful in your research, please consider citing the following paper:

```bibtex
@misc{martin2026seeingmirageevaluatingmultimodal,
      title={Seeing Through the MiRAGE: Evaluating Multimodal Retrieval Augmented Generation}, 
      author={Alexander Martin and William Walden and Reno Kriz and Dengjia Zhang and Kate Sanders and Eugene Yang and Chihsheng Jin and Benjamin Van Durme},
      year={2026},
      eprint={2510.24870},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2510.24870}, 
}
```

## Contact
If you have MiRAGE specific questions, would like a new feature, model support, supported dataset, etc., feel free to open an issue. 

You can also reach out to me for general comments/suggestions/questions through email. 
- Alexander Martin, amart233@jhu.edu
    - if the email listed there is out of date, you can find my current email on my [personal website](https://alexmartin1722.github.io/).
