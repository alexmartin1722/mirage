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
  * [MicroVent Evaluation](#microvent-evaluation)
  * [RAGTIME Evaluation](#ragtime-evaluation)
  * [Config Files](#config-files)
  * [Scorer Models](#scorer-models)
* [Preprocessing Options](#preprocessing-options)
  * [Claim Decomposition](#claim-decomposition)
  * [Claim Decontextualization](#claim-decontextualization)
  * [Claim Deduplication](#claim-deduplication)
  * [Verification Strategies](#verification-strategies)
  * [Claim Context Modes](#claim-context-modes)
  * [Gist Mode](#gist-mode)
* [Citation](#citation)
* [Contact](#contact)


## Features
- Evaluating retrieval-augmented generation systems over any source type (text, video, audio, documents).
- Integration with vLLM, DeepSpeed, FlashAttention, and other efficient inference techniques.
- Easy-to-use command line interface for running various metrics.
- Dataset-specific drivers for WikiVideo, MAGMaR, MicroVent, and RAGTIME, plus generic drivers for custom data.
- Multiple scorer backends: local vLLM models, remote API servers, CLUE NLI models.
- Claim decomposition and decontextualization for fine-grained evaluation.
- Claim deduplication (exact and semantic) for cleaner evaluation.
- Configurable verification strategies (full text, paired, windowed) with per-direction overrides.
- Per-modality evaluation breakdowns (audio, video, audiovisual) via configurable modality trees.
- Gist mode (`--max_claims`) for fast approximate scoring.
- Recall caching across evaluation scopes for efficient multi-pass evaluation.
- Streaming API support and content filter handling.
- JSON config file support for reproducible evaluations.

## Supported Datasets

| Dataset | Domain | Eval Types | Drivers |
|---------|--------|------------|---------|
| **Generic** | Any RAG system | Reference | `infof1.py` / `citef1.py` |
| **[WikiVideo](https://github.com/alexmartin1722/wikivideo)** | Video RAG | Reference, Collection | `infof1_wikivideo.py` / `citef1_wikivideo.py` |
| **[MAGMaR](https://nlp.jhu.edu/magmar/)** (WikiVideo-25) | Video RAG (multi-video) | Reference, Collection | `infof1_magmar.py` / `citef1_magmar.py` |
| **MicroVent** | Video RAG (chunk-based) | Reference, Collection | `infof1_microvent.py` / `citef1_microvent.py` |
| **[RAGTIME](https://trec-ragtime.github.io/)** | Text RAG | Reference | `infof1_ragtime.py` / `citef1_ragtime.py` |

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
  - `citations`: A list where each index corresponds to a sentence and at each index is the citations for that sentence. We use the video path as the citation text
    
    Example:
    ```json
    {
      "Topic_ID" : {
        "prediction": "Generated text here...",
        "sentences": ["Generated sentence 1.", "Generated sentence 2."],
        "claims": [["Subclaim 1 for sentence 1.", "Subclaim 2 for sentence 1."], ["Subclaim 1 for sentence 2."]],
        "citations": [["path to citation 1", "path to citation 2"], ["path to citation 3"]]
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
<details><summary><b>Data Prep</b></summary>

MAGMaR uses the WikiVideo-25 dataset for query-driven evaluation over multi-video topics. The reference data is keyed by `query_id`, with each query mapping to a topic's annotated claims and supporting videos.

#### Building the Reference
If you have access to the raw MAGMaR notes (per-topic JSONs mapping `video_id -> [claims]`), you can build the reference file using the provided script:

```bash
python scripts/conversion/build_magmar_reference.py \
    --notes_dir /path/to/magmar/notes \
    --queries data/MAGMaR26/MAGMaR2026_queries.jsonl \
    --video_mapping data/MAGMaR26/topic_video_mapping.json \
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

### MicroVent Evaluation

<details><summary><b>Overview</b></summary>

MicroVent uses a chunk-based reference format where claims map to video chunks rather than whole videos. The reference schema supports per-claim evidence modality labels (e.g., `audio-speech`, `video-text`), enabling per-modality breakdowns.

Predictions are keyed by `query_id` and use a per-sentence format with citations:
```json
{
  "1": [
    {"text": "Sentence 1.", "citations": ["chunk_id_1", "chunk_id_2"]},
    {"text": "Sentence 2.", "citations": ["chunk_id_3"]}
  ]
}
```

A `queries.jsonl` file maps `query_id` to `topic_id` in the reference.

</details>

<details><summary><b>Scoped Evaluation</b></summary>

MicroVent supports filtering reference claims at different levels of granularity by using scope-specific reference files and queries mappings. Each scope evaluates the same predictions against a different set of reference claims:

| Scope | Reference Contains | Evaluates |
|-------|-------------------|-----------|
| **Query** | Claims specific to a single search query | Does the response answer the query? |
| **Persona** | Claims for a user persona's information need | Does the response satisfy the persona? |
| **Event** | All claims about an event/topic | Does the response cover the event? |
| **Video** | Claims tied to a specific video chunk | Does the response reflect the video content? |

To evaluate at a given scope, point `--reference` and `--queries` at the corresponding scope-specific files:

```bash
# Query-scoped evaluation:
python infof1_microvent.py \
    --prediction predictions.json \
    --reference annotations/reference_query.json \
    --queries annotations/queries_query.jsonl \
    --model_name api

# Event-scoped evaluation:
python infof1_microvent.py \
    --prediction predictions.json \
    --reference annotations/reference_event.json \
    --queries annotations/queries_event.jsonl \
    --model_name api
```

Recall caching (`--recall_cache`) allows reusing recall verdicts from a broader scope (e.g., event) when evaluating a narrower scope (e.g., query), avoiding redundant LLM calls for claims that overlap.

</details>

<details><summary><b>Running</b></summary>

```bash
# Reference evaluation:
python infof1_microvent.py \
    --prediction predictions.json \
    --reference reference.json \
    --queries queries.jsonl \
    --model_name api \
    --output_dir outputs/microvent

# Collection evaluation (needs extracted video chunks):
python infof1_microvent.py \
    --config configs/microvent_collection.json \
    --prediction predictions.json \
    --reference reference.json \
    --queries queries.jsonl \
    --video_dir /path/to/extracted/chunks

# With claim decomposition and deduplication:
python infof1_microvent.py \
    --prediction predictions.json \
    --reference reference.json \
    --queries queries.jsonl \
    --model_name api \
    --decompose_claims \
    --deduplicate_claims exact
```

</details>

### RAGTIME Evaluation

<details><summary><b>Data Prep</b></summary>

[RAGTIME](https://trec-ragtime.github.io/) is a text RAG benchmark. RAGTIME data must first be converted to MiRAGE format using the provided conversion scripts:

```bash
# Convert raw RAGTIME data (nuggets + run files + topics) to MiRAGE format:
python scripts/conversion/convert_ragtime.py \
    --nuggets_dir /path/to/nuggets/ \
    --run /path/to/run_file.jsonl \
    --topics /path/to/topics.jsonl \
    --output_dir data/ragtime

# Batch convert multiple runs:
python scripts/conversion/convert_ragtime_batch.py \
    --nuggets_dir /path/to/nuggets/ \
    --runs_dir /path/to/runs/ \
    --topics /path/to/topics.jsonl \
    --output_dir data/ragtime/predictions
```

For CiteF1 evaluation, you also need a document text lookup (`cited_docs.json`) mapping document IDs to their full text content.

</details>

<details><summary><b>Evaluation</b></summary>

#### InfoF1:
```bash
# Single prediction file:
python infof1_ragtime.py \
    --prediction data/ragtime/ragtime_pred_extractive-rag.json \
    --reference data/ragtime/ragtime_reference.json \
    --model_name api --api_base http://localhost:8000/v1

# Batch mode (all ragtime_pred_*.json files in a directory):
python infof1_ragtime.py \
    --preds_dir data/ragtime/predictions \
    --reference data/ragtime/ragtime_reference.json \
    --model_name api --api_base http://localhost:8000/v1 --resume
```

#### CiteF1:
```bash
# Single prediction file:
python citef1_ragtime.py \
    --prediction data/ragtime/ragtime_pred_extractive-rag.json \
    --reference data/ragtime/ragtime_reference.json \
    --docs_lookup data/ragtime/cited_docs.json \
    --model_name api --api_base http://localhost:8000/v1

# Batch mode:
python citef1_ragtime.py \
    --preds_dir data/ragtime/predictions \
    --reference data/ragtime/ragtime_reference.json \
    --docs_lookup data/ragtime/cited_docs.json \
    --model_name api --api_base http://localhost:8000/v1 --resume
```

Or with a config file:
```bash
python infof1_ragtime.py --config configs/ragtime_api.json
```

</details>

### Config Files

All drivers support `--config` to load settings from a JSON file. CLI arguments override config values. See `configs/` for examples.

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
| `configs/ragtime_api.json` | RAGTIME with remote API scorer |

### Scorer Models

MiRAGE supports multiple scorer backends via `--model_name`:

| Model Name | Text Verifier | Video Verifier | Notes |
|------------|--------------|----------------|-------|
| `qwen_7b` | Qwen2.5-7B-Instruct | Qwen2.5-VL-7B-Instruct | Default. Good balance of speed and accuracy. |
| `qwen_72b` | Qwen2.5-72B-Instruct | Qwen2.5-VL-72B-Instruct | Higher accuracy, requires more compute. |
| `qwen_3_5` | Qwen3.5-9B | Qwen3.5-9B | Unified text+video scorer. |
| `qwen3_omni` | API (Qwen3-Omni) | API (Qwen3-Omni) | Unified omni scorer with audio support. |
| `clue` | CLUE | CLUE | Local CLUE NLI model. Requires `--model_path` and `--lora_path`. |
| `clue_api` | CLUE_API | CLUE_API | Remote CLUE server. Requires `--api_base`. |
| `api` | API | API | Remote OpenAI-compatible server. Requires `--api_base` and `--api_model`. |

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
python infof1_microvent.py --decompose_claims --prediction predictions.json ...
```

This calls an LLM (via `--api_base` / `--api_model`) to split multi-fact sentences into individual claims. Control concurrency with `--decomp_concurrency` (default: 32) and max tokens with `--decomp_max_tokens` (default: 1024).

Predictions that already include a `claims` field per sentence are left as-is.

### Claim Decontextualization

Resolve pronouns and coreferences so each claim stands alone:

```bash
python infof1_microvent.py --claim_context decontextualize --prediction predictions.json ...
```

This implies `--decompose_claims` and uses the full prediction text as context for coreference resolution. The decontextualized claims are then verified without the surrounding context.

### Claim Deduplication

Use `--deduplicate_claims` to remove duplicate predicted claims before scoring:

- `none` (default): Keep all claims.
- `exact`: Remove claims with identical text.
- `semantic`: Use the scorer LLM to detect paraphrased duplicates.

When deduplication is enabled, a dedup report JSON is written alongside the scores.

### Verification Strategies

Control how claims are matched against the reference text:

| Strategy | Description |
|----------|-------------|
| `full_text` (default) | Pass the entire reference/prediction text |
| `paired` | Verify claim-to-claim (supported if any single claim matches) |
| `claim_window` | Group claims into windows of `--window_size` |
| `sentence_window` | Group sentences into windows of `--window_size` |

```bash
python infof1.py --verification_strategy paired ...
```

Per-direction overrides:
```bash
python infof1.py \
    --precision_verification_strategy paired \
    --recall_verification_strategy full_text ...
```

### Claim Context Modes

Control how much context accompanies each claim during verification:

| Mode | Description |
|------|-------------|
| `full` (default) | Pass the entire source text |
| `sentence` | Pass only the source sentence the claim came from |
| `none` | Omit claim context entirely |
| `decontextualize` | Resolve coreferences, then verify without context |

```bash
python infof1.py --claim_context sentence ...
```

Per-direction overrides:
```bash
python infof1.py \
    --precision_claim_context none \
    --recall_claim_context full ...
```

### Gist Mode

Truncate claims for fast approximate scoring:

```bash
python infof1.py --max_claims 10 ...
```

### Additional Options

| Flag | Description |
|------|-------------|
| `--dump_claim_verdicts` | Write per-claim verification verdicts to a separate JSON file |
| `--precision_only` | Skip recall computation (use with `--ref_scores` to copy recall from a prior run) |
| `--collection_modality` | Override modality for collection scoring: `video`, `audio`, `av`, or `all` |
| `--modality` | Filter reference claims by modality (e.g. `audio`, `video`, `audiovisual`) |
| `--modality_exclusive` | Only include claims exclusively supported by the specified modality |
| `--enable_thinking` | Enable chain-of-thought mode for API scorer |
| `--fps` | Frames per second for video sampling (default: 1.0) |
| `--stream` | Use streaming mode for API calls (required by some proxy endpoints) |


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
