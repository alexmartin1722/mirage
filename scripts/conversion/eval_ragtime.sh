#!/bin/bash
#SBATCH --job-name=eval_ragtime
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%j.o
#SBATCH --error=logs/%x_%j.e

set -euo pipefail

READY_FILE="logs/vllm_ragtime_ready.txt"
CONDA_ENV="${CONDA_ENV:-mirage}"
PREDICTION="data/ragtime/ragtime_pred_extractive-rag.json"
REFERENCE="data/ragtime/ragtime_reference.json"
OUTPUT_DIR="outputs/ragtime"

echo "Waiting for vLLM server ready file: $READY_FILE"
TRIES=0
MAX_TRIES=360
until [ -f "$READY_FILE" ]; do
    TRIES=$((TRIES + 1))
    if [ $TRIES -ge $MAX_TRIES ]; then
        echo "ERROR: Server never became ready (no $READY_FILE after $MAX_TRIES attempts)"
        exit 1
    fi
    sleep 5
done

API_BASE=$(head -1 "$READY_FILE")
API_MODEL=$(tail -1 "$READY_FILE")
echo "Server ready at $API_BASE  model=$API_MODEL"

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

mkdir -p "$OUTPUT_DIR"

echo "=== Running InfoF1 ==="
python infof1_ragtime.py \
    --prediction "$PREDICTION" \
    --reference "$REFERENCE" \
    --output_dir "$OUTPUT_DIR" \
    --model_name api \
    --api_base "$API_BASE" \
    --api_model "$API_MODEL" \
    --api_key dummy \
    --temperature 0.0 \
    --max_tokens 10

echo "=== Running CiteF1 ==="
python citef1_ragtime.py \
    --prediction "$PREDICTION" \
    --reference "$REFERENCE" \
    --docs_lookup data/ragtime/cited_docs.json \
    --output_dir "$OUTPUT_DIR" \
    --model_name api \
    --api_base "$API_BASE" \
    --api_model "$API_MODEL" \
    --api_key dummy \
    --temperature 0.0 \
    --max_tokens 10

echo "=== Done. Results in $OUTPUT_DIR ==="
ls -la "$OUTPUT_DIR"
