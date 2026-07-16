#!/bin/bash
#SBATCH --job-name=eval_ragtime_batch
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.o
#SBATCH --error=logs/%x_%j.e

set -euo pipefail

READY_FILE="logs/vllm_ragtime_ready.txt"
CONDA_ENV="${CONDA_ENV:-mirage}"
REFERENCE="data/ragtime/ragtime_reference.json"
PREDS_DIR="data/ragtime/predictions"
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

for PRED in "$PREDS_DIR"/ragtime_pred_*.json; do
    RUN_NAME=$(basename "$PRED" .json | sed 's/ragtime_pred_//')
    echo ""
    echo "========================================"
    echo "Processing run: $RUN_NAME"
    echo "========================================"

    # Check if outputs already exist
    INFOF1_OUT="$OUTPUT_DIR/ragtime_pred_${RUN_NAME}_reference_info_f1_scores_api.json"
    CITEF1_OUT="$OUTPUT_DIR/ragtime_pred_${RUN_NAME}_reference_cite_f1_scores_api.json"

    if [ -f "$INFOF1_OUT" ] && [ -f "$CITEF1_OUT" ]; then
        echo "  Outputs already exist, skipping."
        continue
    fi

    if [ ! -f "$INFOF1_OUT" ]; then
        echo "  === Running InfoF1 ==="
        python infof1_ragtime.py \
            --prediction "$PRED" \
            --reference "$REFERENCE" \
            --output_dir "$OUTPUT_DIR" \
            --model_name api \
            --api_base "$API_BASE" \
            --api_model "$API_MODEL" \
            --api_key dummy \
            --temperature 0.0 \
            --max_tokens 10
    fi

    if [ ! -f "$CITEF1_OUT" ]; then
        echo "  === Running CiteF1 ==="
        python citef1_ragtime.py \
            --prediction "$PRED" \
            --reference "$REFERENCE" \
            --docs_lookup data/ragtime/cited_docs.json \
            --output_dir "$OUTPUT_DIR" \
            --model_name api \
            --api_base "$API_BASE" \
            --api_model "$API_MODEL" \
            --api_key dummy \
            --temperature 0.0 \
            --max_tokens 10
    fi
done

echo ""
echo "=== All runs complete. Results in $OUTPUT_DIR ==="
ls -la "$OUTPUT_DIR"
