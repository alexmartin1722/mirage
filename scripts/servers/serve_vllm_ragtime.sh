#!/bin/bash
#SBATCH --job-name=vllm_ragtime
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:h100:1
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%j.o
#SBATCH --error=logs/%x_%j.e

set -euo pipefail

MODEL="Qwen/Qwen2.5-7B-Instruct"
PORT=8000
READY_FILE="logs/vllm_ragtime_ready.txt"
CONDA_ENV="${CONDA_ENV:-mirage}"

mkdir -p logs
rm -f "$READY_FILE"

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

nvidia-smi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

HOST=$(hostname)
echo "Starting vLLM server on $HOST:$PORT  model=$MODEL"

vllm serve "$MODEL" \
    --port "$PORT" \
    --max-model-len 32768 \
    --enable-prefix-caching &

SERVER_PID=$!

echo "Waiting for server to become ready (PID=$SERVER_PID) ..."
TRIES=0
MAX_TRIES=180
until curl -sf "http://localhost:${PORT}/v1/models" > /dev/null 2>&1; do
    TRIES=$((TRIES + 1))
    if [ $TRIES -ge $MAX_TRIES ]; then
        echo "ERROR: Server did not become ready after $MAX_TRIES attempts"
        kill "$SERVER_PID" 2>/dev/null
        exit 1
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Server process died"
        exit 1
    fi
    sleep 5
done

echo "Server ready at http://${HOST}:${PORT}/v1"
echo "http://${HOST}:${PORT}/v1" > "$READY_FILE"
echo "$MODEL" >> "$READY_FILE"

wait "$SERVER_PID"
