#!/bin/bash
# Serve an LLM or VLM via vLLM as an OpenAI-compatible API server.
#
# This starts a vLLM inference server that the MiRAGE APIScorer can connect to.
# Once running, point your eval config at http://<hostname>:<port>/v1.
#
# Examples:
#   # Text-only LLM (for reference evaluation):
#   MODEL=Qwen/Qwen2.5-7B-Instruct PORT=8000 bash scripts/serve_vllm.sh
#
#   # Vision-Language Model (for collection evaluation):
#   MODEL=Qwen/Qwen2.5-VL-7B-Instruct PORT=8001 bash scripts/serve_vllm.sh
#
#   # Larger model with specific GPU count:
#   MODEL=Qwen/Qwen2.5-72B-Instruct PORT=8000 TP=4 bash scripts/serve_vllm.sh
#
# If using SLURM:
#   sbatch scripts/serve_vllm.sh
#
#SBATCH --job-name=vllm_server
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x_%j.o
#SBATCH --error=logs/%x_%j.e

set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${PORT:-8000}"
TP="${TP:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-}"
READY_FILE="${READY_FILE:-logs/vllm_server_ready.txt}"

mkdir -p logs
rm -f "$READY_FILE"

HOST=$(hostname)
echo "Starting vLLM server on $HOST:$PORT  model=$MODEL  tp=$TP"

SERVE_ARGS=(
    "$MODEL"
    --port "$PORT"
    --tensor-parallel-size "$TP"
    --max-model-len "$MAX_MODEL_LEN"
    --enable-prefix-caching
)

if [ -n "$DOWNLOAD_DIR" ]; then
    SERVE_ARGS+=(--download-dir "$DOWNLOAD_DIR")
fi

vllm serve "${SERVE_ARGS[@]}" &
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
