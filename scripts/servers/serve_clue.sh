#!/bin/bash
# Serve CLUE (Calibrated Latent Uncertainty Estimation) as a FastAPI server.
#
# Requires:
#   - The CLUE repo (https://github.com/...CLUE)
#   - Qwen2.5-Omni base model weights
#   - CLUE LoRA adapter weights
#   - A conda environment with: transformers, peft, torch, fastapi, uvicorn,
#     qwen-omni-utils
#
# Usage:
#   # Set paths and run directly:
#   CLUE_PATH=/path/to/CLUE \
#   CLUE_MODEL_PATH=/path/to/CLUE/model \
#   CLUE_LORA_PATH=/path/to/CLUE/lora \
#       bash scripts/servers/serve_clue.sh
#
#   # Or submit via SLURM:
#   sbatch scripts/servers/serve_clue.sh
#
# Once ready, the server URL is written to $READY_FILE.
# Then run evaluation with:
#   python infof1_wikivideo.py --model_name clue_api --api_base http://<host>:8092 ...
#
#SBATCH --job-name=clue_server
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x_%j.o
#SBATCH --error=logs/%x_%j.e

set -euo pipefail

PORT="${PORT:-8092}"
CONDA_ENV="${CONDA_ENV:-mirage}"
READY_FILE="${READY_FILE:-logs/clue_server_ready.txt}"

CLUE_PATH="${CLUE_PATH:?Set CLUE_PATH to your CLUE repo directory}"
CLUE_MODEL_PATH="${CLUE_MODEL_PATH:?Set CLUE_MODEL_PATH to your CLUE model weights}"
CLUE_LORA_PATH="${CLUE_LORA_PATH:?Set CLUE_LORA_PATH to your CLUE LoRA adapter}"

mkdir -p logs
rm -f "$READY_FILE"

eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

export CLUE_PATH
export CLUE_MODEL_PATH
export CLUE_LORA_PATH
export CLUE_KV_CACHE_ENABLED="${CLUE_KV_CACHE_ENABLED:-0}"
export PYTHONUNBUFFERED=1

module load ffmpeg/6.0.1

HOST=$(hostname)
echo "Starting CLUE server on $HOST:$PORT"

# Under sbatch, $0 is Slurm's spooled copy of this script, so its dirname does
# not contain serve_clue.py.  CLUE_APP_DIR lets the caller point at the real
# scripts/servers directory; the dirname fallback keeps direct `bash` runs working.
APP_DIR="${CLUE_APP_DIR:-$(dirname "$0")}"
python -m uvicorn serve_clue:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --log-level info \
    --app-dir "$APP_DIR" &

SERVER_PID=$!

echo "Waiting for server to become ready (PID=$SERVER_PID) ..."
TRIES=0
# Readiness budget. Loading the 3B checkpoint off shared storage can exceed 15
# minutes when several servers start at once, so make this overridable.
MAX_TRIES="${CLUE_MAX_READY_TRIES:-180}"
until curl -sf "http://localhost:${PORT}/health" > /dev/null 2>&1; do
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

echo "Server ready at http://${HOST}:${PORT}"
echo "http://${HOST}:${PORT}" > "$READY_FILE"

wait "$SERVER_PID"
