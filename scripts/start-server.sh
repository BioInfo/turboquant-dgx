#!/bin/bash
set -e

# TurboQuant Inference Server
# Usage: ./scripts/start-server.sh [port]
#
# Model: TURBOQUANT_MODEL=Qwen/Qwen3-32B (default)
# KV bits: TURBOQUANT_BITS=4 (2, 3, or 4)

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-8000}"

export TURBOQUANT_MODEL="${TURBOQUANT_MODEL:-Qwen/Qwen3-32B}"
export TURBOQUANT_BITS="${TURBOQUANT_BITS:-4}"
export TURBOQUANT_WEIGHT_QUANT="${TURBOQUANT_WEIGHT_QUANT:-none}"
export TURBOQUANT_MAX_TOKENS="${TURBOQUANT_MAX_TOKENS:-2048}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

echo "[TurboQuant] Model: $TURBOQUANT_MODEL"
echo "[TurboQuant] KV bits: $TURBOQUANT_BITS | Port: $PORT"

if lsof -i:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: Port $PORT already in use"
    exit 1
fi

cd "$PROJECT_DIR"
exec python3 -m uvicorn server.app:app --host 0.0.0.0 --port "$PORT" --log-level info
