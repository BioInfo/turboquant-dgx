#!/bin/bash
set -e

# TurboQuant Inference Server Launcher
# Usage: ./scripts/start-server.sh [model_id] [port]
#
# Examples:
#   ./scripts/start-server.sh                                    # Qwen3.5-4B on port 8000
#   ./scripts/start-server.sh Qwen/Qwen3.5-4B-Instruct 8000     # Explicit
#   TURBOQUANT_MODEL=Qwen/Qwen3.5-122B-A10B-Instruct ./scripts/start-server.sh

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${2:-8000}"

# Model can be set via arg, env var, or default
export TURBOQUANT_MODEL="${1:-${TURBOQUANT_MODEL:-Qwen/Qwen3.5-4B-Instruct}}"
export TURBOQUANT_BITS="${TURBOQUANT_BITS:-4}"
export TURBOQUANT_WEIGHT_QUANT="${TURBOQUANT_WEIGHT_QUANT:-none}"
export TURBOQUANT_MAX_TOKENS="${TURBOQUANT_MAX_TOKENS:-2048}"

echo "[TurboQuant] Model: $TURBOQUANT_MODEL"
echo "[TurboQuant] KV cache bits: $TURBOQUANT_BITS"
echo "[TurboQuant] Weight quant: $TURBOQUANT_WEIGHT_QUANT"
echo "[TurboQuant] Port: $PORT"

# Check port is free
if lsof -i:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: Port $PORT is already in use"
    lsof -i:"$PORT" -sTCP:LISTEN
    exit 1
fi

cd "$PROJECT_DIR"

# Start server
exec python3 -m uvicorn server.app:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --log-level info
