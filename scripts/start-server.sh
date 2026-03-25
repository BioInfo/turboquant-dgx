#!/bin/bash
set -e

# TurboQuant Inference Server Launcher
# Usage: ./scripts/start-server.sh [port]
#
# Model selection via environment variables:
#   TURBOQUANT_MODEL=Qwen/Qwen3.5-122B-A10B-GPTQ-Int4  (default, GPTQ 4-bit)
#   TURBOQUANT_MODEL=Sehyo/Qwen3.5-122B-A10B-NVFP4      (NVFP4 for GB10)
#   TURBOQUANT_MODEL=Qwen/Qwen3-0.6B                     (small test model)
#
# TurboQuant config:
#   TURBOQUANT_BITS=4    (KV cache quantization bits: 2, 3, or 4)

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-8000}"

# Model defaults
export TURBOQUANT_MODEL="${TURBOQUANT_MODEL:-Qwen/Qwen3.5-122B-A10B-GPTQ-Int4}"
export TURBOQUANT_BITS="${TURBOQUANT_BITS:-4}"
export TURBOQUANT_WEIGHT_QUANT="${TURBOQUANT_WEIGHT_QUANT:-none}"
export TURBOQUANT_MAX_TOKENS="${TURBOQUANT_MAX_TOKENS:-2048}"

# Required for Triton on GB10 sm_121
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"

echo "[TurboQuant] Model: $TURBOQUANT_MODEL"
echo "[TurboQuant] KV cache bits: $TURBOQUANT_BITS"
echo "[TurboQuant] Weight quant: $TURBOQUANT_WEIGHT_QUANT"
echo "[TurboQuant] Port: $PORT"
echo "[TurboQuant] Triton ptxas: $TRITON_PTXAS_PATH"

# Check port is free
if lsof -i:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "ERROR: Port $PORT is already in use"
    lsof -i:"$PORT" -sTCP:LISTEN
    exit 1
fi

# Prepare GPU
echo "[TurboQuant] Checking GPU resources..."
python3 ~/workspace/infrastructure/scripts/check_gpu_resources.py 2>/dev/null || true

cd "$PROJECT_DIR"

# Start server
exec python3 -m uvicorn server.app:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --log-level info
