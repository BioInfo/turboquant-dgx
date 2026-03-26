#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ANGLE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$(cd "$ANGLE_DIR/.." && pwd)"

TIMEOUT_SECONDS="${1:-14400}"  # 4 hours default

export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"

echo "=== Kernel Optimization Agent ==="
echo "Timeout: ${TIMEOUT_SECONDS}s"

cd "$ANGLE_DIR"
python3 kernel_bench.py > /dev/null 2>&1 && echo "Bench OK" || { echo "Bench FAILED"; exit 1; }

PROMPT="Read kernel_program.md for instructions. The benchmark harness (kernel_bench.py) is tested and working. Baseline latencies: seq_256=0.019ms, seq_1024=0.047ms, seq_4096=0.234ms. The kernel file is at ../turboquant/kernels/attention.py. Start the optimization loop. Be systematic. Try at least 20 different optimizations."

timeout "$TIMEOUT_SECONDS" claude -p "$PROMPT" \
    --dangerously-skip-permissions \
    --output-format json \
    > "$ANGLE_DIR/results/agent/kernel_agent_$(date +%Y%m%d_%H%M%S).json" \
    2> "$ANGLE_DIR/results/agent/kernel_agent_$(date +%Y%m%d_%H%M%S).err" \
    || true

echo "Kernel agent finished."
