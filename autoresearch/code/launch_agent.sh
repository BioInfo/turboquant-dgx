#!/usr/bin/env bash
# Launch autoresearch agent for TurboQuant parameter discovery.
#
# Usage:
#   ./launch_agent.sh                    # Default: 8 hour overnight
#   ./launch_agent.sh --timeout 3600     # 1 hour test run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ANGLE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_DIR="$(cd "$ANGLE_DIR/.." && pwd)"
RESULTS_DIR="$ANGLE_DIR/results"
AGENT_DIR="$RESULTS_DIR/agent"

TIMEOUT_SECONDS=28800  # 8 hours default
while [[ $# -gt 0 ]]; do
    case $1 in
        --timeout) TIMEOUT_SECONDS="$2"; shift 2 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

mkdir -p "$AGENT_DIR" "$RESULTS_DIR/journal" "$RESULTS_DIR/charts"

SESSION_TS=$(date +%Y%m%d_%H%M%S)

echo "============================================================"
echo "  TurboQuant Autoresearch Agent"
echo "============================================================"
echo "  Project:  $PROJECT_DIR"
echo "  Timeout:  ${TIMEOUT_SECONDS}s ($(( TIMEOUT_SECONDS / 3600 ))h)"
echo "  Session:  $SESSION_TS"
echo ""

# Set environment
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"

# Test that infer.py works
echo "Testing infer.py..."
cd "$ANGLE_DIR"
python3 infer.py > /dev/null 2>&1 && echo "  OK" || { echo "  FAILED"; exit 1; }

# Init results.tsv if needed
RESULTS_TSV="$ANGLE_DIR/results.tsv"
if [[ ! -f "$RESULTS_TSV" ]]; then
    echo -e "experiment_id\tnum_bits\tquantize_values\tcodebook_iters\tuse_qjl\tqjl_dim\tcosine_sim\tcompression_ratio\tthroughput\tpeak_vram\tstatus\tnotes" > "$RESULTS_TSV"
fi

# Init git in the autoresearch dir
cd "$ANGLE_DIR"
git init 2>/dev/null || true
git add -A 2>/dev/null
git commit -m "autoresearch: initial config" 2>/dev/null || true

CLAUDE_PROMPT="Read program.md for the experiment loop logic. The setup is ready:
- infer.py is tested and working
- Results go in results.tsv (read it to see what's been tried)
- Only modify the CONFIG dict in infer.py
- Run: python infer.py (must complete in <90s)
- Record all results including failures

Start the experiment loop. Be systematic: sweep num_bits first, then quantize_values, then codebook_iterations, then QJL. Target 50+ experiments."

echo "Launching Claude agent..."
timeout "$TIMEOUT_SECONDS" claude -p "$CLAUDE_PROMPT" \
    --dangerously-skip-permissions \
    --output-format json \
    > "$AGENT_DIR/agent_output_${SESSION_TS}.json" \
    2> "$AGENT_DIR/agent_${SESSION_TS}.err" \
    || true

echo ""
echo "Agent finished. Results:"
wc -l "$RESULTS_TSV"
echo "Output: $AGENT_DIR/agent_output_${SESSION_TS}.json"
