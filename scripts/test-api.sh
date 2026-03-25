#!/bin/bash
set -e

PORT="${1:-8000}"
BASE="http://localhost:$PORT"

echo "=== Health Check ==="
curl -s "$BASE/health" | python3 -m json.tool

echo ""
echo "=== List Models ==="
curl -s "$BASE/v1/models" | python3 -m json.tool

echo ""
echo "=== Chat Completion ==="
curl -s -X POST "$BASE/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{
        "model": "qwen3.5-122b-turboquant",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is TurboQuant? Answer in one sentence."}
        ],
        "max_tokens": 100,
        "temperature": 0.7
    }' | python3 -m json.tool

echo ""
echo "=== Done ==="
