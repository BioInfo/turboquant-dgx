#!/bin/bash
set -e

# Download Qwen model from HuggingFace
# Usage: ./scripts/download-model.sh [model_id]

MODEL_ID="${1:-Qwen/Qwen3-32B}"

echo "[Download] Model: $MODEL_ID"
echo "[Download] This may take a while for large models..."

if [ -z "$HF_TOKEN" ]; then
    echo "WARNING: HF_TOKEN not set. Some models may require authentication."
    echo "Set with: export HF_TOKEN=hf_..."
fi

# snapshot_download picks up where a stopped download left off
MODEL_ID="$MODEL_ID" python3 -c "
from huggingface_hub import snapshot_download
import os

model_id = os.environ['MODEL_ID']
token = os.environ.get('HF_TOKEN')

print(f'Downloading {model_id}...')
path = snapshot_download(
    repo_id=model_id,
    token=token,
)
print(f'Downloaded to: {path}')
"

echo "[Download] Complete"
