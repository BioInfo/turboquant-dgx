# TurboQuant Qwen3.5-122B Experiment

**Experiment**: TurboQuant KV cache quantization + GPTQ weight quantization for Qwen3.5-122B-A10B on DGX Spark GB10
**Started**: 2026-03-25
**Status**: Phase 1 - Core Library

## What This Is
Port of Google's TurboQuant (announced 2026-03-25, ICLR 2026) to run on GB10 Blackwell.
Takes a 244GB model and fits it in 128GB via weight quantization (~75GB) + KV cache quantization (~5GB @ 128K ctx).

## Quick Start
```bash
# Run tests
cd /home/bioinfo/workspace/experiments/active/turboquant-qwen3
pytest tests/ -v

# Start server (after Phase 3)
./scripts/start-server.sh
```

## Architecture
- `turboquant/` - Core library (codebook, PolarQuant, cache, Triton kernels)
- `server/` - FastAPI OpenAI-compatible API
- `autoresearch/` - Angle 6: autonomous parameter optimization
- `tests/` - Unit and integration tests

## GPU Notes
- Always run `prepare_for_training.sh --gpu-gb 90` before loading 122B model
- Use PyTorch for memory monitoring (nvidia-smi broken on GB10)
- Stop Ollama first: `sudo systemctl stop ollama`
