# TurboQuant KV Cache Quantization Experiment

**Target Model**: Qwen3-32B (dense, 64 layers, standard attention, FP16)
**Hardware**: NVIDIA DGX Spark GB10 (128GB VRAM)
**Started**: 2026-03-25
**Status**: Phase 3 - Model loading and benchmarking

## What This Is

Port of Google's TurboQuant (ICLR 2026) to the GB10. Compresses LLM key-value
caches to 2-4 bits with near-zero accuracy loss via polar coordinate rotation
and Lloyd-Max optimal quantization.

**Demo story**: Qwen3-32B OOMs at 512K context on GB10. TurboQuant enables 1M+
tokens on the same hardware.

## Quick Start

```bash
# Run all tests (140 passing)
cd /home/bioinfo/workspace/experiments/active/turboquant-qwen3
TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas PYTHONPATH=. pytest tests/ -v

# Start server
./scripts/start-server.sh
```

## Architecture

```
turboquant/           Core library
  codebook.py         Lloyd-Max codebook for Beta distribution
  polarquant.py       Random rotation + per-coordinate scalar quantization
  qjl.py             1-bit Johnson-Lindenstrauss error correction
  cache.py            TurboQuantCache (drop-in for HF DynamicCache)
  kernels/
    attention.py      Triton fused attention (uint8 key indices, no dequantize)

server/               FastAPI OpenAI-compatible inference server
autoresearch/         Angle 6: autonomous parameter optimization (Phase 4)
tests/                140 tests (unit, adversarial, kernel, load, E2E)
benchmarks/           Speed, quality, memory comparison scripts
```

## Key Numbers

| Metric | Value |
|--------|-------|
| 4-bit cosine similarity | 0.995 (matches paper) |
| 3-bit cosine similarity | 0.983 (matches paper) |
| 2-bit cosine similarity | 0.941 (matches paper) |
| Attention score cosine sim | 0.994 |
| Triton kernel vs PyTorch ref | >0.99 cosine sim |
| QJL correction at 2-bit | 9% error reduction |

## Writing & Content

When drafting blog posts, emails, messages, or any written content for this project:
- Use the owner's voice from `/continuum` (continuum memory system)
- Invoke the `continuum` skill to retrieve voice profile before writing
- No em dashes or en dashes; use commas, periods, semicolons
- Direct, evidence-first, no fluff
- Lead with numbers and results, not narrative

Two blog targets:
1. **AIXplore** (Obsidian): Technical deep-dive. Algorithm, Triton kernels, benchmarks, code.
2. **Run Data Run** (Substack): Narrative for science/tech leaders. What Google releasing TurboQuant means, why KV cache compression changes inference economics, the autonomous optimization story arc.

See `docs/design/BLOG_OUTLINE.md` for the technical outline.
Substack outline needs: story arc, accessible framing, "what this means" angle.

## Docs

| Document | Location |
|----------|----------|
| Blog outline | `docs/design/BLOG_OUTLINE.md` |
| Roadmap (Phases 4-6+) | `docs/design/ROADMAP.md` |
| Audit reports | `docs/audits/` |
| Benchmark results | `results/` |

## GPU Notes

- `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas` required for Triton on GB10 sm_121
- nvidia-smi memory reporting broken on GB10 (use PyTorch APIs)
- Stop Ollama before loading large models: `sudo systemctl stop ollama`
