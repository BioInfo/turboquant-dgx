# TurboQuant Experiment Progress

## Target: Qwen3-32B on DGX Spark GB10

**Goal**: Demonstrate TurboQuant KV cache quantization enables 1M+ token
context on a 32B model that would otherwise OOM at 512K.

---

### Phase 1: Core Library - COMPLETE
- Lloyd-Max codebook generation (Beta distribution, 300 iterations)
- PolarQuant (QR rotation, per-coordinate scalar quantization)
- TurboQuantCache (drop-in HF Cache replacement)
- 76 tests passing (unit + adversarial + E2E with Qwen3-0.6B on GPU)
- Red-team audit: fixed dtype safety, inf clamping, beam search

### Phase 2: Triton Kernel + QJL - COMPLETE
- Fused attention kernel operating directly on uint8 key indices
- QJL 1-bit error correction (unbiased inner product estimator)
- Triton compiled and tested on GB10 sm_121
- 140 total tests passing
- Deep red-team audit: 3 parallel reviewers, all findings addressed

### Phase 3: Model Loading + Demo - IN PROGRESS
- Pivoted from Qwen3.5-122B (hybrid Mamba cache incompatible)
- Selected Qwen3-32B: dense, standard attention, 64 layers, 64GB FP16
- Downloading model (~64GB)
- Next: load model, wire TurboQuantCache, benchmark context scaling

### Phase 4: Autoresearch Optimization - PLANNED
- Angle 6: autonomous parameter search (bit widths, codebook config, QJL)
- 5-minute budget per experiment, ~100 overnight on GB10
- Apply winning config to production server

---

## KV Cache Math (Qwen3-32B)

| Context | FP16 KV Cache | TurboQuant 4-bit | Fits 128GB? |
|---------|--------------|-----------------|-------------|
| 32K | 5.4 GB | 1.4 GB | Both fit |
| 128K | 21.5 GB | 5.4 GB | Both fit |
| 512K | 85.9 GB | 21.5 GB | TQ only |
| 1M | 171.8 GB | 43.0 GB | TQ only |

Model weights: ~64GB FP16. Total with TurboQuant at 1M context: ~107GB.
