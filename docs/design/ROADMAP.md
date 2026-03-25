# TurboQuant Roadmap

## Completed

### Phase 1: Core Library
- Lloyd-Max codebook (Beta distribution, 300 iterations, disk-cached)
- PolarQuant (QR rotation, per-coordinate scalar quantization)
- TurboQuantCache (drop-in HF DynamicCache replacement)
- 76 tests, 3x red-team audited
- Verified: 4-bit=0.995, 3-bit=0.983, 2-bit=0.941 cosine similarity

### Phase 2: Triton Kernel + QJL
- Fused attention operating directly on uint8 key indices
- QJL 1-bit error correction (unbiased inner product estimator)
- Triton compiled on GB10 sm_121 (requires system ptxas)
- 140 total tests, deep red-team audited

### Phase 3: Model Demo (in progress)
- Target: Qwen3-32B (dense, 64 layers, standard attention)
- Demo: 512K context OOMs normally; TurboQuant enables 1M+ tokens
- Server: FastAPI with OpenAI-compatible API

---

## Phase 4: Autoresearch Quantization Discovery

**Goal**: Let an autonomous agent find the optimal TurboQuant configuration by running 200+ experiments overnight on GB10.

**Duration**: 48 hours (setup: 1h, agent run: 44h, analysis: 3h)

**Search space**:

| Parameter | Values | Notes |
|-----------|--------|-------|
| bit_width | 1, 2, 3, 4 | Dominant lever (expect 70%+ of improvement) |
| codebook_iterations | 50, 100, 200, 300 | Diminishing returns past 200 |
| rotation_strategy | random_qr, learned, pca | Random is baseline |
| qjl_enabled | true, false | Essential at 2-bit, optional at 4-bit |
| qjl_projection_dim | 32, 64, 128, 256 | Higher = better correction, more memory |
| per_layer_bits | uniform, mixed_4_2, mixed_4_3 | Critical layers 4-bit, others 2-bit |
| value_quantization | off, same_bits, half_bits | Currently only keys are quantized |

**Metrics** (evaluated per experiment, 5-minute budget):
- `val_bpb` - validation bits per byte (lower = better quality)
- `cosine_sim` - KV cache fidelity
- `tokens_per_sec` - inference speed
- `peak_vram_mb` - memory usage

**Infrastructure**:
- Reuse autoresearch framework from Angle 5 (Blackwell Discovery)
- `prepare.py`: Load Qwen3-32B tokenizer + small eval dataset (read-only)
- `infer.py`: Load model + TurboQuant with configurable params (agent-mutable)
- `program.md`: Agent guidance (modify infer.py, benchmark, keep/discard)
- Results: `results.tsv` + git history

**Expected discoveries** (based on Angle 5 patterns):
- Bit width selection will be the dominant lever
- Per-layer mixed precision viable (attention-heavy layers need more bits)
- QJL correction unnecessary at 4-bit but essential at 2-bit
- Value quantization provides modest additional savings
- Optimal codebook iterations plateau at 150-200

**Output**: Pareto frontier (quality vs speed vs memory), waterfall chart showing contribution of each parameter, optimal config applied to production server.

---

## Phase 5: AutoKernel Optimization

**Goal**: Use RightNow-AI/autokernel to autonomously optimize our Triton attention kernel for 2-4x speedup.

**Duration**: 32 hours (setup: 2h, agent run: 28h, validation: 2h)

**Known bottleneck**: The manual centroid gather loop in `kernels/attention.py` iterates over all centroids (16 for 4-bit) per element. This is 16x more work than a direct lookup.

**What the agent would explore**:

1. **Vectorized centroid loads** (experiments 1-30)
   - Replace loop with CUDA vector gather operations
   - Target: 2x speedup on centroid lookup path

2. **Shared memory optimization** (experiments 31-50)
   - Cache codebook in shared memory (16 centroids * 4 bytes = 64 bytes)
   - Cache query block to reduce global memory reads
   - Target: 10-15% additional speedup

3. **Block size sweeps** (experiments 51-80)
   - BLOCK_SQ, BLOCK_SK, BLOCK_D combinations
   - Occupancy vs latency tradeoffs specific to GB10 sm_121
   - Target: find optimal config for Blackwell cache hierarchy

4. **Mixed precision paths** (experiments 81-100)
   - fp8 for centroid storage, expand to fp16 for dot product
   - Target: 20% bandwidth reduction

**Validation**: Every kernel modification must pass cosine_sim >= 0.9999 vs baseline. Automated regression testing on every commit.

**Output**: Optimized `kernels/attention_v2.py`, benchmark comparison, kernel optimization report.

---

## Phase 6+: Future Work

### 6A. vLLM Integration (1-2 weeks)
Patch vLLM's KV cache manager to use TurboQuantCache natively. This enables:
- Production-grade serving with continuous batching
- PagedAttention + TurboQuant (compound memory savings)
- Drop-in replacement for existing vLLM deployments

### 6B. Multi-Model Validation (1 week)
Test TurboQuant on Llama 4, Gemma 3, Mistral v3 to prove model-agnostic approach. Different architectures have different KV cache patterns; some may benefit more than others.

### 6C. Value Quantization (1 week)
Currently only keys are quantized. Extending to values doubles the compression. The challenge: value quantization error compounds differently through softmax weighting. Needs careful quality validation.

### 6D. Streaming Quantization for Ultra-Long Context
For 1M+ token contexts, quantize KV cache in chunks as it grows rather than all at once. Enables infinite-context inference with bounded memory.

### 6E. Weight + KV Cache Combined Quantization
GPTQ/AWQ weight quantization + TurboQuant KV cache quantization together. A 72B model with 4-bit weights (~40GB) + 4-bit KV cache could fit a 1M context in 128GB.

### 6F. Production Deployment
Kubernetes manifests, autoscaling based on request queue depth, SLO tracking (p99 latency, memory utilization), cost optimization.

---

## Blog Series Plan

| Post | Title | Phase | Status |
|------|-------|-------|--------|
| 1 | Running Qwen3-32B at 1M Tokens: TurboQuant on DGX Spark | 1-3 | Drafting |
| 2 | Autonomous Quantization: What 200 Experiments Revealed | 4 | Planned |
| 3 | LLM Agents as Kernel Engineers: AutoKernel on TurboQuant | 5 | Planned |
| 4 | TurboQuant in Production: vLLM Integration | 6A | Planned |

**Whitepaper**: "From ICLR Paper to Production in 48 Hours: Autonomous ML Systems"
- Combines all phases into a single narrative
- Positions as case study in agent-driven ML engineering
- Target: NVIDIA blog + ArXiv supplement
