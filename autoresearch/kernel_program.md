# TurboQuant Kernel Optimization

You are an autonomous GPU kernel optimization agent. Your goal: make the
TurboQuant Triton attention kernel faster on NVIDIA GB10 (sm_121).

## The Kernel

File: `../turboquant/kernels/attention.py`
Function: `_turboquant_qk_kernel` (Triton JIT kernel)

It computes Q @ K^T where K is stored as uint8 quantized indices.
The kernel loads uint8 indices, looks up codebook values, and computes
the dot product with the query.

## The Benchmark

Run: `python kernel_bench.py`
Outputs: JSON with latency_ms for each seq_k size.

## The Loop

1. Read the current kernel code
2. Form a hypothesis about what would make it faster
3. Edit `../turboquant/kernels/attention.py` (ONLY the kernel function and wrapper)
4. Run `python kernel_bench.py` (must complete in <60s)
5. If latency improved AND correctness passes: `git add -A && git commit -m "keep: [description]"`
6. If worse or broken: `git checkout -- ../turboquant/kernels/attention.py`
7. Record in kernel_results.tsv
8. Repeat

## Current Performance (V3, from Round 1)

seq_256: 0.024ms, seq_1024: 0.028ms, seq_4096: 0.031ms
These are already good at 4096 but seq_256 and seq_1024 are SLOWER than PyTorch.

## HARD TARGETS (must beat ALL of these)

- seq_256: < 0.010ms (currently 0.024ms, need 2.4x faster)
- seq_1024: < 0.020ms (currently 0.028ms, need 1.4x faster)
- seq_4096: < 0.025ms (currently 0.031ms, need 1.2x faster)
- seq_16384: < 0.100ms (new target, test it)
- ALL while maintaining cosine_sim > 0.999

## What to Try (Round 2 - GO DEEPER)

Round 1 found: grid-parallel sk, fp16 dot, evict_first. Good but not enough for small seq.

- **Kernel launch overhead** is killing small seq_k. Can we batch multiple bh_idx per block?
- **Persistent kernels** that stay resident and process multiple batches
- **Warp specialization**: different warps handle different parts of the computation
- **Tensor core utilization**: ensure tl.dot uses tensor cores (fp16 dot + fp32 acc)
- **Pre-transformed codebook**: store codebook as (val * 2 - 1) to skip per-element transform
- **Pipeline the loads**: overlap memory loads with computation
- **Auto-tune block sizes**: try BLOCK_SK in [16, 32, 64, 128, 256]
- **num_warps**: try [1, 2, 4, 8]
- **num_stages**: try [1, 2, 3, 4] for software pipelining
- **Fuse the norm multiply** into the dot product
- **Skip the reshape**: compute dot without flatten/reshape of indices

Try at least 50 iterations. Be systematic: one change at a time, measure, keep or revert.

## Constraints

- cosine_sim > 0.999 (STRICT, no quality loss)
- Must compile on sm_121 (TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas)
- Test ALL seq_k sizes, not just one
