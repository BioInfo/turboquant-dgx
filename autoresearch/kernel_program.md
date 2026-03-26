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

## What to Try

- Block size tuning (BLOCK_SQ, BLOCK_SK, BLOCK_D)
- Number of warps
- Shared memory for codebook
- Vectorized loads (load4 for uint8)
- Loop unrolling hints
- Different accumulation strategies
- Pre-compute codebook * 2 - 1 (avoid per-element multiply)
- Register pressure optimization

## Constraints

- Must produce identical output to baseline (cosine_sim > 0.9999)
- Must compile on sm_121 (TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas)
- Target: seq_k=4096 latency improvement
