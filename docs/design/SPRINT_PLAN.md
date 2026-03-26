# TurboQuant Sprint Plan: Ship by Tomorrow

**Window**: Google announced TurboQuant March 25. Interest decays fast. Ship by March 27.

## Track 1: Fix Compression (Tonight, 2-3 hours)

The problem: our cache dequantizes keys to fp16 for standard attention,
negating compression. The fix: make the Triton kernel the PRIMARY path
so dequantized fp16 keys are NEVER materialized in the cache.

### Step 1: Restructure TurboQuantCache to never store fp16 keys
- `update()` stores ONLY uint8 indices + norms (no dequantize call)
- Add `get_full_keys()` method that dequantizes on-demand (for compatibility)
- Memory savings are now real: uint8 (1 byte) vs fp16 (2 bytes) per element

### Step 2: Fix Triton kernel speed
- Replace the 16-iteration gather loop with a shared memory lookup table
- Codebook is only 16 floats, fits easily in shared memory
- Use `tl.load` with computed offsets instead of conditional loop

### Step 3: Measure real compression and speed
- Run on Qwen3-0.6B (safe, no OOM)
- Report: actual VRAM reduction, actual speed vs baseline

## Track 2: Dendrite Integration (Tonight, 2-3 hours, parallel with Track 1)

### Step 1: Add TurboQuant block format to dendrite-core
- New `BlockFormat::TurboQuant4Bit` in cache/block.rs
- Store uint8 indices + norms per PagedAttention block
- Codebook shared globally in Engine config

### Step 2: Wire into attention path
- When block format is TurboQuant, use quantized attention
- Can use CUDA/cudarc or call our Triton kernel via FFI

### Step 3: Benchmark in Dendrite
- Load TinyLlama (already working in Dendrite)
- Compare: FP16 blocks vs TurboQuant blocks
- Measure: block memory, fork cost, attention speed

## Track 3: Autoresearch (Overnight, runs autonomously)

### Setup (30 min, before bed)
- Create Angle 6 in autoresearch with TurboQuant search space
- Agent explores: bit widths, codebook config, K-only vs K+V, per-layer
- Model: Qwen3-0.6B (fast iteration, same model family)
- Metrics: cosine_sim, throughput, VRAM
- Launch: ~100 experiments over 8 hours

### Morning Review (30 min)
- Analyze results, find winning config
- Apply to production code
- Generate charts for blog

## Track 4: AutoKernel (Can run parallel with autoresearch overnight)

### Setup (30 min)
- Point AutoKernel at turboquant/kernels/attention.py
- Benchmark harness: correctness + speed
- Let it optimize the gather loop overnight

### Morning Review (30 min)
- Evaluate optimized kernel
- If faster, swap in
- Generate before/after comparison

## Track 5: Blog (Morning, 2-3 hours)

### Write-up
- Whatever worked, write about it honestly
- "Easy to hype these technologies, harder to realize them in the wild"
- Include: what the paper claims, what we measured, what we learned
- Charts from autoresearch + AutoKernel results
- Dendrite integration angle (our engine, our story)

### Timeline

| Time | Action |
|------|--------|
| Now | Fix compression (Track 1 Step 1-2) |
| +1hr | Fix Triton kernel speed |
| +2hr | Dendrite integration starts |
| +3hr | Autoresearch + AutoKernel setup |
| Sleep | Agents run overnight (~100 experiments each) |
| Morning | Review results, apply findings |
| +1hr | Run final benchmarks with winning configs |
| +2hr | Write blog |
| +3hr | Publish |
