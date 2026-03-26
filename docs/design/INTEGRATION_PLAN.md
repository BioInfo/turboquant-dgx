# TurboQuant + Dendrite Integration Plan

## Why This Changes Everything

Instead of fighting HuggingFace transformers (which OOMs on every large model load),
we integrate TurboQuant into **Dendrite**, our own inference engine built in Rust.

### The Story (for the blog)

"We built an inference engine (Dendrite) with O(1) fork for tree reasoning.
Google released TurboQuant. We integrated it. Now our engine runs 4x longer
contexts AND branches 4x more cheaply. Here's how."

### Why Dendrite > HF Transformers for This Demo

| Problem | HF Transformers | Dendrite |
|---------|----------------|----------|
| Loading 64GB model on 119GB RAM | OOM crash | Memory-mapped, incremental |
| KV cache management | Grow-forever tensor | PagedAttention blocks |
| TurboQuant integration point | Monkey-patch DynamicCache | First-class block format |
| Fork/branching | Not supported | O(1) with CoW |
| Blog narrative | "We patched someone else's code" | "We extended our own engine" |

## Integration Architecture

```
Dendrite's PagedAttention Block (today):
  [16 tokens * num_heads * head_dim * fp16] = large block

With TurboQuant:
  [16 tokens * num_heads * head_dim * uint8] + norms = 4x smaller block
  + rotation matrix per layer (one-time cost, tiny)
  + codebook (16 centroids, shared globally)
```

### What to Build

1. **TurboQuant block format** in dendrite-core/cache/block.rs
   - New BlockFormat::TurboQuant { num_bits: u8 }
   - Store uint8 indices + fp16 norms per block
   - Codebook stored once in Engine config

2. **Quantized attention kernel** in dendrite-ffi/
   - Adapt our Triton kernel to FlashInfer's paged attention interface
   - Or: implement directly in CUDA via cudarc

3. **Benchmark**: Fork cost with TurboQuant blocks vs FP16 blocks
   - CoW fork should be even faster (smaller blocks to reference)
   - Memory per branch should be ~4x lower

## Immediate Action (No Dendrite Changes Needed)

For the blog benchmarks RIGHT NOW, we can demonstrate TurboQuant
independently using a **safe benchmark approach**:

1. Load a smaller model (Qwen3-4B) that fits easily in RAM
2. Simulate long contexts by measuring KV cache memory scaling
3. Show the math + measured compression ratios
4. Project to Qwen3-32B based on verified per-token numbers

This avoids the OOM crashes while giving us real data.

## Longer Term

Phase 4: Autoresearch optimizes TurboQuant params
Phase 5: AutoKernel optimizes the Triton kernel
Phase 6: Integrate TurboQuant block format into Dendrite's Rust codebase
Phase 7: Run Qwen3-32B through Dendrite + TurboQuant (no HF dependency)
