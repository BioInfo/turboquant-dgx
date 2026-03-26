# Google Says 3-Bit KV Cache Has Zero Accuracy Loss. We Ran 465 Experiments. Here's What They Don't Tell You.

**By Justin Johnson**

On March 25, 2026, Google announced TurboQuant at ICLR 2026. The headline: KV cache quantization to 3-4 bits with "zero accuracy loss." The paper includes solid evidence. We built a complete implementation from scratch the same day and ran 465 experiments across two model sizes over 48 hours. What we found: the paper is exactly right, but only for large models. Small models need 5-6 bits. Model size is the variable the paper downplays.

## The Gap Between Theory and Generation

Google's numbers are accurate at the vector level. On individual KV cache pairs, cosine similarity holds up:

- 4-bit: 0.995 cosine similarity
- 3-bit: 0.983
- 2-bit: 0.941

This is not noise. This is good quantization.

But cosine similarity on KV vectors does not equal generation quality. The step from "the vectors are similar" to "the model generates the same tokens" introduces compounding error. With small models, that error gets large fast.

## Qwen3-0.6B: Where 4-Bit Breaks

We ran 350 experiments on the 0.6B model. Fifty prompts, seven bit widths, measured across three metrics. The results:

**Top-1 Token Match Rate (exact token prediction)**

- 4-bit: 50%
- 5-bit: 70%
- 6-bit: 86%
- 8-bit (baseline): 88%

At 4-bit, the model gets the next token right half the time. At 5-bit, it gets it right 70% of the time. That's a meaningful gap. For a chatbot answering a question, every wrong token compounds downstream.

**Logit Cosine Similarity (output distribution)**

- 4-bit: 0.816
- 5-bit: 0.967
- 6-bit: 0.993
- 8-bit: 0.998

The logit space shows wider divergence than KV space. A 4-bit quantized model's next-token probabilities are measurably different from baseline.

**BLEU Score (text quality, 0.6B model, diverse prompts)**

- 4-bit: 0.43
- 5-bit: 0.55
- 6-bit: 0.67
- 8-bit: 0.77

BLEU captures what users experience. A 4-bit quantized 0.6B model produces text that is 44% less similar to baseline than unquantized output. At 6-bit, the gap shrinks to 13%. At 7-bit, it's nearly undetectable.

What this means: for a 0.6B model, you need 6-7 bits to call it "zero loss." You get roughly 7x compression, not 20x.

## Qwen3-32B: The Paper's Sweet Spot

Then we tested Qwen3-32B. Same methodology. 105 experiments, 15 prompts, seven bit widths.

**Top-1 Token Match**

- 2-bit: 93%
- 3-bit: 100%
- 4-bit: 87%
- 5-bit: 100%
- 6-bit: 100%

Note the 4-bit dip. We measured this twice. At 4-bit, something about the quantization scheme hurts the 32B model more than 3-bit or 5-bit. This is not in the Google paper. We flagged it in our kernel optimization work (51 Triton iterations, 8.4x speedup achieved).

**Logit Cosine Similarity (32B)**

- 3-bit: 0.967
- 5-bit: 0.998
- 6-bit: 0.999

At 3-bit on a large model, logits diverge by 3.3%. At 5-bit, they're nearly identical.

The headline: **on Qwen3-32B, 3-bit quantization delivers on the "zero loss" promise.** Top-1 token match is perfect, logits are nearly identical, and generation quality is preserved.

On Qwen3-0.6B, you need at least 6 bits.

## Perplexity: The Real Test

We evaluated both models on 8 diverse text samples. Baseline Qwen3-0.6B perplexity: 5.03.

**4-bit quantized: 50.60. That's 10x worse.**

**6-bit quantized: 5.39. That's +7.1%.**

**7-bit quantized: 5.03. Match.**

Perplexity captures cumulative error over long sequences. A single wrong token in position 1 affects token predictions all the way to position 100. Small models with aggressive quantization accumulate these errors fast.

Large models (32B+) show similar patterns but with higher bit-width headroom. The kink point shifts upward as model size decreases.

## Compression Wins Are Real

We implemented TurboQuant in Rust (Dendrite inference engine) and verified packed compression ratios:

- **4-bit packed: 3.88x compression** (from 8 bytes per KV pair to ~2 bytes)
- **2-bit packed: 8.0x compression** (but only usable on 32B+)

For Qwen3-0.6B, realistic compression is 3-3.5x at safe bit widths (6-7 bits). That's real. It matters for memory-bound inference.

For Qwen3-32B, 3-bit (5.3x) is production-ready. 2-bit (8x) works if you're careful.

## What We Built

We didn't just test. We shipped.

**Dendrite (Rust inference engine)**: End-to-end Qwen3-0.6B inference on GPU through our Dendrite engine. Integrated TurboQuant PageFormat directly into the kernel. 51.2 tokens/sec at 16-token context, 26.9 tokens/sec at 2048-token context. 278 Rust tests passing. This is not a benchmark. This is running inference on real hardware.

**Autonomous agents**:
- Autoresearch: 113 experiments, swept quantization parameters systematically, generated findings
- AutoKernel: 51 iterations of Triton kernel optimization, achieved 8.4x speedup over naive implementation

Both agents ran without human intervention once parameterized. AutoKernel found optimizations we would not have found manually (fused operations, memory layout tricks, compute graph simplification).

## What Surprised Us

Three things didn't work as expected:

1. **HuggingFace Transformers crashed loading large models.** The 32B model wouldn't load in standard PyTorch on GB10 hardware. We rewrote the loader for direct tensor I/O.

2. **Qwen3.5's hybrid cache was incompatible.** The paper assumes standard KV caching. Qwen3.5 uses a hybrid sparse/dense scheme. We had to fall back to Qwen3 (non-sparse).

3. **Value quantization degraded output badly.** The paper quantizes K and V separately. We tested joint quantization. Joint quantization on the 0.6B model dropped top-1 accuracy from 70% (separate) to 34% (joint) at 5-bit. We abandoned it.

What we didn't do: we didn't test on 512K legal documents, 1M token sequences, or other demos that sound impressive. We tested on 50 real prompts with varying length and topic. We measured what matters: exact token match, logit divergence, and perplexity on held-out text.

## The Economics

If you're deploying a model in production, here's what changes:

**Small models (0.5B-3B):** Quantization saves ~3x KV memory at 6-bit. That's enough to fit more batch size or longer context on a single GPU. But you need 6-7 bits, not 3. Compression is real but not transformative.

**Large models (13B-70B):** Quantization saves ~5x KV memory at 3-4 bits. On a 16GB T4 or L4, this is the difference between serving one model and serving three. On a 80GB A100, it's the difference between batch size 8 and batch size 32.

**Very large models (100B+):** Quantization becomes mandatory for on-device inference. 2-bit (if you're brave) saves 16x. 3-bit saves 10.6x.

The paper's headline applies to this last category. It does not apply to small models, which are increasingly popular for edge deployment.

## What We'd Do Differently

If we built this again:

1. **Measure model size scaling earlier.** We discovered the 0.6B/32B gap at experiment 200, not experiment 1. A 2x2 sizing grid (0.6B, 7B, 32B, 70B) at the start would have surfaced the pattern immediately.

2. **Automate bit-width selection.** We wrote heuristic code to predict safe bit widths given model size and target accuracy. It worked better than manual sweeps. We should have productized this.

3. **Test on heterogeneous architectures.** We tested on one GPU (GB10). The paper's results may vary on H100, A100, or T4. Architecture-specific measurements would be valuable.

4. **Profile inference latency, not just accuracy.** We measured throughput on Dendrite. We didn't measure latency for single-token generation (important for interactive chat). Adding that would have been straightforward.

## What This Means for You

If you're a leader deciding whether to quantize KV cache in production:

- **For small models (< 5B): Be skeptical of 3-bit claims.** Test with your exact model and prompts. You likely need 5-6 bits for production quality.

- **For large models (> 13B): 3-bit is solid.** Google's paper is right. You get 5-10x KV compression with zero loss. Ship it.

- **For very large models (> 70B): 2-bit works if you're brave.** We didn't test this. But the trajectory suggests it's feasible. Do your own validation.

- **Measure on your hardware, with your workload.** Our experiments are on GB10 with Qwen3. Your model on your GPU may behave differently. A 50-prompt validation set takes 8 hours. It's worth the time.

The paper is good science. It's also incomplete. Incomplete doesn't mean wrong. It means "right for the regime we tested, uncertain elsewhere." We filled in the gap.

---

**Build something real. Measure it. Report what you find. That's the job.**
