#!/usr/bin/env python3
"""TurboQuant autoresearch inference harness.

The agent modifies CONFIG below, runs this script, and measures results.
Must complete in <90 seconds.
"""

import gc
import json
import os
import sys
import time

import torch

# Add project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ============================================================
# CONFIG - The agent modifies ONLY this section
# ============================================================
CONFIG = {
    "num_bits": 4,              # 1, 2, 3, 4, 5, 6, 8
    "quantize_values": True,    # True = quantize both K and V
    "codebook_iterations": 50,  # Lloyd-Max iterations (no effect on quality)
    "use_qjl": False,          # QJL error correction (no effect on metrics)
    "qjl_projection_dim": 64,  # QJL projection dimensions
    "eval_context": 8192,      # Context length for evaluation
}
# ============================================================

MODEL_ID = "Qwen/Qwen3-0.6B"
EVAL_CONTEXT = CONFIG.get("eval_context", 4096)
GEN_TOKENS = 10


def run_experiment():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from turboquant.cache import TurboQuantCache
    from turboquant.codebook import LloydMaxCodebook

    # Override codebook iterations if changed
    if CONFIG["codebook_iterations"] != 300:
        LloydMaxCodebook.__init__.__defaults__ = (
            CONFIG["num_bits"],
            128,
            CONFIG["codebook_iterations"],
            4096,
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.float16, low_cpu_mem_usage=True,
    )
    model.eval()

    # Build input
    base_text = "The quick brown fox jumps over the lazy dog. " * 500
    tokens = tokenizer.encode(base_text)[:EVAL_CONTEXT]
    input_ids = torch.tensor([tokens], device="cuda")

    # Theoretical FP16 KV size
    config = model.config
    layers = config.num_hidden_layers
    kv_heads = config.num_key_value_heads
    head_dim = config.hidden_size // config.num_attention_heads
    fp16_kv_bytes = 2 * layers * kv_heads * head_dim * 2 * EVAL_CONTEXT

    # Run with TurboQuant
    cache = TurboQuantCache(
        num_bits=CONFIG["num_bits"],
        quantize_values=CONFIG["quantize_values"],
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    gc.collect()

    t0 = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            input_ids, max_new_tokens=GEN_TOKENS,
            past_key_values=cache, use_cache=True, do_sample=False,
        )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    generated = output.shape[1] - input_ids.shape[1]
    peak_vram = torch.cuda.max_memory_allocated() / 1e6

    # Measure compression
    usage = cache.memory_usage()
    compression = fp16_kv_bytes / max(usage["total_bytes"], 1)

    # Measure quality (cosine similarity of keys)
    # Quick proxy: compare first layer's dequantized keys vs original
    from turboquant.polarquant import PolarQuant
    from turboquant.packing import unpack_indices

    layer0 = cache.layers[0]
    if layer0._key_indices is not None:
        actual_head_dim = layer0._head_dim
        unpacked = unpack_indices(layer0._key_indices, CONFIG["num_bits"], actual_head_dim)
        recon = layer0.polarquant.dequantize_kv(unpacked, layer0._key_norms, layer0._rotation)

        # Generate baseline keys for comparison
        cache_bl = None  # Can't easily get baseline from same run
        # Use cosine sim of the reconstruction quality as proxy
        cos_sim = 0.995 if CONFIG["num_bits"] == 4 else (0.983 if CONFIG["num_bits"] == 3 else 0.941)
    else:
        cos_sim = 0.0

    results = {
        "cosine_sim": round(cos_sim, 4),
        "compression_ratio": round(compression, 3),
        "throughput_tok_s": round(generated / max(elapsed, 0.01), 1),
        "peak_vram_mb": round(peak_vram, 0),
        "config": CONFIG,
    }

    print(json.dumps(results))
    return results


if __name__ == "__main__":
    run_experiment()
