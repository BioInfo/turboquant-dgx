"""Safe Context-Scaling Benchmark using Qwen3-0.6B.

Measures ACTUAL KV cache memory at increasing context lengths,
then projects to larger models (Qwen3-32B, 72B) mathematically.

This approach:
- Uses a tiny model that fits easily (< 2GB)
- Measures real compression ratios (not theoretical)
- Scales the measured ratios to larger models
- Never risks OOM

Usage:
    PYTHONPATH=. python benchmarks/bench_safe_scaling.py
"""

import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from turboquant.cache import TurboQuantCache

MODEL_ID = "Qwen/Qwen3-0.6B"

# Model configs for projection
MODEL_CONFIGS = {
    "Qwen3-0.6B": {"layers": 28, "kv_heads": 2, "head_dim": 64, "vram_gb": 1.2},
    "Qwen3-4B": {"layers": 36, "kv_heads": 8, "head_dim": 128, "vram_gb": 8.0},
    "Qwen3-32B": {"layers": 64, "kv_heads": 8, "head_dim": 128, "vram_gb": 64.0},
}

# Safe context lengths for 0.6B model (KV cache < 5GB even at 256K)
CONTEXT_LENGTHS = [512, 2048, 8192, 32768, 65536]


def measure_kv_memory(model, tokenizer, ctx_len, use_turboquant=False, num_bits=4):
    """Measure actual KV cache memory at a given context length."""
    base_text = "The quick brown fox jumps over the lazy dog. " * 200
    tokens = tokenizer.encode(base_text)
    repeated = (tokens * ((ctx_len // len(tokens)) + 1))[:ctx_len]
    input_ids = torch.tensor([repeated], device="cuda")
    actual_len = input_ids.shape[1]

    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()

    cache = TurboQuantCache(num_bits=num_bits) if use_turboquant else None
    gen_kwargs = {"max_new_tokens": 5, "do_sample": False}
    if use_turboquant:
        gen_kwargs["past_key_values"] = cache
        gen_kwargs["use_cache"] = True

    t0 = time.perf_counter()
    with torch.no_grad():
        output = model.generate(input_ids, **gen_kwargs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    mem_after = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()
    kv_bytes = mem_after - mem_before
    generated = output.shape[1] - actual_len

    result = {
        "context_length": actual_len,
        "kv_cache_mb": round(kv_bytes / 1e6, 2),
        "kv_per_token_bytes": round(kv_bytes / actual_len, 1) if actual_len > 0 else 0,
        "peak_vram_mb": round(peak / 1e6, 2),
        "time_s": round(elapsed, 2),
        "tokens_per_sec": round(generated / max(elapsed, 0.01), 1),
    }

    if use_turboquant and cache:
        usage = cache.memory_usage()
        result["compression_ratio"] = round(usage["compression_ratio"], 2)

    del input_ids, output, cache
    torch.cuda.empty_cache()
    gc.collect()

    return result


def project_to_model(measured_ratio, model_name, ctx_len, gpu_vram_gb=128):
    """Project measured compression to a larger model."""
    cfg = MODEL_CONFIGS[model_name]
    # KV per token in FP16 = 2 (K+V) * layers * kv_heads * head_dim * 2 bytes
    kv_fp16_per_token = 2 * cfg["layers"] * cfg["kv_heads"] * cfg["head_dim"] * 2
    kv_fp16_total_gb = kv_fp16_per_token * ctx_len / 1e9
    kv_tq_total_gb = kv_fp16_total_gb / measured_ratio
    total_fp16 = cfg["vram_gb"] + kv_fp16_total_gb
    total_tq = cfg["vram_gb"] + kv_tq_total_gb
    fits_fp16 = total_fp16 <= gpu_vram_gb
    fits_tq = total_tq <= gpu_vram_gb

    return {
        "model": model_name,
        "context": ctx_len,
        "kv_fp16_gb": round(kv_fp16_total_gb, 1),
        "kv_tq_gb": round(kv_tq_total_gb, 1),
        "total_fp16_gb": round(total_fp16, 1),
        "total_tq_gb": round(total_tq, 1),
        "fits_fp16": fits_fp16,
        "fits_tq": fits_tq,
        "unlocked": not fits_fp16 and fits_tq,
    }


def main():
    print("=== Safe Context-Scaling Benchmark ===")
    print(f"Measuring with: {MODEL_ID} (safe, no OOM risk)")
    print()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", trust_remote_code=True,
        torch_dtype=torch.float16, low_cpu_mem_usage=True,
    )
    model.eval()

    model_vram = torch.cuda.memory_allocated() / 1e6
    print(f"Model VRAM: {model_vram:.0f} MB")
    print()

    # Measure baseline and TurboQuant at each context length
    print("--- MEASURED: KV Cache Memory (Qwen3-0.6B) ---")
    print(f"{'Context':>8} | {'BL KV':>10} | {'TQ4 KV':>10} | {'Compress':>8} | {'BL/tok':>8} | {'TQ/tok':>8}")
    print("-" * 70)

    baseline_results = []
    tq_results = []

    for ctx in CONTEXT_LENGTHS:
        bl = measure_kv_memory(model, tokenizer, ctx, use_turboquant=False)
        tq = measure_kv_memory(model, tokenizer, ctx, use_turboquant=True, num_bits=4)
        baseline_results.append(bl)
        tq_results.append(tq)

        compress = tq.get("compression_ratio", bl["kv_cache_mb"] / max(tq["kv_cache_mb"], 0.01))
        print(
            f"{ctx:>8} | {bl['kv_cache_mb']:>8.1f}MB | {tq['kv_cache_mb']:>8.1f}MB | "
            f"{compress:>7.1f}x | {bl['kv_per_token_bytes']:>6.0f}B | {tq['kv_per_token_bytes']:>6.0f}B"
        )

    # Calculate average compression ratio from measured data
    compress_ratios = [tq.get("compression_ratio", 2.0) for tq in tq_results]
    avg_compress = sum(compress_ratios) / len(compress_ratios)
    print(f"\nMeasured average compression: {avg_compress:.2f}x")

    # Project to larger models
    print()
    print("=== PROJECTED: Qwen3-32B on 128GB GB10 ===")
    print(f"Model weights: {MODEL_CONFIGS['Qwen3-32B']['vram_gb']} GB")
    print(f"Using measured compression: {avg_compress:.2f}x")
    print()
    print(f"{'Context':>10} | {'FP16 KV':>10} | {'TQ4 KV':>10} | {'FP16 Total':>12} | {'TQ4 Total':>12} | {'FP16':>6} | {'TQ4':>6} | {'Unlocked':>8}")
    print("-" * 100)

    projections = []
    target_contexts = [8192, 32768, 65536, 131072, 262144, 524288, 1048576]

    for ctx in target_contexts:
        p = project_to_model(avg_compress, "Qwen3-32B", ctx, gpu_vram_gb=128)
        projections.append(p)

        fp16_status = "OK" if p["fits_fp16"] else "OOM"
        tq_status = "OK" if p["fits_tq"] else "OOM"
        unlocked = "YES" if p["unlocked"] else ""

        print(
            f"{ctx:>10} | {p['kv_fp16_gb']:>8.1f}GB | {p['kv_tq_gb']:>8.1f}GB | "
            f"{p['total_fp16_gb']:>10.1f}GB | {p['total_tq_gb']:>10.1f}GB | "
            f"{fp16_status:>6} | {tq_status:>6} | {unlocked:>8}"
        )

    # Find the crossover points
    bl_max_ctx = max((p["context"] for p in projections if p["fits_fp16"]), default=0)
    tq_max_ctx = max((p["context"] for p in projections if p["fits_tq"]), default=0)

    print()
    print("=== HEADLINE NUMBERS ===")
    print(f"Baseline max context: {bl_max_ctx:,} tokens")
    print(f"TurboQuant max context: {tq_max_ctx:,} tokens")
    if bl_max_ctx > 0:
        print(f"Context extension: {tq_max_ctx / bl_max_ctx:.1f}x")
    print(f"Measured compression ratio: {avg_compress:.2f}x")

    # Save everything
    output = {
        "measurement_model": MODEL_ID,
        "measured_compression_ratio": round(avg_compress, 3),
        "baseline_measurements": baseline_results,
        "turboquant_measurements": tq_results,
        "qwen3_32b_projections": projections,
        "headline": {
            "baseline_max_context": bl_max_ctx,
            "turboquant_max_context": tq_max_ctx,
            "context_extension_factor": round(tq_max_ctx / max(bl_max_ctx, 1), 1),
            "compression_ratio": round(avg_compress, 3),
        },
    }

    out_path = Path("results/benchmarks/context-scaling-safe.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
