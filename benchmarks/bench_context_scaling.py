"""Context-Scaling Benchmark: TurboQuant vs Baseline on Qwen3-32B.

Safe version with OOM prevention:
- Checks available VRAM before each test
- Predicts KV cache size mathematically before allocating
- Skips tests that would exceed memory budget
- Drops page caches between runs

Usage:
    PYTHONPATH=. TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
        python benchmarks/bench_context_scaling.py
"""

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from turboquant.cache import TurboQuantCache

MODEL_ID = os.environ.get("TURBOQUANT_MODEL", "Qwen/Qwen3-32B")
NUM_BITS = int(os.environ.get("TURBOQUANT_BITS", "4"))
GEN_TOKENS = 10
VRAM_BUDGET_GB = 120  # Leave 8GB headroom on 128GB GPU
RAM_FLOOR_GB = 20  # Never let free RAM drop below this

# Qwen3-32B: 64 layers, 8 KV heads, head_dim=128
# KV per token = 2 * 64 * 8 * 128 * 2 bytes = 262,144 bytes = 0.26 MB
# With TurboQuant 4-bit: indices are uint8 (1 byte) + norms (4 bytes per vec)
KV_BYTES_PER_TOKEN = 2 * 64 * 8 * 128 * 2  # FP16 baseline
KV_BYTES_PER_TOKEN_TQ = 2 * 64 * 8 * 128 * 1 + 2 * 64 * 8 * 4  # uint8 + norms

CONTEXT_LENGTHS = [1024, 4096, 16384, 32768, 65536, 131072, 262144, 524288]


def get_free_ram_gb():
    """Get free system RAM in GB."""
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    return 0


def drop_caches():
    """Drop page caches to free RAM."""
    try:
        subprocess.run(
            ["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
            check=True, capture_output=True, timeout=10,
        )
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(1)


def predict_vram(model_gb, ctx_len, turboquant=False):
    """Predict total VRAM needed for a given context length."""
    if turboquant:
        kv_gb = ctx_len * KV_BYTES_PER_TOKEN_TQ / 1e9
    else:
        kv_gb = ctx_len * KV_BYTES_PER_TOKEN / 1e9
    overhead_gb = 2.0  # buffers, activations, etc.
    return model_gb + kv_gb + overhead_gb


def safe_inference(model, tokenizer, ctx_len, use_turboquant=False, model_gb=0):
    """Run inference with pre-flight safety checks."""
    predicted = predict_vram(model_gb, ctx_len, use_turboquant)
    mode = f"TQ{NUM_BITS}" if use_turboquant else "BL"

    if predicted > VRAM_BUDGET_GB:
        return {
            "context_length": ctx_len,
            "mode": mode,
            "status": "SKIP_PREDICTED_OOM",
            "predicted_vram_gb": round(predicted, 1),
            "reason": f"Predicted {predicted:.1f}GB > budget {VRAM_BUDGET_GB}GB",
        }

    free_ram = get_free_ram_gb()
    if free_ram < RAM_FLOOR_GB:
        drop_caches()
        free_ram = get_free_ram_gb()
        if free_ram < RAM_FLOOR_GB:
            return {
                "context_length": ctx_len,
                "mode": mode,
                "status": "SKIP_LOW_RAM",
                "free_ram_gb": round(free_ram, 1),
            }

    # Build input tokens
    base_text = "The quick brown fox jumps over the lazy dog. " * 100
    tokens = tokenizer.encode(base_text)
    repeated = (tokens * ((ctx_len // len(tokens)) + 1))[:ctx_len]
    input_ids = torch.tensor([repeated], device="cuda")
    actual_len = input_ids.shape[1]

    cache = TurboQuantCache(num_bits=NUM_BITS) if use_turboquant else None
    gen_kwargs = {"max_new_tokens": GEN_TOKENS, "do_sample": False}
    if use_turboquant:
        gen_kwargs["past_key_values"] = cache
        gen_kwargs["use_cache"] = True

    torch.cuda.reset_peak_memory_stats()

    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            output = model.generate(input_ids, **gen_kwargs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        generated = output.shape[1] - actual_len
        peak = torch.cuda.max_memory_allocated() / 1e9

        result = {
            "context_length": actual_len,
            "mode": mode,
            "status": "OK",
            "generated_tokens": generated,
            "total_time_s": round(elapsed, 2),
            "tokens_per_sec": round(generated / max(elapsed, 0.01), 1),
            "peak_vram_gb": round(peak, 2),
            "predicted_vram_gb": round(predicted, 1),
        }

        if use_turboquant and cache:
            usage = cache.memory_usage()
            result["compression_ratio"] = round(usage["compression_ratio"], 2)

        return result

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        gc.collect()
        return {
            "context_length": actual_len,
            "mode": mode,
            "status": "OOM",
            "predicted_vram_gb": round(predicted, 1),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }
    finally:
        del input_ids
        if "output" in dir():
            del output
        del cache
        torch.cuda.empty_cache()
        gc.collect()


def main():
    print(f"=== Context-Scaling Benchmark (Safe Mode) ===")
    print(f"Model: {MODEL_ID}")
    print(f"VRAM budget: {VRAM_BUDGET_GB} GB (of 128 GB)")
    print(f"RAM floor: {RAM_FLOOR_GB} GB")
    print(f"KV/token baseline: {KV_BYTES_PER_TOKEN/1e3:.1f} KB")
    print(f"KV/token TQ{NUM_BITS}: {KV_BYTES_PER_TOKEN_TQ/1e3:.1f} KB")
    print()

    # Prepare GPU
    drop_caches()

    # Load model
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", trust_remote_code=True,
        torch_dtype=torch.float16, low_cpu_mem_usage=True,
    )
    model.eval()

    model_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Model: {model_gb:.1f} GB | Available: {VRAM_BUDGET_GB - model_gb:.1f} GB for KV")
    print()

    all_results = []

    # Baseline
    print("--- BASELINE ---")
    print(f"{'Context':>10} | {'Status':>8} | {'Predicted':>10} | {'Actual':>10} | {'tok/s':>7} | {'Time':>8}")
    print("-" * 70)

    baseline_oom_at = None
    for ctx in CONTEXT_LENGTHS:
        drop_caches()
        r = safe_inference(model, tokenizer, ctx, use_turboquant=False, model_gb=model_gb)
        all_results.append(r)

        status = r["status"]
        pred = f"{r.get('predicted_vram_gb', 0):.1f}GB"
        actual = f"{r.get('peak_vram_gb', 0):.1f}GB" if status == "OK" else "---"
        tps = f"{r.get('tokens_per_sec', 0):.1f}" if status == "OK" else "---"
        tm = f"{r.get('total_time_s', 0):.1f}s" if status == "OK" else "---"
        print(f"{ctx:>10} | {status:>8} | {pred:>10} | {actual:>10} | {tps:>7} | {tm:>8}")

        if status in ("OOM", "SKIP_PREDICTED_OOM") and baseline_oom_at is None:
            baseline_oom_at = ctx

    # TurboQuant
    print()
    print(f"--- TURBOQUANT {NUM_BITS}-bit ---")
    print(f"{'Context':>10} | {'Status':>8} | {'Predicted':>10} | {'Actual':>10} | {'tok/s':>7} | {'Time':>8} | {'Compress':>8}")
    print("-" * 85)

    tq_oom_at = None
    for ctx in CONTEXT_LENGTHS:
        drop_caches()
        r = safe_inference(model, tokenizer, ctx, use_turboquant=True, model_gb=model_gb)
        all_results.append(r)

        status = r["status"]
        pred = f"{r.get('predicted_vram_gb', 0):.1f}GB"
        actual = f"{r.get('peak_vram_gb', 0):.1f}GB" if status == "OK" else "---"
        tps = f"{r.get('tokens_per_sec', 0):.1f}" if status == "OK" else "---"
        tm = f"{r.get('total_time_s', 0):.1f}s" if status == "OK" else "---"
        comp = f"{r.get('compression_ratio', 0):.1f}x" if status == "OK" else "---"
        print(f"{ctx:>10} | {status:>8} | {pred:>10} | {actual:>10} | {tps:>7} | {tm:>8} | {comp:>8}")

        if status in ("OOM", "SKIP_PREDICTED_OOM") and tq_oom_at is None:
            tq_oom_at = ctx

    # Summary
    print()
    print("=== SUMMARY ===")
    print(f"Model VRAM: {model_gb:.1f} GB")
    print(f"Baseline OOMs at: {baseline_oom_at or 'never'} tokens")
    print(f"TurboQuant OOMs at: {tq_oom_at or 'never'} tokens")
    if baseline_oom_at and tq_oom_at:
        print(f"TurboQuant extends context: {tq_oom_at / baseline_oom_at:.1f}x")
    elif baseline_oom_at and not tq_oom_at:
        max_ctx = CONTEXT_LENGTHS[-1]
        print(f"TurboQuant extends context: >{max_ctx / baseline_oom_at:.1f}x (baseline OOMs at {baseline_oom_at}, TQ handles {max_ctx}+)")

    # Save
    output = {
        "model": MODEL_ID,
        "model_vram_gb": round(model_gb, 2),
        "num_bits": NUM_BITS,
        "vram_budget_gb": VRAM_BUDGET_GB,
        "baseline_oom_at": baseline_oom_at,
        "tq_oom_at": tq_oom_at,
        "results": all_results,
    }
    out_path = Path("results/benchmarks/context-scaling.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
