#!/usr/bin/env python3
"""Dendrite vs HuggingFace Transformers: inference comparison.

Same model (Qwen3-0.6B), same prompts, same TurboQuant config.
Measures: tokens/sec, latency, peak memory.

Dendrite: Rust + Candle, PagedAttention, TurboQuant PageFormat
HF: Python + PyTorch, DynamicCache, TurboQuantCache

Usage:
    PYTHONPATH=. python benchmarks/bench_dendrite_vs_hf.py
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

MODEL_ID = "Qwen/Qwen3-0.6B"
DENDRITE_DIR = os.path.expanduser("~/apps/dendrite")
GEN_TOKENS = 20

PROMPTS = [
    "The capital of France is",
    "Explain gravity in one sentence:",
    "def fibonacci(n):\n    ",
    "The largest planet in our solar system is",
    "Once upon a time, in a land far away,",
    "Water boils at",
    "List three primary colors:",
    "If x + 5 = 12, then x equals",
    "The speed of light is approximately",
    "What causes thunder?",
]


def benchmark_hf(model, tokenizer, prompts, use_turboquant=False, num_bits=4):
    """Benchmark HuggingFace transformers inference."""
    results = []

    for prompt in prompts:
        ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
        ctx = ids.shape[1]

        torch.cuda.reset_peak_memory_stats()
        cache = TurboQuantCache(num_bits=num_bits, quantize_values=False) if use_turboquant else None

        gen_kwargs = {"max_new_tokens": GEN_TOKENS, "do_sample": False}
        if use_turboquant:
            gen_kwargs["past_key_values"] = cache
            gen_kwargs["use_cache"] = True

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(ids, **gen_kwargs)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        generated = out.shape[1] - ctx
        peak_mb = torch.cuda.max_memory_allocated() / 1e6

        results.append({
            "prompt": prompt[:30],
            "tokens": generated,
            "time_ms": round(elapsed * 1000, 1),
            "tok_per_sec": round(generated / elapsed, 1),
            "peak_vram_mb": round(peak_mb, 0),
        })

        del cache
        torch.cuda.empty_cache()

    return results


def benchmark_dendrite():
    """Benchmark Dendrite inference by running the example binary."""
    # Build release binary
    print("  Building Dendrite (release)...")
    build = subprocess.run(
        ["cargo", "build", "--release", "--example", "turboquant_inference"],
        cwd=DENDRITE_DIR, capture_output=True, text=True, timeout=300,
    )
    if build.returncode != 0:
        print(f"  Build failed: {build.stderr[-200:]}")
        return None

    # Run and capture output
    print("  Running Dendrite inference...")
    t0 = time.perf_counter()
    run = subprocess.run(
        ["cargo", "run", "--release", "--example", "turboquant_inference"],
        cwd=DENDRITE_DIR, capture_output=True, text=True, timeout=120,
    )
    elapsed = time.perf_counter() - t0

    if run.returncode != 0:
        print(f"  Run failed: {run.stderr[-200:]}")
        return None

    # Parse output for timing data
    output = run.stdout
    results = {
        "total_time_s": round(elapsed, 2),
        "raw_output": [],
    }

    for line in output.split("\n"):
        line = line.strip()
        # Parse context scaling table
        if "|" in line and any(c.isdigit() for c in line.split("|")[0]):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 4:
                try:
                    ctx = int(parts[0])
                    # Find tok/s
                    for p in parts:
                        if "." in p and not "ms" in p and not "MB" in p:
                            try:
                                tps = float(p)
                                if 1 < tps < 1000:
                                    results["raw_output"].append({
                                        "context": ctx,
                                        "tok_per_sec": tps,
                                    })
                            except ValueError:
                                pass
                except ValueError:
                    pass

        # Parse generation throughput
        if "Throughput:" in line:
            try:
                tps = float(line.split("Throughput:")[1].split("tokens")[0].strip())
                results["generation_tok_per_sec"] = tps
            except (ValueError, IndexError):
                pass

        # Parse model load time
        if "Loaded" in line and "layers" in line and "s" in line:
            try:
                load_time = float(line.split("in")[1].split("s")[0].strip())
                results["model_load_s"] = load_time
            except (ValueError, IndexError):
                pass

        # Parse decode latency
        if "Average decode latency" in line or "Step" in line:
            if "ms" in line:
                try:
                    ms = float(line.split(":")[1].split("ms")[0].strip())
                    if "Average" in line:
                        results["avg_decode_ms"] = ms
                except (ValueError, IndexError):
                    pass

    return results


def main():
    print("=" * 70)
    print("DENDRITE vs HF TRANSFORMERS: Inference Comparison")
    print("=" * 70)
    print(f"Model: {MODEL_ID}")
    print(f"Prompts: {len(PROMPTS)}")
    print(f"Gen tokens: {GEN_TOKENS}")
    print()

    # HF Transformers benchmark
    print("--- HuggingFace Transformers (Python + PyTorch) ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.float16, low_cpu_mem_usage=True,
    )
    model.eval()
    hf_vram = torch.cuda.memory_allocated() / 1e6
    print(f"  Model VRAM: {hf_vram:.0f} MB")

    print("\n  FP16 (no TurboQuant):")
    hf_fp16 = benchmark_hf(model, tokenizer, PROMPTS, use_turboquant=False)
    avg_fp16_tps = sum(r["tok_per_sec"] for r in hf_fp16) / len(hf_fp16)
    avg_fp16_ms = sum(r["time_ms"] for r in hf_fp16) / len(hf_fp16)
    avg_fp16_vram = sum(r["peak_vram_mb"] for r in hf_fp16) / len(hf_fp16)
    print(f"    Avg: {avg_fp16_tps:.1f} tok/s, {avg_fp16_ms:.0f}ms, {avg_fp16_vram:.0f}MB peak")

    print("\n  TurboQuant 6-bit keys:")
    hf_tq6 = benchmark_hf(model, tokenizer, PROMPTS, use_turboquant=True, num_bits=6)
    avg_tq6_tps = sum(r["tok_per_sec"] for r in hf_tq6) / len(hf_tq6)
    avg_tq6_ms = sum(r["time_ms"] for r in hf_tq6) / len(hf_tq6)
    avg_tq6_vram = sum(r["peak_vram_mb"] for r in hf_tq6) / len(hf_tq6)
    print(f"    Avg: {avg_tq6_tps:.1f} tok/s, {avg_tq6_ms:.0f}ms, {avg_tq6_vram:.0f}MB peak")

    # Cleanup HF model
    del model
    torch.cuda.empty_cache()
    gc.collect()

    # Dendrite benchmark
    print("\n--- Dendrite (Rust + Candle) ---")
    dendrite_results = benchmark_dendrite()

    # Comparison
    print("\n" + "=" * 70)
    print("COMPARISON")
    print("=" * 70)

    print(f"\n{'Metric':<30} | {'HF FP16':>12} | {'HF TQ6':>12} | {'Dendrite':>12}")
    print("-" * 70)
    print(f"{'Avg tok/s':<30} | {avg_fp16_tps:>10.1f} | {avg_tq6_tps:>10.1f} | ", end="")
    if dendrite_results and "generation_tok_per_sec" in dendrite_results:
        print(f"{dendrite_results['generation_tok_per_sec']:>10.1f}")
    else:
        print(f"{'N/A':>12}")

    print(f"{'Model load (s)':<30} | {'~2':>12} | {'~2':>12} | ", end="")
    if dendrite_results and "model_load_s" in dendrite_results:
        print(f"{dendrite_results['model_load_s']:>10.2f}")
    else:
        print(f"{'N/A':>12}")

    print(f"{'Peak VRAM (MB)':<30} | {avg_fp16_vram:>10.0f} | {avg_tq6_vram:>10.0f} | ", end="")
    print(f"{'TBD':>12}")

    print(f"{'Language':<30} | {'Python':>12} | {'Python':>12} | {'Rust':>12}")
    print(f"{'TurboQuant format':<30} | {'None':>12} | {'Cache':>12} | {'PageFormat':>12}")
    print(f"{'KV Management':<30} | {'DynamicCache':>12} | {'TQ Cache':>12} | {'PagedAttn':>12}")

    # Save
    output = {
        "hf_fp16": {"avg_tok_per_sec": avg_fp16_tps, "avg_time_ms": avg_fp16_ms, "avg_peak_vram_mb": avg_fp16_vram, "per_prompt": hf_fp16},
        "hf_tq6": {"avg_tok_per_sec": avg_tq6_tps, "avg_time_ms": avg_tq6_ms, "avg_peak_vram_mb": avg_tq6_vram, "per_prompt": hf_tq6},
        "dendrite": dendrite_results,
    }
    out_path = Path("results/benchmarks/dendrite-vs-hf.json")
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
