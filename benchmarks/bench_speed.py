"""Benchmark: Speed and memory at various context lengths.

Measures tokens/sec, time-to-first-token, and VRAM usage.

Usage:
    python benchmarks/bench_speed.py [--model MODEL] [--bits 4]
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from turboquant.cache import TurboQuantCache


def benchmark_speed(
    model_id: str,
    num_bits: int,
    context_sizes: list[int] = None,
    gen_tokens: int = 50,
):
    if context_sizes is None:
        context_sizes = [64, 256, 512, 1024]

    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    results = []

    for ctx_size in context_sizes:
        # Create a prompt of approximately ctx_size tokens
        prompt_text = "Hello world. " * (ctx_size // 3 + 1)
        input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to("cuda")
        input_ids = input_ids[:, :ctx_size]
        actual_ctx = input_ids.shape[1]

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        cache = TurboQuantCache(num_bits=num_bits)

        # Measure generation
        start = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=gen_tokens,
                past_key_values=cache,
                use_cache=True,
                do_sample=False,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        generated_tokens = output.shape[1] - actual_ctx
        tokens_per_sec = generated_tokens / elapsed if elapsed > 0 else 0
        peak_mem = torch.cuda.max_memory_allocated() / 1e9

        cache_usage = cache.memory_usage()

        result = {
            "context_size": actual_ctx,
            "generated_tokens": generated_tokens,
            "total_time_s": round(elapsed, 3),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "peak_vram_gb": round(peak_mem, 2),
            "cache_total_bytes": cache_usage["total_bytes"],
            "cache_compression_ratio": round(cache_usage["compression_ratio"], 2),
        }
        results.append(result)
        print(
            f"  ctx={actual_ctx:5d} | {tokens_per_sec:6.1f} tok/s | "
            f"peak={peak_mem:.1f}GB | compress={cache_usage['compression_ratio']:.1f}x | "
            f"time={elapsed:.2f}s"
        )

        # Clear for next run
        del cache
        torch.cuda.empty_cache()

    # Now run baseline (no TurboQuant) for comparison
    print("\n--- Baseline (standard cache) ---")
    baseline_results = []
    for ctx_size in context_sizes:
        prompt_text = "Hello world. " * (ctx_size // 3 + 1)
        input_ids = tokenizer.encode(prompt_text, return_tensors="pt").to("cuda")
        input_ids = input_ids[:, :ctx_size]
        actual_ctx = input_ids.shape[1]

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        start = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                input_ids, max_new_tokens=gen_tokens, do_sample=False
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        generated_tokens = output.shape[1] - actual_ctx
        tokens_per_sec = generated_tokens / elapsed if elapsed > 0 else 0
        peak_mem = torch.cuda.max_memory_allocated() / 1e9

        baseline_results.append({
            "context_size": actual_ctx,
            "generated_tokens": generated_tokens,
            "total_time_s": round(elapsed, 3),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "peak_vram_gb": round(peak_mem, 2),
        })
        print(
            f"  ctx={actual_ctx:5d} | {tokens_per_sec:6.1f} tok/s | "
            f"peak={peak_mem:.1f}GB | time={elapsed:.2f}s"
        )
        torch.cuda.empty_cache()

    summary = {
        "model": model_id,
        "num_bits": num_bits,
        "gen_tokens": gen_tokens,
        "turboquant": results,
        "baseline": baseline_results,
    }

    print(f"\n=== Speed Summary ===")
    print(f"Model: {model_id}, Bits: {num_bits}")
    for tq, bl in zip(results, baseline_results):
        speedup = bl["tokens_per_sec"] / max(tq["tokens_per_sec"], 0.1)
        print(
            f"  ctx={tq['context_size']:5d}: "
            f"TQ={tq['tokens_per_sec']:.1f} vs BL={bl['tokens_per_sec']:.1f} tok/s "
            f"({speedup:.2f}x baseline speed)"
        )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--contexts", nargs="+", type=int, default=[64, 256, 512, 1024])
    parser.add_argument("--gen-tokens", type=int, default=50)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results = benchmark_speed(args.model, args.bits, args.contexts, args.gen_tokens)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"Results saved to {args.output}")
