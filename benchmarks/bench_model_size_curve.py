#!/usr/bin/env python3
"""Model-size curve: how does safe bit width scale with model parameters?

Tests 4 Qwen3 models (0.6B, 4B, 14B, 32B) across 7 bit widths.
This produces the definitive curve for the whitepaper.

32B requires NF4 weight quantization. Others run at fp16.

Usage:
    PYTHONPATH=. python benchmarks/bench_model_size_curve.py
"""

import gc
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).parent.parent))
from turboquant.cache import TurboQuantCache

BIT_WIDTHS = [2, 3, 4, 5, 6, 7, 8]
GEN_TOKENS = 20

MODELS = [
    {"id": "Qwen/Qwen3-0.6B", "params": "0.6B", "nf4": False},
    {"id": "Qwen/Qwen3-4B", "params": "4B", "nf4": False},
    {"id": "Qwen/Qwen3-14B", "params": "14B", "nf4": False},
    {"id": "Qwen/Qwen3-32B", "params": "32B", "nf4": True},
]

PROMPTS = [
    "The capital of France is",
    "Water boils at",
    "If x + 5 = 12, then x equals",
    "Explain gravity in one sentence:",
    "def fibonacci(n):\n    ",
    "The largest planet in our solar system is",
    "Once upon a time, in a land far away,",
    "List three primary colors:",
    "The speed of light is approximately",
    "What causes thunder?",
    "The chemical formula for water is",
    "Python is a programming language known for",
    "A rectangle with length 5 and width 3 has area",
    "The theory of relativity was developed by",
    "The human genome contains approximately",
]


def test_model(model_id, nf4=False):
    """Load model and test all bit widths."""
    print(f"\n{'='*60}")
    print(f"Model: {model_id}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    load_kwargs = {
        "device_map": "auto",
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }

    if nf4:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        load_kwargs["torch_dtype"] = torch.float16

    start = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    load_time = time.time() - start
    vram = torch.cuda.memory_allocated() / 1e9
    print(f"Loaded in {load_time:.0f}s | GPU: {vram:.1f} GB")

    results = {}

    print(f"\n{'Bits':>5} | {'Top-1':>7} | {'Logit Cos':>10} | {'Token Match':>12} | {'1st Div':>8}")
    print("-" * 55)

    for bits in BIT_WIDTHS:
        top1_matches = 0
        cosines = []
        token_matches = []
        diverges = []

        for prompt in PROMPTS:
            ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
            ctx = ids.shape[1]

            with torch.no_grad():
                out_bl = model.generate(ids.clone(), max_new_tokens=GEN_TOKENS, do_sample=False)
                logits_bl = model(ids.clone()).logits[0, -1, :]

            cache = TurboQuantCache(num_bits=bits, quantize_values=False)
            with torch.no_grad():
                out_tq = model.generate(
                    ids.clone(), max_new_tokens=GEN_TOKENS,
                    past_key_values=cache, use_cache=True, do_sample=False,
                )
                cache2 = TurboQuantCache(num_bits=bits, quantize_values=False)
                logits_tq = model(ids.clone(), past_key_values=cache2, use_cache=True).logits[0, -1, :]

            cos = torch.nn.functional.cosine_similarity(
                logits_bl.float().unsqueeze(0), logits_tq.float().unsqueeze(0)
            ).item()
            cosines.append(cos)

            toks_bl = out_bl[0][ctx:].tolist()
            toks_tq = out_tq[0][ctx:].tolist()

            if toks_bl and toks_tq and toks_bl[0] == toks_tq[0]:
                top1_matches += 1

            min_len = min(len(toks_bl), len(toks_tq))
            matches = sum(1 for a, b in zip(toks_bl[:min_len], toks_tq[:min_len]) if a == b)
            token_matches.append(matches / max(min_len, 1))

            div = min_len
            for i in range(min_len):
                if toks_bl[i] != toks_tq[i]:
                    div = i
                    break
            diverges.append(div)

            del cache, cache2
            torch.cuda.empty_cache()
            gc.collect()

        avg_cos = sum(cosines) / len(cosines)
        top1_rate = top1_matches / len(PROMPTS)
        avg_match = sum(token_matches) / len(token_matches)
        avg_div = sum(diverges) / len(diverges)

        print(f"{bits:>5} | {top1_rate:>6.0%} | {avg_cos:>10.4f} | {avg_match:>11.1%} | {avg_div:>6.1f}")

        results[bits] = {
            "top1_match_rate": round(top1_rate, 3),
            "logit_cosine": round(avg_cos, 4),
            "token_match_rate": round(avg_match, 3),
            "first_diverge": round(avg_div, 1),
        }

    # Cleanup
    del model
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.empty_cache()

    return results


def main():
    print("=" * 60)
    print("MODEL SIZE CURVE: Safe Bit Width vs Model Parameters")
    print("=" * 60)
    print(f"Models: {[m['params'] for m in MODELS]}")
    print(f"Bit widths: {BIT_WIDTHS}")
    print(f"Prompts: {len(PROMPTS)}")

    all_results = {}

    for model_info in MODELS:
        try:
            results = test_model(model_info["id"], nf4=model_info["nf4"])
            all_results[model_info["params"]] = results
        except Exception as e:
            print(f"ERROR on {model_info['id']}: {e}")
            all_results[model_info["params"]] = {"error": str(e)}

        # Clear GPU between models
        torch.cuda.empty_cache()
        gc.collect()
        import subprocess
        subprocess.run(["sudo", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
                      capture_output=True, timeout=10)

    # Summary comparison table
    print("\n" + "=" * 80)
    print("SUMMARY: Top-1 Token Match Rate by Model Size and Bit Width")
    print("=" * 80)
    header = f"{'Bits':>5}"
    for m in MODELS:
        header += f" | {m['params']:>8}"
    print(header)
    print("-" * (5 + 11 * len(MODELS)))

    for bits in BIT_WIDTHS:
        row = f"{bits:>5}"
        for m in MODELS:
            r = all_results.get(m["params"], {})
            if isinstance(r, dict) and bits in r:
                row += f" | {r[bits]['top1_match_rate']:>7.0%}"
            else:
                row += f" | {'ERR':>8}"
        print(row)

    # Save
    out_path = Path("results/benchmarks/model-size-curve.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
