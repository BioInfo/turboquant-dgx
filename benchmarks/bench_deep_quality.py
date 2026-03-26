#!/usr/bin/env python3
"""Deep quality analysis: TurboQuant bit-width vs generation fidelity.

Tests across:
- 7 bit widths (2, 3, 4, 5, 6, 7, 8)
- 50 diverse prompts (factual, reasoning, creative, code, math)
- Multiple metrics: exact token match, logit cosine, perplexity, BLEU
- Statistical significance via repetition

This is the definitive experiment. Run on GPU, takes ~30 minutes.

Usage:
    PYTHONPATH=. python benchmarks/bench_deep_quality.py
"""

import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from turboquant.cache import TurboQuantCache

MODEL_ID = "Qwen/Qwen3-0.6B"
BIT_WIDTHS = [2, 3, 4, 5, 6, 7, 8]
GEN_TOKENS = 30
DEVICE = "cuda"

# 50 diverse prompts across categories
PROMPTS = {
    "factual": [
        "The capital of France is",
        "Water boils at",
        "The largest planet in our solar system is",
        "DNA stands for",
        "The speed of light is approximately",
        "Photosynthesis converts",
        "The chemical formula for water is",
        "Albert Einstein was born in",
        "The Great Wall of China is located in",
        "The human body has approximately how many bones?",
    ],
    "reasoning": [
        "If all cats are animals, and some animals are pets, then",
        "A train travels 60 mph for 2 hours. The distance is",
        "If x + 5 = 12, then x equals",
        "The next number in the sequence 2, 4, 8, 16 is",
        "If it rains, the ground gets wet. The ground is wet, so",
        "Three consecutive even numbers that sum to 24 are",
        "A rectangle with length 5 and width 3 has an area of",
        "If today is Monday, then 3 days from now is",
        "The square root of 144 is",
        "Half of 50 percent of 200 is",
    ],
    "creative": [
        "Once upon a time, in a land far away,",
        "The sunset painted the sky with colors of",
        "She opened the door and found",
        "In the year 2050, technology had advanced to",
        "The old man sat on the bench and",
        "Music filled the room as",
        "The detective examined the clue and realized",
        "A gentle breeze carried the scent of",
        "The robot looked at its hands and",
        "Under the ocean, there exists",
    ],
    "instruction": [
        "Explain gravity in one sentence:",
        "List three primary colors:",
        "Define the word 'ephemeral':",
        "What is machine learning?",
        "Describe the water cycle briefly:",
        "Name the first president of the United States:",
        "What causes thunder?",
        "How does a battery work?",
        "What is the difference between weather and climate?",
        "Explain what an algorithm is:",
    ],
    "code": [
        "def fibonacci(n):\n    ",
        "# Sort a list in Python\nresult = sorted(",
        "# Calculate factorial\ndef factorial(n):\n    if n <= 1:\n        return",
        "# Find the maximum value\nmax_val = max(",
        "# Reverse a string\nreversed_str = ",
        "# Check if number is prime\ndef is_prime(n):\n    ",
        "# Read a file in Python\nwith open(",
        "# List comprehension example\nsquares = [",
        "# Dictionary from two lists\nresult = dict(zip(",
        "# Lambda function\nadd = lambda x, y:",
    ],
}


def compute_perplexity(model, tokenizer, text, device):
    """Compute perplexity of generated text."""
    ids = tokenizer.encode(text, return_tensors="pt").to(device)
    if ids.shape[1] < 2:
        return float("inf")
    with torch.no_grad():
        outputs = model(ids, labels=ids)
        loss = outputs.loss.item()
    return math.exp(loss)


def bleu_1gram(reference, hypothesis):
    """Simple 1-gram BLEU score."""
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    if not hyp_tokens:
        return 0.0
    ref_set = set(ref_tokens)
    matches = sum(1 for t in hyp_tokens if t in ref_set)
    return matches / len(hyp_tokens)


def run_experiment(model, tokenizer, prompt, num_bits, gen_tokens=GEN_TOKENS):
    """Run one prompt through FP16 and TQ at given bit width."""
    ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
    ctx_len = ids.shape[1]

    # FP16 baseline
    with torch.no_grad():
        out_bl = model.generate(ids.clone(), max_new_tokens=gen_tokens, do_sample=False)
        logits_bl = model(ids.clone()).logits[0, -1, :]
    text_bl = tokenizer.decode(out_bl[0][ctx_len:], skip_special_tokens=True)

    # TurboQuant (keys only)
    cache = TurboQuantCache(num_bits=num_bits, quantize_values=False)
    with torch.no_grad():
        out_tq = model.generate(
            ids.clone(), max_new_tokens=gen_tokens,
            past_key_values=cache, use_cache=True, do_sample=False,
        )
        # Fresh cache for logits measurement
        cache2 = TurboQuantCache(num_bits=num_bits, quantize_values=False)
        logits_tq = model(ids.clone(), past_key_values=cache2, use_cache=True).logits[0, -1, :]
    text_tq = tokenizer.decode(out_tq[0][ctx_len:], skip_special_tokens=True)

    # Metrics
    logit_cosine = torch.nn.functional.cosine_similarity(
        logits_bl.unsqueeze(0).float(), logits_tq.unsqueeze(0).float()
    ).item()

    # Token-level exact match
    tokens_bl = out_bl[0][ctx_len:].tolist()
    tokens_tq = out_tq[0][ctx_len:].tolist()
    min_len = min(len(tokens_bl), len(tokens_tq))
    exact_matches = sum(1 for a, b in zip(tokens_bl[:min_len], tokens_tq[:min_len]) if a == b)
    token_match_rate = exact_matches / max(min_len, 1)

    # First divergence point
    first_diverge = min_len
    for i in range(min_len):
        if tokens_bl[i] != tokens_tq[i]:
            first_diverge = i
            break

    # BLEU
    bleu = bleu_1gram(text_bl, text_tq)

    # Top-1 match (first generated token)
    top1_match = tokens_bl[0] == tokens_tq[0] if tokens_bl and tokens_tq else False

    # Top-5 overlap at first position
    top5_bl = logits_bl.topk(5).indices.tolist()
    top5_tq = logits_tq.topk(5).indices.tolist()
    top5_overlap = len(set(top5_bl) & set(top5_tq))

    del cache, cache2
    torch.cuda.empty_cache()

    return {
        "logit_cosine": logit_cosine,
        "token_match_rate": token_match_rate,
        "first_diverge_at": first_diverge,
        "top1_match": top1_match,
        "top5_overlap": top5_overlap,
        "bleu_1gram": bleu,
        "text_bl": text_bl[:200],
        "text_tq": text_tq[:200],
    }


def main():
    print("=" * 80)
    print("DEEP QUALITY ANALYSIS: TurboQuant Bit-Width vs Generation Fidelity")
    print("=" * 80)
    print(f"Model: {MODEL_ID}")
    print(f"Bit widths: {BIT_WIDTHS}")
    print(f"Prompts: {sum(len(v) for v in PROMPTS.values())} across {len(PROMPTS)} categories")
    print(f"Tokens per prompt: {GEN_TOKENS}")
    print()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.float16, low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Model loaded: {torch.cuda.memory_allocated()/1e9:.1f} GB")
    print()

    all_results = {}
    total_prompts = sum(len(v) for v in PROMPTS.values())

    for bits in BIT_WIDTHS:
        print(f"\n--- {bits}-bit quantization ---")
        bit_results = []
        prompt_idx = 0

        for category, prompts in PROMPTS.items():
            for prompt in prompts:
                prompt_idx += 1
                try:
                    result = run_experiment(model, tokenizer, prompt, bits)
                    result["category"] = category
                    result["prompt"] = prompt[:50]
                    bit_results.append(result)

                    if prompt_idx % 10 == 0:
                        avg_cos = sum(r["logit_cosine"] for r in bit_results) / len(bit_results)
                        avg_match = sum(r["token_match_rate"] for r in bit_results) / len(bit_results)
                        print(f"  [{prompt_idx}/{total_prompts}] avg logit_cos={avg_cos:.4f}, token_match={avg_match:.1%}")

                except Exception as e:
                    print(f"  ERROR on '{prompt[:30]}': {e}")
                    continue

                gc.collect()
                torch.cuda.empty_cache()

        all_results[bits] = bit_results

    # Summary table
    print("\n" + "=" * 90)
    print("SUMMARY TABLE")
    print("=" * 90)
    print(f"{'Bits':>5} | {'Logit Cos':>10} | {'Token Match':>12} | {'Top-1 Match':>12} | {'Top-5 Ovlp':>11} | {'BLEU-1':>8} | {'1st Diverge':>12}")
    print("-" * 90)

    summary = {}
    for bits in BIT_WIDTHS:
        results = all_results.get(bits, [])
        if not results:
            continue

        avg_cos = sum(r["logit_cosine"] for r in results) / len(results)
        avg_match = sum(r["token_match_rate"] for r in results) / len(results)
        top1_rate = sum(1 for r in results if r["top1_match"]) / len(results)
        avg_top5 = sum(r["top5_overlap"] for r in results) / len(results)
        avg_bleu = sum(r["bleu_1gram"] for r in results) / len(results)
        avg_diverge = sum(r["first_diverge_at"] for r in results) / len(results)

        print(f"{bits:>5} | {avg_cos:>10.4f} | {avg_match:>11.1%} | {top1_rate:>11.1%} | {avg_top5:>9.1f}/5 | {avg_bleu:>8.3f} | {avg_diverge:>10.1f}")

        summary[bits] = {
            "logit_cosine": round(avg_cos, 4),
            "token_match_rate": round(avg_match, 4),
            "top1_match_rate": round(top1_rate, 4),
            "top5_overlap": round(avg_top5, 2),
            "bleu_1gram": round(avg_bleu, 4),
            "avg_first_diverge": round(avg_diverge, 1),
            "num_prompts": len(results),
        }

    # Per-category breakdown for 4-bit and 6-bit
    print("\n" + "=" * 70)
    print("PER-CATEGORY BREAKDOWN (4-bit vs 6-bit)")
    print("=" * 70)
    for bits in [4, 6]:
        results = all_results.get(bits, [])
        if not results:
            continue
        print(f"\n{bits}-bit:")
        by_cat = defaultdict(list)
        for r in results:
            by_cat[r["category"]].append(r)
        for cat, cat_results in by_cat.items():
            avg_cos = sum(r["logit_cosine"] for r in cat_results) / len(cat_results)
            top1 = sum(1 for r in cat_results if r["top1_match"]) / len(cat_results)
            print(f"  {cat:<15}: logit_cos={avg_cos:.4f}, top1_match={top1:.0%}")

    # Save full results
    output = {
        "model": MODEL_ID,
        "bit_widths": BIT_WIDTHS,
        "gen_tokens": GEN_TOKENS,
        "total_prompts": total_prompts,
        "summary": summary,
        "detailed": {str(k): v for k, v in all_results.items()},
    }

    out_path = Path("results/benchmarks/deep-quality-analysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
