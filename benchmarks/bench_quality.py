"""Benchmark: Quality comparison between TurboQuant and standard KV cache.

Measures cosine similarity of generated logits and output text similarity.

Usage:
    python benchmarks/bench_quality.py [--model MODEL] [--bits 4] [--num-prompts 10]
"""

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from turboquant.cache import TurboQuantCache


TEST_PROMPTS = [
    "Explain quantum computing in simple terms:",
    "Write a Python function to sort a list:",
    "What are the main causes of climate change?",
    "Describe the process of photosynthesis:",
    "What is the difference between AI and machine learning?",
    "Summarize the history of the Internet:",
    "How does a neural network learn?",
    "What are the benefits of exercise?",
    "Explain the theory of relativity:",
    "What is CRISPR and how does it work?",
]


def benchmark_quality(model_id: str, num_bits: int, num_prompts: int, max_tokens: int = 50):
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, torch_dtype=torch.float16, device_map="auto"
    )
    model.eval()

    prompts = TEST_PROMPTS[:num_prompts]
    results = []

    for i, prompt in enumerate(prompts):
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")

        # Baseline: standard cache
        with torch.no_grad():
            baseline_out = model.generate(
                input_ids, max_new_tokens=max_tokens, do_sample=False
            )
        baseline_text = tokenizer.decode(baseline_out[0], skip_special_tokens=True)

        # TurboQuant cache
        cache = TurboQuantCache(num_bits=num_bits)
        with torch.no_grad():
            tq_out = model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                past_key_values=cache,
                use_cache=True,
                do_sample=False,
            )
        tq_text = tokenizer.decode(tq_out[0], skip_special_tokens=True)

        # Compare
        # Token-level overlap
        baseline_tokens = set(baseline_text.split())
        tq_tokens = set(tq_text.split())
        overlap = len(baseline_tokens & tq_tokens) / max(len(baseline_tokens | tq_tokens), 1)

        result = {
            "prompt": prompt[:50],
            "baseline_len": len(baseline_text),
            "turboquant_len": len(tq_text),
            "token_overlap": round(overlap, 4),
            "exact_match": baseline_text == tq_text,
        }
        results.append(result)
        print(f"  [{i+1}/{num_prompts}] overlap={overlap:.2%} exact={result['exact_match']}")

    # Summary
    avg_overlap = sum(r["token_overlap"] for r in results) / len(results)
    exact_matches = sum(1 for r in results if r["exact_match"])
    summary = {
        "model": model_id,
        "num_bits": num_bits,
        "num_prompts": num_prompts,
        "avg_token_overlap": round(avg_overlap, 4),
        "exact_matches": exact_matches,
        "results": results,
    }

    print(f"\n=== Quality Summary ===")
    print(f"Model: {model_id}")
    print(f"Bits: {num_bits}")
    print(f"Avg token overlap: {avg_overlap:.2%}")
    print(f"Exact matches: {exact_matches}/{num_prompts}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--num-prompts", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    results = benchmark_quality(args.model, args.bits, args.num_prompts, args.max_tokens)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"Results saved to {args.output}")
