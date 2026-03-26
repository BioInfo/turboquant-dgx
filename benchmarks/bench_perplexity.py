#!/usr/bin/env python3
"""Perplexity measurement: prove the paper's claim IS about perplexity.

If 4-bit TurboQuant has near-identical perplexity but divergent generation,
that confirms the paper measures perplexity (averaged over distribution)
not generation quality (argmax token selection).

Tests on Qwen3-0.6B with WikiText-style evaluation text.
"""

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from turboquant.cache import TurboQuantCache

MODEL_ID = "Qwen/Qwen3-0.6B"
BIT_WIDTHS = [2, 3, 4, 5, 6, 7, 8]
DEVICE = "cuda"

# Evaluation texts (diverse domains, ~200 tokens each)
EVAL_TEXTS = [
    """Machine learning is a subset of artificial intelligence that focuses on building systems that learn from data. Unlike traditional programming where rules are explicitly coded, machine learning algorithms identify patterns in data and make decisions with minimal human intervention. The field has grown rapidly due to increases in computing power and the availability of large datasets. Deep learning, a subset of machine learning, uses neural networks with many layers to model complex patterns.""",

    """The human genome contains approximately 3 billion base pairs of DNA, organized into 23 pairs of chromosomes. Each cell in the body contains a complete copy of this genetic information, yet different cell types express different genes. This process of gene regulation is fundamental to development and disease. Mutations in DNA can lead to genetic disorders, and understanding these mechanisms has enabled advances in personalized medicine and gene therapy.""",

    """Climate change refers to long-term shifts in global temperatures and weather patterns. While natural factors have influenced climate throughout Earth's history, human activities have been the primary driver since the industrial revolution. The burning of fossil fuels releases greenhouse gases that trap heat in the atmosphere. Rising temperatures lead to melting ice caps, rising sea levels, more frequent extreme weather events, and disruptions to ecosystems worldwide.""",

    """The French Revolution began in 1789 and fundamentally transformed French society. The revolution was driven by widespread discontent with the monarchy, economic hardship, and Enlightenment ideals of liberty and equality. Key events included the storming of the Bastille, the Declaration of the Rights of Man, and the Reign of Terror. The revolution ultimately led to the rise of Napoleon Bonaparte and had lasting impacts on political systems across Europe.""",

    """Python is a high-level programming language known for its readability and versatility. Created by Guido van Rossum in 1991, Python supports multiple programming paradigms including procedural, object-oriented, and functional programming. Its extensive standard library and active community have made it popular for web development, data science, artificial intelligence, and automation. Python's philosophy emphasizes code readability with its use of significant indentation.""",

    """The theory of general relativity, published by Albert Einstein in 1915, describes gravity as a curvature of spacetime caused by mass and energy. This theory replaced Newton's law of universal gravitation and has been confirmed by numerous experiments. Key predictions include the bending of light around massive objects, gravitational time dilation, and the existence of gravitational waves, which were first directly detected in 2015.""",

    """Photosynthesis is the process by which plants convert light energy into chemical energy stored in glucose. This process occurs primarily in the chloroplasts of plant cells, using chlorophyll to absorb sunlight. Carbon dioxide from the air and water from the soil are combined using light energy to produce glucose and oxygen. This process is fundamental to life on Earth, as it produces the oxygen we breathe and forms the base of most food chains.""",

    """The stock market operates as a platform where buyers and sellers trade shares of publicly listed companies. Stock prices are determined by supply and demand, influenced by company performance, economic conditions, and investor sentiment. Major stock exchanges include the New York Stock Exchange and NASDAQ. Investors can participate through individual stock purchases, mutual funds, or exchange-traded funds, each offering different levels of risk and diversification.""",
]


def measure_perplexity_with_cache(model, tokenizer, text, cache=None):
    """Measure perplexity of text using optional TurboQuant cache."""
    ids = tokenizer.encode(text, return_tensors="pt").to(DEVICE)
    seq_len = ids.shape[1]

    if seq_len < 2:
        return float("inf"), 0

    # Process in chunks to handle cache
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        if cache is not None:
            outputs = model(ids, past_key_values=cache, use_cache=True)
        else:
            outputs = model(ids, use_cache=True)

        logits = outputs.logits  # [1, seq_len, vocab_size]

        # Compute cross-entropy loss manually (shift by 1)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = ids[:, 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(reduction="sum")
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        total_loss = loss.item()
        total_tokens = seq_len - 1

    ppl = math.exp(total_loss / total_tokens) if total_tokens > 0 else float("inf")
    return ppl, total_tokens


def main():
    print("=" * 80)
    print("PERPLEXITY ANALYSIS: Proving TurboQuant's claim is about perplexity")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", dtype=torch.float16, low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Model: {MODEL_ID}")
    print(f"Eval texts: {len(EVAL_TEXTS)}")
    print()

    results = {}

    # FP16 baseline perplexity
    print("--- FP16 Baseline ---")
    bl_ppls = []
    for i, text in enumerate(EVAL_TEXTS):
        ppl, ntok = measure_perplexity_with_cache(model, tokenizer, text)
        bl_ppls.append(ppl)
    avg_bl = sum(bl_ppls) / len(bl_ppls)
    print(f"  Average perplexity: {avg_bl:.2f}")
    results["baseline"] = {"avg_ppl": round(avg_bl, 2), "per_text": [round(p, 2) for p in bl_ppls]}

    # Per bit-width
    print()
    print(f"{'Bits':>5} | {'Avg PPL':>10} | {'PPL Delta':>10} | {'PPL Delta%':>11} | {'Status':>10}")
    print("-" * 60)

    for bits in BIT_WIDTHS:
        ppls = []
        for text in EVAL_TEXTS:
            cache = TurboQuantCache(num_bits=bits, quantize_values=False)
            ppl, _ = measure_perplexity_with_cache(model, tokenizer, text, cache=cache)
            ppls.append(ppl)
            del cache
            torch.cuda.empty_cache()
            gc.collect()

        avg_ppl = sum(ppls) / len(ppls)
        delta = avg_ppl - avg_bl
        delta_pct = (delta / avg_bl) * 100

        status = "MATCH" if abs(delta_pct) < 5 else ("CLOSE" if abs(delta_pct) < 15 else "DEGRADED")

        print(f"{bits:>5} | {avg_ppl:>10.2f} | {delta:>+10.2f} | {delta_pct:>+10.1f}% | {status:>10}")

        results[f"{bits}bit"] = {
            "avg_ppl": round(avg_ppl, 2),
            "delta": round(delta, 2),
            "delta_pct": round(delta_pct, 2),
            "per_text": [round(p, 2) for p in ppls],
        }

    # Summary
    print()
    print("=" * 70)
    print("CONCLUSION")
    print("=" * 70)
    print()
    print("If 4-bit has similar perplexity but 50% token mismatch,")
    print("it proves: TurboQuant preserves the DISTRIBUTION but not the ARGMAX.")
    print("The paper's 'zero accuracy loss' = perplexity. Not generation.")

    # Save
    out_path = Path("results/benchmarks/perplexity-analysis.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
