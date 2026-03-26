#!/usr/bin/env python3
"""Benchmark harness for TurboQuant Triton kernel optimization."""

import json
import os
import sys
import time

import torch

os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from turboquant.codebook import get_codebook
from turboquant.polarquant import random_rotation_matrix
from turboquant.kernels.attention import turboquant_attention_scores


def benchmark():
    batch, heads, head_dim = 1, 32, 128
    codebook = get_codebook(4, head_dim, device="cuda")
    R = random_rotation_matrix(head_dim, device="cuda")

    results = {}

    for seq_k in [256, 1024, 4096, 16384]:
        q = torch.randn(batch, heads, 1, head_dim, device="cuda")
        q_rot = q.float() @ R.float().T
        k_idx = torch.randint(0, 16, (batch, heads, seq_k, head_dim),
                              device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda").abs() + 0.1

        # Correctness check against PyTorch reference
        cb = codebook.float()
        k_dequant = cb[k_idx.long()] * 2.0 - 1.0
        k_scaled = k_dequant * k_norms
        ref = q_rot.float() @ k_scaled.float().transpose(-2, -1)

        triton_out = turboquant_attention_scores(q_rot, k_idx, k_norms, codebook)
        cos_sim = torch.nn.functional.cosine_similarity(
            ref.reshape(-1, seq_k), triton_out.reshape(-1, seq_k), dim=-1
        ).mean().item()

        if cos_sim < 0.999:
            results[f"seq_{seq_k}"] = {"status": "FAIL", "cosine_sim": cos_sim}
            continue

        # Speed benchmark
        for _ in range(10):
            _ = turboquant_attention_scores(q_rot, k_idx, k_norms, codebook)
        torch.cuda.synchronize()

        iters = 100
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = turboquant_attention_scores(q_rot, k_idx, k_norms, codebook)
        torch.cuda.synchronize()
        latency = (time.perf_counter() - t0) / iters * 1000

        results[f"seq_{seq_k}"] = {
            "status": "OK",
            "latency_ms": round(latency, 4),
            "cosine_sim": round(cos_sim, 6),
        }

        del q, q_rot, k_idx, k_norms, k_dequant, k_scaled, ref, triton_out
        torch.cuda.empty_cache()

    print(json.dumps(results))
    return results


if __name__ == "__main__":
    benchmark()
