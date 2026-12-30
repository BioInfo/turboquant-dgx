"""Comprehensive GPU load test for TurboQuant Phase 2 on GB10 (128GB VRAM).

Tests scenarios:
1. Long sequence stress: Cache creation at seq_len=2048, 4096, 8192
2. Triton kernel scaling: Benchmark seq_k scaling [16, 64, 256, 1024, 4096]
3. Sustained decode: 500 autoregressive steps with VRAM tracking
4. Multi-head stress: 32 and 64 heads (realistic LLMs)
5. Full attention pipeline: turboquant_attention() with realistic shapes
6. QJL at scale: 2048-token correction, measure sign bit overhead
7. Peak VRAM tracking: torch.cuda.max_memory_allocated() for all tests

CRITICAL: Run with TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
"""

import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

# Set Triton ptxas path BEFORE importing triton
if "TRITON_PTXAS_PATH" not in os.environ:
    triton_ptxas = "/usr/local/cuda/bin/ptxas"
    if os.path.exists(triton_ptxas):
        os.environ["TRITON_PTXAS_PATH"] = triton_ptxas

import torch
import pytest

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)

pytest.importorskip("triton")

from turboquant.codebook import get_codebook
from turboquant.polarquant import PolarQuant, random_rotation_matrix
from turboquant.kernels.attention import turboquant_attention_scores, turboquant_attention
from turboquant.qjl import QJL


class GPULoadTest:
    """GPU load testing framework."""

    def __init__(self):
        self.results: Dict[str, Dict] = {}
        self.vram_tracker = []

    def reset_vram_tracking(self):
        """Reset VRAM counters for a new test."""
        torch.cuda.reset_peak_memory_stats()
        self.vram_tracker = []

    def log_vram(self, label: str = ""):
        """Log current and peak VRAM usage."""
        allocated_gb = torch.cuda.memory_allocated(0) / 1e9
        max_allocated_gb = torch.cuda.max_memory_allocated(0) / 1e9
        self.vram_tracker.append({
            "label": label,
            "allocated_gb": allocated_gb,
            "max_allocated_gb": max_allocated_gb,
        })
        return allocated_gb, max_allocated_gb

    def test_long_sequence_stress(self):
        """Test 1: Create cache with increasing seq_len."""
        print("\n" + "="*80)
        print("TEST 1: Long Sequence Stress (seq_len=2048, 4096, 8192)")
        print("="*80)

        batch, heads, head_dim = 1, 32, 128
        num_layers = 80  # Qwen3.5-122B
        polarquant = PolarQuant(num_bits=4)

        test_results = {
            "seq_lengths": [],
            "vram_per_seq": [],
            "total_vram": [],
            "cache_size_gb": [],
        }

        for seq_len in [2048, 4096, 8192]:
            self.reset_vram_tracking()

            print(f"\n  Sequence length: {seq_len}")
            cache_bytes_total = 0

            # Simulate cache accumulation across layers
            for layer_idx in range(num_layers):
                # Create key-value tensors
                k_indices = torch.randint(
                    0, 16,
                    (batch, heads, seq_len, head_dim),
                    device="cuda",
                    dtype=torch.uint8
                )
                k_norms = torch.randn(
                    batch, heads, seq_len, 1,
                    device="cuda",
                    dtype=torch.float32
                ).abs() + 0.1
                v = torch.randn(
                    batch, heads, seq_len, head_dim,
                    device="cuda",
                    dtype=torch.float16
                )

                cache_bytes_total += (
                    k_indices.numel() * k_indices.element_size() +
                    k_norms.numel() * k_norms.element_size() +
                    v.numel() * v.element_size()
                )

                if layer_idx == 0:
                    self.log_vram(f"layer_{layer_idx}")

            allocated_gb, max_gb = self.log_vram("final")

            cache_size_gb = cache_bytes_total / 1e9
            test_results["seq_lengths"].append(seq_len)
            test_results["vram_per_seq"].append(allocated_gb)
            test_results["total_vram"].append(max_gb)
            test_results["cache_size_gb"].append(cache_size_gb)

            print(f"    Cache size (all layers): {cache_size_gb:.2f} GB")
            print(f"    Peak VRAM: {max_gb:.2f} GB")
            print(f"    Current VRAM: {allocated_gb:.2f} GB")

        self.results["long_sequence_stress"] = test_results
        return test_results

    def test_triton_kernel_scaling(self):
        """Test 2: Benchmark Triton kernel with varying seq_k."""
        print("\n" + "="*80)
        print("TEST 2: Triton Kernel Scaling (seq_k=[16, 64, 256, 1024, 4096])")
        print("="*80)

        batch, heads, seq_q, head_dim = 1, 32, 1, 128
        num_bits = 4
        codebook = get_codebook(num_bits, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        test_results = {
            "seq_k_values": [],
            "triton_time_ms": [],
            "pytorch_time_ms": [],
            "speedup": [],
            "peak_vram_gb": [],
        }

        for seq_k in [16, 64, 256, 1024, 4096]:
            self.reset_vram_tracking()

            print(f"\n  seq_k={seq_k}")

            q = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float32)
            q_rotated = q @ R.T

            k_indices = torch.randint(
                0, 2**num_bits,
                (batch, heads, seq_k, head_dim),
                device="cuda",
                dtype=torch.uint8
            )
            k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1

            # Warmup
            _ = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
            torch.cuda.synchronize()

            # Benchmark Triton kernel
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                scores_triton = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
            torch.cuda.synchronize()
            triton_time = (time.perf_counter() - t0) / 10 * 1000  # ms

            # PyTorch reference (dequantize + matmul)
            def pytorch_reference():
                k_dequant = codebook[k_indices.long()]
                k_rotated = k_dequant * 2.0 - 1.0
                k_scaled = k_rotated * k_norms
                return q_rotated @ k_scaled.transpose(-2, -1)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                scores_pytorch = pytorch_reference()
            torch.cuda.synchronize()
            pytorch_time = (time.perf_counter() - t0) / 10 * 1000  # ms

            allocated_gb, max_gb = self.log_vram("final")

            speedup = pytorch_time / triton_time
            test_results["seq_k_values"].append(seq_k)
            test_results["triton_time_ms"].append(triton_time)
            test_results["pytorch_time_ms"].append(pytorch_time)
            test_results["speedup"].append(speedup)
            test_results["peak_vram_gb"].append(max_gb)

            print(f"    Triton: {triton_time:.3f} ms")
            print(f"    PyTorch: {pytorch_time:.3f} ms")
            print(f"    Speedup: {speedup:.2f}x")
            print(f"    Peak VRAM: {max_gb:.2f} GB")

        self.results["triton_kernel_scaling"] = test_results
        return test_results

    def test_sustained_decode(self):
        """Test 3: Simulate 500 autoregressive decode steps."""
        print("\n" + "="*80)
        print("TEST 3: Sustained Decode (500 autoregressive steps)")
        print("="*80)

        batch, heads, head_dim = 1, 32, 128
        num_bits = 4
        polarquant = PolarQuant(num_bits=4)
        codebook = get_codebook(num_bits, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        self.reset_vram_tracking()

        # Start with initial cache
        initial_seq = 512
        k_cache = torch.randint(
            0, 16,
            (batch, heads, initial_seq, head_dim),
            device="cuda",
            dtype=torch.uint8
        )
        k_norms = torch.randn(batch, heads, initial_seq, 1, device="cuda", dtype=torch.float32).abs() + 0.1
        v_cache = torch.randn(batch, heads, initial_seq, head_dim, device="cuda", dtype=torch.float16)

        cache_trajectory = {
            "steps": [],
            "vram_allocated_gb": [],
            "vram_peak_gb": [],
            "cache_seq_len": [],
        }

        print(f"\n  Initial cache: seq_len={initial_seq}")
        allocated_gb, max_gb = self.log_vram("initial")
        cache_trajectory["steps"].append(0)
        cache_trajectory["vram_allocated_gb"].append(allocated_gb)
        cache_trajectory["vram_peak_gb"].append(max_gb)
        cache_trajectory["cache_seq_len"].append(initial_seq)

        # Simulate 500 decode steps (add 1 token at a time)
        for step in range(1, 501):
            # New query
            q = torch.randn(batch, heads, 1, head_dim, device="cuda", dtype=torch.float32)
            q_rotated = q @ R.T

            # Add one new key-value to cache
            new_k = torch.randint(
                0, 16,
                (batch, heads, 1, head_dim),
                device="cuda",
                dtype=torch.uint8
            )
            new_k_norm = torch.randn(batch, heads, 1, 1, device="cuda", dtype=torch.float32).abs() + 0.1
            new_v = torch.randn(batch, heads, 1, head_dim, device="cuda", dtype=torch.float16)

            k_cache = torch.cat([k_cache, new_k], dim=2)
            k_norms = torch.cat([k_norms, new_k_norm], dim=2)
            v_cache = torch.cat([v_cache, new_v], dim=2)

            # Compute attention (every 100 steps to avoid overhead)
            if step % 100 == 0:
                scores = turboquant_attention_scores(q_rotated, k_cache, k_norms, codebook)
                attn_weights = torch.nn.functional.softmax(scores, dim=-1)
                output = attn_weights.to(v_cache.dtype) @ v_cache

                allocated_gb, max_gb = self.log_vram(f"step_{step}")
                cache_trajectory["steps"].append(step)
                cache_trajectory["vram_allocated_gb"].append(allocated_gb)
                cache_trajectory["vram_peak_gb"].append(max_gb)
                cache_trajectory["cache_seq_len"].append(initial_seq + step)

                print(f"  Step {step:3d}: seq_len={initial_seq + step:4d}, "
                      f"VRAM={allocated_gb:.2f}GB (peak={max_gb:.2f}GB)")

                # Check for leaks (VRAM should not monotonically increase)
                if step > 100 and max_gb > 50:
                    warnings.warn(f"High VRAM usage at step {step}: {max_gb:.2f} GB")

        final_allocated_gb, final_max_gb = self.log_vram("final")
        cache_trajectory["steps"].append(500)
        cache_trajectory["vram_allocated_gb"].append(final_allocated_gb)
        cache_trajectory["vram_peak_gb"].append(final_max_gb)
        cache_trajectory["cache_seq_len"].append(initial_seq + 500)

        print(f"\n  Final: seq_len={initial_seq + 500}, VRAM={final_allocated_gb:.2f}GB, Peak={final_max_gb:.2f}GB")

        self.results["sustained_decode"] = cache_trajectory
        return cache_trajectory

    def test_multi_head_stress(self):
        """Test 4: Stress test with 32 and 64 heads."""
        print("\n" + "="*80)
        print("TEST 4: Multi-Head Stress (32 and 64 heads)")
        print("="*80)

        batch, seq_k, head_dim = 1, 2048, 128
        num_bits = 4
        codebook = get_codebook(num_bits, head_dim, device="cuda", dtype=torch.float32)

        test_results = {
            "num_heads": [],
            "vram_keys_gb": [],
            "vram_values_gb": [],
            "vram_total_gb": [],
            "peak_vram_gb": [],
        }

        for heads in [32, 64]:
            self.reset_vram_tracking()

            print(f"\n  Num heads: {heads}")

            R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

            # Keys (quantized as uint8)
            k_indices = torch.randint(
                0, 16,
                (batch, heads, seq_k, head_dim),
                device="cuda",
                dtype=torch.uint8
            )
            k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1

            # Values (full precision, float16)
            v = torch.randn(batch, heads, seq_k, head_dim, device="cuda", dtype=torch.float16)

            allocated_gb, max_gb = self.log_vram("after_allocation")

            keys_gb = (k_indices.numel() * k_indices.element_size() +
                       k_norms.numel() * k_norms.element_size()) / 1e9
            values_gb = v.numel() * v.element_size() / 1e9

            print(f"    Keys (quantized): {keys_gb:.2f} GB")
            print(f"    Values (fp16): {values_gb:.2f} GB")
            print(f"    Total allocated: {allocated_gb:.2f} GB")
            print(f"    Peak: {max_gb:.2f} GB")

            test_results["num_heads"].append(heads)
            test_results["vram_keys_gb"].append(keys_gb)
            test_results["vram_values_gb"].append(values_gb)
            test_results["vram_total_gb"].append(allocated_gb)
            test_results["peak_vram_gb"].append(max_gb)

        self.results["multi_head_stress"] = test_results
        return test_results

    def test_full_attention_pipeline(self):
        """Test 5: Full attention pipeline with realistic shapes."""
        print("\n" + "="*80)
        print("TEST 5: Full Attention Pipeline (batch=1, heads=32, seq_q=1, seq_k=2048, head_dim=128)")
        print("="*80)

        batch, heads, seq_q, seq_k, head_dim = 1, 32, 1, 2048, 128
        num_bits = 4

        self.reset_vram_tracking()

        codebook = get_codebook(num_bits, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        # Realistic query, quantized keys, full-precision values
        query = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float32)
        k_indices = torch.randint(
            0, 16,
            (batch, heads, seq_k, head_dim),
            device="cuda",
            dtype=torch.uint8
        )
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1
        values = torch.randn(batch, heads, seq_k, head_dim, device="cuda", dtype=torch.float16)

        allocated_gb, _ = self.log_vram("after_allocation")

        # Run full attention pipeline
        t0 = time.perf_counter()
        output = turboquant_attention(query, k_indices, k_norms, values, R, codebook)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000

        allocated_gb_during, max_gb = self.log_vram("after_attention")

        test_results = {
            "input_shapes": {
                "query": tuple(query.shape),
                "k_indices": tuple(k_indices.shape),
                "values": tuple(values.shape),
            },
            "output_shape": tuple(output.shape),
            "elapsed_time_ms": elapsed_ms,
            "vram_before_gb": allocated_gb,
            "vram_during_gb": allocated_gb_during,
            "peak_vram_gb": max_gb,
        }

        print(f"\n  Query shape: {query.shape}")
        print(f"  Key indices shape: {k_indices.shape}")
        print(f"  Values shape: {values.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Elapsed time: {elapsed_ms:.3f} ms")
        print(f"  VRAM before: {allocated_gb:.2f} GB")
        print(f"  VRAM during: {allocated_gb_during:.2f} GB")
        print(f"  Peak VRAM: {max_gb:.2f} GB")

        self.results["full_attention_pipeline"] = test_results
        return test_results

    def test_qjl_at_scale(self):
        """Test 6: QJL correction at scale (2048 tokens)."""
        print("\n" + "="*80)
        print("TEST 6: QJL at Scale (2048 tokens, 64-dim projection)")
        print("="*80)

        batch, heads, seq_k, head_dim = 1, 32, 2048, 128
        num_bits = 4
        projection_dim = 64

        self.reset_vram_tracking()

        polarquant = PolarQuant(num_bits=4)
        qjl = QJL(projection_dim=projection_dim)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        # Original keys (full precision for comparison)
        k_original = torch.randn(batch, heads, seq_k, head_dim, device="cuda", dtype=torch.float32)

        # Quantize
        k_indices, k_norms = polarquant.quantize_kv(k_original, R)

        allocated_gb_after_quant, _ = self.log_vram("after_quantize")

        # Dequantize
        k_reconstructed = polarquant.dequantize_kv(k_indices, k_norms, R)

        # Compute QJL correction data
        correction_signs = qjl.compute_correction_data(k_original, k_reconstructed, head_dim)

        allocated_gb_after_qjl, max_gb = self.log_vram("after_qjl")

        # Memory usage
        quant_bytes = (k_indices.numel() * k_indices.element_size() +
                       k_norms.numel() * k_norms.element_size())
        qjl_bytes = correction_signs.numel() * correction_signs.element_size()
        total_quant_bytes = quant_bytes + qjl_bytes

        # Estimate sign bit overhead
        # correction_signs is uint8, but conceptually 1 bit per entry
        sign_bit_overhead_gb = (seq_k * projection_dim * batch * heads) / (8 * 1e9)

        test_results = {
            "seq_len": seq_k,
            "projection_dim": projection_dim,
            "key_indices_mb": k_indices.numel() * k_indices.element_size() / 1e6,
            "key_norms_mb": k_norms.numel() * k_norms.element_size() / 1e6,
            "qjl_signs_mb": qjl_bytes / 1e6,
            "qjl_signs_true_bits_mb": sign_bit_overhead_gb * 1000,  # convert to MB
            "total_quant_mb": total_quant_bytes / 1e6,
            "vram_after_quant_gb": allocated_gb_after_quant,
            "vram_after_qjl_gb": allocated_gb_after_qjl,
            "peak_vram_gb": max_gb,
            "reconstruction_error": (k_original - k_reconstructed).abs().mean().item(),
        }

        print(f"\n  Key indices: {test_results['key_indices_mb']:.2f} MB")
        print(f"  Key norms: {test_results['key_norms_mb']:.2f} MB")
        print(f"  QJL signs (stored as uint8): {test_results['qjl_signs_mb']:.2f} MB")
        print(f"  QJL signs (true bits): {test_results['qjl_signs_true_bits_mb']:.2f} MB")
        print(f"  Total quantization: {test_results['total_quant_mb']:.2f} MB")
        print(f"  Reconstruction error (L1): {test_results['reconstruction_error']:.4f}")
        print(f"  VRAM after quantize: {allocated_gb_after_quant:.2f} GB")
        print(f"  VRAM after QJL: {allocated_gb_after_qjl:.2f} GB")
        print(f"  Peak VRAM: {max_gb:.2f} GB")

        self.results["qjl_at_scale"] = test_results
        return test_results

    def test_peak_vram_tracking(self):
        """Test 7: Peak VRAM tracking across all tests."""
        print("\n" + "="*80)
        print("TEST 7: Peak VRAM Tracking Summary")
        print("="*80)

        # Collect peak VRAM from all previous tests
        summary = {
            "test_name": [],
            "peak_vram_gb": [],
            "description": [],
        }

        for test_name, results in self.results.items():
            if isinstance(results, dict):
                if "peak_vram_gb" in results:
                    peak = results["peak_vram_gb"]
                elif "vram_peak_gb" in results and isinstance(results["vram_peak_gb"], list):
                    peak = max(results["vram_peak_gb"])
                elif "vram_peak_gb" in results:
                    peak = results["vram_peak_gb"]
                elif "total_vram" in results:
                    peak = max(results["total_vram"])
                else:
                    continue

                summary["test_name"].append(test_name)
                summary["peak_vram_gb"].append(peak if isinstance(peak, float) else max(peak))

        self.results["peak_vram_summary"] = summary

        max_vram = max(summary["peak_vram_gb"]) if summary["peak_vram_gb"] else 0
        print(f"\n  Maximum VRAM used: {max_vram:.2f} GB / 128 GB")
        print(f"  Utilization: {(max_vram / 128) * 100:.1f}%")

        return summary

    def print_formatted_results(self):
        """Print all results as formatted tables."""
        print("\n\n" + "="*80)
        print("COMPREHENSIVE GPU LOAD TEST RESULTS")
        print("="*80)

        # Test 1: Long Sequence Stress
        if "long_sequence_stress" in self.results:
            r = self.results["long_sequence_stress"]
            print("\n1. LONG SEQUENCE STRESS")
            print("-" * 80)
            print(f"{'Seq Len':<12} {'Cache (GB)':<15} {'Peak VRAM (GB)':<15} {'Alloc (GB)':<15}")
            print("-" * 80)
            for seq, cache_gb, peak_gb, alloc_gb in zip(
                r["seq_lengths"], r["cache_size_gb"], r["total_vram"], r["vram_per_seq"]
            ):
                print(f"{seq:<12} {cache_gb:<15.2f} {peak_gb:<15.2f} {alloc_gb:<15.2f}")

        # Test 2: Triton Kernel Scaling
        if "triton_kernel_scaling" in self.results:
            r = self.results["triton_kernel_scaling"]
            print("\n2. TRITON KERNEL SCALING")
            print("-" * 80)
            print(f"{'Seq K':<12} {'Triton (ms)':<15} {'PyTorch (ms)':<15} {'Speedup':<12} {'Peak VRAM (GB)':<15}")
            print("-" * 80)
            for seq_k, triton_t, pt_t, speedup, peak in zip(
                r["seq_k_values"], r["triton_time_ms"], r["pytorch_time_ms"],
                r["speedup"], r["peak_vram_gb"]
            ):
                print(f"{seq_k:<12} {triton_t:<15.3f} {pt_t:<15.3f} {speedup:<12.2f}x {peak:<15.2f}")

        # Test 3: Sustained Decode (sample every 100 steps)
        if "sustained_decode" in self.results:
            r = self.results["sustained_decode"]
            print("\n3. SUSTAINED DECODE (every 100 steps)")
            print("-" * 80)
            print(f"{'Step':<12} {'Seq Len':<12} {'Alloc (GB)':<15} {'Peak (GB)':<15}")
            print("-" * 80)
            for i in range(0, len(r["steps"]), max(1, len(r["steps"]) // 10)):
                step = r["steps"][i]
                seq_len = r["cache_seq_len"][i]
                alloc = r["vram_allocated_gb"][i]
                peak = r["vram_peak_gb"][i]
                print(f"{step:<12} {seq_len:<12} {alloc:<15.2f} {peak:<15.2f}")

        # Test 4: Multi-Head Stress
        if "multi_head_stress" in self.results:
            r = self.results["multi_head_stress"]
            print("\n4. MULTI-HEAD STRESS")
            print("-" * 80)
            print(f"{'Heads':<12} {'Keys (GB)':<15} {'Values (GB)':<15} {'Total (GB)':<15} {'Peak (GB)':<15}")
            print("-" * 80)
            for heads, keys, vals, total, peak in zip(
                r["num_heads"], r["vram_keys_gb"], r["vram_values_gb"],
                r["vram_total_gb"], r["peak_vram_gb"]
            ):
                print(f"{heads:<12} {keys:<15.2f} {vals:<15.2f} {total:<15.2f} {peak:<15.2f}")

        # Test 5: Full Attention Pipeline
        if "full_attention_pipeline" in self.results:
            r = self.results["full_attention_pipeline"]
            print("\n5. FULL ATTENTION PIPELINE")
            print("-" * 80)
            print(f"Query: {r['input_shapes']['query']}")
            print(f"K indices: {r['input_shapes']['k_indices']}")
            print(f"Values: {r['input_shapes']['values']}")
            print(f"Output: {r['output_shape']}")
            print(f"Time: {r['elapsed_time_ms']:.3f} ms")
            print(f"VRAM before: {r['vram_before_gb']:.2f} GB")
            print(f"VRAM during: {r['vram_during_gb']:.2f} GB")
            print(f"Peak VRAM: {r['peak_vram_gb']:.2f} GB")

        # Test 6: QJL at Scale
        if "qjl_at_scale" in self.results:
            r = self.results["qjl_at_scale"]
            print("\n6. QJL AT SCALE (2048 tokens)")
            print("-" * 80)
            print(f"Seq len: {r['seq_len']}")
            print(f"Projection dim: {r['projection_dim']}")
            print(f"Key indices: {r['key_indices_mb']:.2f} MB")
            print(f"Key norms: {r['key_norms_mb']:.2f} MB")
            print(f"QJL signs (uint8): {r['qjl_signs_mb']:.2f} MB ({r['qjl_signs_true_bits_mb']:.2f} MB if 1-bit)")
            print(f"Total: {r['total_quant_mb']:.2f} MB")
            print(f"Reconstruction error (L1): {r['reconstruction_error']:.4f}")
            print(f"Peak VRAM: {r['peak_vram_gb']:.2f} GB")

        # Test 7: Peak VRAM Summary
        if "peak_vram_summary" in self.results:
            r = self.results["peak_vram_summary"]
            print("\n7. PEAK VRAM SUMMARY")
            print("-" * 80)
            print(f"{'Test':<35} {'Peak VRAM (GB)':<15}")
            print("-" * 80)
            for test, peak in zip(r["test_name"], r["peak_vram_gb"]):
                print(f"{test:<35} {peak:<15.2f}")

            max_vram = max(r["peak_vram_gb"]) if r["peak_vram_gb"] else 0
            print("-" * 80)
            print(f"{'MAXIMUM VRAM USED':<35} {max_vram:<15.2f} GB / 128 GB ({(max_vram/128)*100:.1f}%)")

        print("\n" + "="*80)


def run_all_tests():
    """Run all GPU load tests."""
    tester = GPULoadTest()

    try:
        tester.test_long_sequence_stress()
        tester.test_triton_kernel_scaling()
        tester.test_sustained_decode()
        tester.test_multi_head_stress()
        tester.test_full_attention_pipeline()
        tester.test_qjl_at_scale()
        tester.test_peak_vram_tracking()

        tester.print_formatted_results()

        return tester.results

    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


# pytest test functions
class TestGPULoad:
    """Pytest wrapper for GPU load tests."""

    def test_01_long_sequence_stress(self):
        """Test 1: Long sequence stress."""
        tester = GPULoadTest()
        result = tester.test_long_sequence_stress()
        assert result is not None
        assert len(result["seq_lengths"]) > 0

    def test_02_triton_kernel_scaling(self):
        """Test 2: Triton kernel scaling."""
        tester = GPULoadTest()
        result = tester.test_triton_kernel_scaling()
        assert result is not None
        assert len(result["seq_k_values"]) > 0
        # Triton should be reasonably fast
        assert all(t < 100 for t in result["triton_time_ms"])

    def test_03_sustained_decode(self):
        """Test 3: Sustained decode."""
        tester = GPULoadTest()
        result = tester.test_sustained_decode()
        assert result is not None
        assert len(result["steps"]) > 0

    def test_04_multi_head_stress(self):
        """Test 4: Multi-head stress."""
        tester = GPULoadTest()
        result = tester.test_multi_head_stress()
        assert result is not None
        assert len(result["num_heads"]) == 2

    def test_05_full_attention_pipeline(self):
        """Test 5: Full attention pipeline."""
        tester = GPULoadTest()
        result = tester.test_full_attention_pipeline()
        assert result is not None
        assert result["output_shape"] == (1, 32, 1, 128)

    def test_06_qjl_at_scale(self):
        """Test 6: QJL at scale."""
        tester = GPULoadTest()
        result = tester.test_qjl_at_scale()
        assert result is not None
        assert result["seq_len"] == 2048


if __name__ == "__main__":
    # Run as standalone script
    print("TurboQuant Phase 2 GPU Load Test")
    print(f"TRITON_PTXAS_PATH={os.environ.get('TRITON_PTXAS_PATH', 'NOT SET')}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    results = run_all_tests()
    if results:
        print("\n✅ All tests completed successfully!")
    else:
        print("\n❌ Tests failed")
        sys.exit(1)
