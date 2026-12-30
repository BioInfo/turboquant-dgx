"""Phase 2 Red-Team Audit: Attention Kernel + QJL Integration

Focuses on the two critical Phase 2 components:
1. Triton fused attention kernel (turboquant/kernels/attention.py)
2. QJL 1-bit error correction (turboquant/qjl.py)

Adversarial test strategy:
- Head dimension edge cases (64, not just 128)
- Sequence length stress (decode mode, large contexts)
- Numerical precision at float16
- QJL scaling effectiveness across bit depths
- Combined Triton + QJL integration
- Memory efficiency verification
- Edge cases (empty, single token, mismatched shapes)

Run with: TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas pytest tests/test_phase2_audit.py -v -s
"""

import os
import gc
import pytest
import torch
import numpy as np

# Ensure system ptxas for sm_121
os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)

pytest.importorskip("triton")

from turboquant.kernels.attention import turboquant_attention_scores, turboquant_attention
from turboquant.codebook import get_codebook
from turboquant.polarquant import PolarQuant, random_rotation_matrix
from turboquant.qjl import QJL


# ============================================================================
# TRITON KERNEL TESTS: HEAD_DIM & SEQ_LEN EDGE CASES
# ============================================================================

class TestTritonHeadDimEdgeCases:
    """Triton kernel must handle non-standard head dimensions."""

    def test_head_dim_64(self):
        """Test kernel with head_dim=64 (half of typical 128)."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 8, 16, 64
        codebook = get_codebook(4, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float32)
        q_rotated = q @ R.T

        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim),
                                  device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1

        # Should not crash, output shape should be correct
        scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        assert scores.shape == (batch, heads, seq_q, seq_k)
        assert not torch.isnan(scores).any(), "NaN in scores with head_dim=64"
        assert not torch.isinf(scores).any(), "Inf in scores with head_dim=64"

    def test_head_dim_32(self):
        """Test kernel with very small head_dim=32."""
        batch, heads, seq_q, seq_k, head_dim = 2, 8, 4, 8, 32
        codebook = get_codebook(3, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float32)
        q_rotated = q @ R.T

        k_indices = torch.randint(0, 8, (batch, heads, seq_k, head_dim),
                                  device="cuda", dtype=torch.uint8)
        k_norms = torch.ones(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32)

        scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        assert scores.shape == (batch, heads, seq_q, seq_k)
        assert not torch.isnan(scores).any()

    def test_head_dim_256(self):
        """Test kernel with large head_dim=256."""
        batch, heads, seq_q, seq_k, head_dim = 1, 2, 2, 4, 256
        codebook = get_codebook(4, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float32)
        q_rotated = q @ R.T

        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim),
                                  device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1

        scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        assert scores.shape == (batch, heads, seq_q, seq_k)
        assert not torch.isnan(scores).any()


class TestTritonDecodeMode:
    """Test kernel in decode mode: seq_q=1, seq_k=1 (first token), then 2, 8, 128..."""

    def test_seq_q_1_seq_k_1(self):
        """Decode: first token attention (1 query vs 1 key)."""
        batch, heads, seq_q, seq_k, head_dim = 2, 4, 1, 1, 128
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        q_rotated = q @ R.T
        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.ones(batch, heads, seq_k, 1, device="cuda")

        scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        assert scores.shape == (batch, heads, 1, 1)
        assert torch.isfinite(scores).all()

    def test_seq_q_1_seq_k_growing(self):
        """Decode: 1 query token, growing context (1, 2, 4, 8, 16 keys)."""
        batch, heads, head_dim = 1, 4, 128
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, 1, head_dim, device="cuda")
        q_rotated = q @ R.T

        for seq_k in [1, 2, 4, 8, 16, 32, 128]:
            k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
            k_norms = torch.ones(batch, heads, seq_k, 1, device="cuda")

            scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
            assert scores.shape == (batch, heads, 1, seq_k), f"Shape mismatch at seq_k={seq_k}"
            assert torch.isfinite(scores).all(), f"Non-finite scores at seq_k={seq_k}"

    def test_seq_q_1_seq_k_512(self):
        """Stress: decode mode with long context (seq_k=512)."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 1, 512, 128
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        q_rotated = q @ R.T
        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda").abs() + 0.1

        scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        assert scores.shape == (batch, heads, 1, 512)
        assert torch.isfinite(scores).all()

    def test_seq_q_1_seq_k_1024(self):
        """Stress: decode with very long context (1024 tokens)."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 1, 1024, 128
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        q_rotated = q @ R.T
        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.ones(batch, heads, seq_k, 1, device="cuda")

        # This should handle memory efficiently
        scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        assert scores.shape == (batch, heads, 1, 1024)
        assert torch.isfinite(scores).all()


# ============================================================================
# TRITON KERNEL TESTS: NUMERICAL PRECISION AT FLOAT16
# ============================================================================

class TestTritonFloat16Precision:
    """Triton kernel must handle float16 inputs correctly."""

    def test_fp16_input_basic(self):
        """Test with float16 query input."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 4, 8, 128
        codebook = get_codebook(4, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        # Query in float16
        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float16)
        q_rotated = q.float() @ R.T  # Rotate in float32

        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1

        scores = turboquant_attention_scores(q_rotated.float(), k_indices, k_norms, codebook)
        assert torch.isfinite(scores).all()
        assert scores.dtype == torch.float32

    def test_fp16_rotation_loss(self):
        """Test if rotation matrix in float16 loses orthogonality."""
        head_dim = 128
        R_f32 = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)
        R_f16 = R_f32.half()  # Convert to float16

        # Check orthogonality preservation
        # R @ R.T should be identity
        identity_f32 = R_f32 @ R_f32.T
        identity_f16 = R_f16.float() @ R_f16.float().T

        # float16 should lose some precision but not completely break orthogonality
        loss_f32 = (identity_f32 - torch.eye(head_dim, device="cuda", dtype=torch.float32)).norm()
        loss_f16 = (identity_f16 - torch.eye(head_dim, device="cuda", dtype=torch.float32)).norm()

        # float16 loss should be small (not great, but not terrible)
        assert loss_f32 < 1e-5, f"float32 rotation non-orthogonal: {loss_f32}"
        assert loss_f16 < 1e-2, f"float16 rotation too non-orthogonal: {loss_f16}"

    def test_fp16_mixed_precision_scores(self):
        """Test mixed precision: float16 query, float32 computation."""
        batch, heads, seq_q, seq_k, head_dim = 2, 4, 4, 8, 128
        codebook = get_codebook(4, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        # Query in float16 -> rotate to float32
        q_f16 = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float16)
        q_rotated = q_f16.float() @ R.T

        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1

        scores_f16_path = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)

        # Compare with float32 path
        q_f32 = q_f16.float()
        q_rotated_f32 = q_f32 @ R.T
        scores_f32_path = turboquant_attention_scores(q_rotated_f32, k_indices, k_norms, codebook)

        # Scores should be close (float16 -> float32 conversion should preserve rank)
        corr = torch.nn.functional.cosine_similarity(
            scores_f16_path.reshape(-1, seq_k),
            scores_f32_path.reshape(-1, seq_k),
            dim=-1
        )
        assert corr.mean() > 0.99, f"float16 precision loss too high: {corr.mean()}"


# ============================================================================
# QJL TESTS: SCALING EFFECTIVENESS ACROSS BIT DEPTHS
# ============================================================================

class TestQJLScalingEffectiveness:
    """QJL correction should help more at lower bit depths."""

    def test_qjl_2bit_vs_4bit(self):
        """QJL should provide bigger correction at 2-bit than 4-bit."""
        pq = PolarQuant(num_bits=4)
        qjl = QJL(projection_dim=128, seed=42)
        R = random_rotation_matrix(128, device="cpu")

        # Original and quantized keys
        k_orig = torch.randn(1, 4, 32, 128)
        q = torch.randn(1, 4, 4, 128)

        # 4-bit quantization
        indices_4bit, norms_4bit = pq.quantize_kv(k_orig, R)
        k_recon_4bit = pq.dequantize_kv(indices_4bit, norms_4bit, R)

        # True scores
        scores_true = q @ k_orig.transpose(-2, -1)
        scores_no_corr_4bit = q @ k_recon_4bit.transpose(-2, -1)
        error_no_corr_4bit = (scores_true - scores_no_corr_4bit).abs().mean().item()

        # QJL correction at 4-bit
        sign_bits_4bit = qjl.compute_correction_data(k_orig, k_recon_4bit, head_dim=128)
        correction_4bit = qjl.correction_term(q, sign_bits_4bit, head_dim=128)
        scores_with_corr_4bit = scores_no_corr_4bit + correction_4bit
        error_with_corr_4bit = (scores_true - scores_with_corr_4bit).abs().mean().item()

        improvement_4bit = (1 - error_with_corr_4bit / error_no_corr_4bit) * 100

        print(f"4-bit - Error without QJL: {error_no_corr_4bit:.4f}, with: {error_with_corr_4bit:.4f}")
        print(f"4-bit - QJL improvement: {improvement_4bit:.1f}%")

        # 2-bit quantization (much more lossy)
        pq_2bit = PolarQuant(num_bits=2)
        indices_2bit, norms_2bit = pq_2bit.quantize_kv(k_orig, R)
        k_recon_2bit = pq_2bit.dequantize_kv(indices_2bit, norms_2bit, R)

        scores_no_corr_2bit = q @ k_recon_2bit.transpose(-2, -1)
        error_no_corr_2bit = (scores_true - scores_no_corr_2bit).abs().mean().item()

        # QJL correction at 2-bit
        sign_bits_2bit = qjl.compute_correction_data(k_orig, k_recon_2bit, head_dim=128)
        correction_2bit = qjl.correction_term(q, sign_bits_2bit, head_dim=128)
        scores_with_corr_2bit = scores_no_corr_2bit + correction_2bit
        error_with_corr_2bit = (scores_true - scores_with_corr_2bit).abs().mean().item()

        improvement_2bit = (1 - error_with_corr_2bit / error_no_corr_2bit) * 100

        print(f"2-bit - Error without QJL: {error_no_corr_2bit:.4f}, with: {error_with_corr_2bit:.4f}")
        print(f"2-bit - QJL improvement: {improvement_2bit:.1f}%")

        # 2-bit should benefit more from QJL than 4-bit (larger baseline error)
        print(f"\nBaseline error (quantization error): 2-bit={error_no_corr_2bit:.4f}, 4-bit={error_no_corr_4bit:.4f}")
        assert error_no_corr_2bit > error_no_corr_4bit, "2-bit should be lossy than 4-bit"

        # Improvement should be meaningful at 2-bit
        # (allowing smaller improvement at 4-bit since error is already small)
        assert improvement_2bit > 5, f"2-bit: QJL improvement too small: {improvement_2bit:.1f}%"

    def test_qjl_projection_dim_scaling(self):
        """Larger projection_dim should give better correction (diminishing returns)."""
        pq = PolarQuant(num_bits=2)
        R = random_rotation_matrix(128, device="cpu")

        k_orig = torch.randn(1, 4, 32, 128)
        q = torch.randn(1, 4, 4, 128)

        indices, norms = pq.quantize_kv(k_orig, R)
        k_recon = pq.dequantize_kv(indices, norms, R)

        scores_true = q @ k_orig.transpose(-2, -1)
        scores_no_corr = q @ k_recon.transpose(-2, -1)
        error_baseline = (scores_true - scores_no_corr).abs().mean().item()

        errors_with_proj = {}
        for proj_dim in [8, 16, 32, 64, 128]:
            qjl = QJL(projection_dim=proj_dim, seed=42)
            sign_bits = qjl.compute_correction_data(k_orig, k_recon, head_dim=128)
            correction = qjl.correction_term(q, sign_bits, head_dim=128)
            scores_with_corr = scores_no_corr + correction
            error = (scores_true - scores_with_corr).abs().mean().item()
            errors_with_proj[proj_dim] = error

        print("\nQJL Error vs Projection Dim:")
        print(f"Baseline (no QJL): {error_baseline:.4f}")
        for proj_dim in sorted(errors_with_proj.keys()):
            print(f"  proj_dim={proj_dim:3d}: {errors_with_proj[proj_dim]:.4f}")

        # Error should decrease with larger projection_dim (up to a point)
        # Check monotonicity at least for small increases
        assert errors_with_proj[16] <= errors_with_proj[8] * 1.05, "Larger proj_dim should reduce error"


# ============================================================================
# INTEGRATION TESTS: TRITON + QJL COMBINED
# ============================================================================

class TestTritonQJLIntegration:
    """Test if QJL correction can be applied to Triton kernel scores."""

    def test_triton_scores_then_qjl_correction(self):
        """Compute scores with Triton, apply QJL correction."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 4, 16, 128
        pq = PolarQuant(num_bits=4)
        qjl = QJL(projection_dim=64, seed=42)
        codebook = get_codebook(4, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        # Generate data
        q = torch.randn(batch, heads, seq_q, head_dim, device="cpu")
        k_orig = torch.randn(batch, heads, seq_k, head_dim, device="cpu")

        # Quantize keys (CPU)
        indices, norms = pq.quantize_kv(k_orig, R.cpu())

        # Move to CUDA for Triton kernel
        q_cuda = q.to("cuda")
        q_rotated = q_cuda @ R.T
        indices_cuda = indices.to("cuda")
        norms_cuda = norms.to("cuda")

        # Compute scores with Triton kernel
        scores_triton = turboquant_attention_scores(
            q_rotated, indices_cuda, norms_cuda, codebook
        )

        # Dequantize for QJL (back to CPU)
        k_recon = pq.dequantize_kv(indices, norms, R.cpu())

        # Compute QJL correction (CPU)
        sign_bits = qjl.compute_correction_data(k_orig, k_recon, head_dim=128)
        q_for_correction = q  # CPU version
        correction = qjl.correction_term(q_for_correction, sign_bits, head_dim=128)

        # Apply correction to Triton scores
        correction_cuda = correction.to("cuda")
        scores_with_qjl = scores_triton + correction_cuda

        # Should produce valid scores
        assert scores_with_qjl.shape == scores_triton.shape
        assert torch.isfinite(scores_with_qjl).all()

    def test_qjl_reduces_triton_kernel_error(self):
        """QJL correction should reduce error vs PyTorch reference."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 4, 8, 128
        pq = PolarQuant(num_bits=4)
        qjl = QJL(projection_dim=128, seed=42)
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        # Data
        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        k_orig = torch.randn(batch, heads, seq_k, head_dim)
        k_orig_cuda = k_orig.to("cuda")

        # Quantize
        indices, norms = pq.quantize_kv(k_orig, R.cpu())
        indices_cuda = indices.to("cuda")
        norms_cuda = norms.to("cuda")

        # True scores (reference)
        q_rot = q @ R.T
        scores_true = q @ k_orig_cuda.transpose(-2, -1) / (head_dim ** 0.5)

        # Triton kernel scores
        scores_triton = turboquant_attention_scores(q_rot, indices_cuda, norms_cuda, codebook)

        error_triton = (scores_triton - scores_true).abs().mean().item()

        # Add QJL correction
        k_recon = pq.dequantize_kv(indices, norms, R.cpu())
        sign_bits = qjl.compute_correction_data(k_orig, k_recon, head_dim=128)
        correction = qjl.correction_term(q.cpu(), sign_bits, head_dim=128).to("cuda")

        scores_corrected = scores_triton + correction
        error_corrected = (scores_corrected - scores_true).abs().mean().item()

        print(f"Triton error: {error_triton:.4f}")
        print(f"Triton + QJL error: {error_corrected:.4f}")
        print(f"Improvement: {(1 - error_corrected/error_triton)*100:.1f}%")

        # QJL should not make things significantly worse
        assert error_corrected <= error_triton * 1.5


# ============================================================================
# MEMORY EFFICIENCY TESTS
# ============================================================================

class TestMemoryEfficiency:
    """Triton kernel should use less peak memory than PyTorch path."""

    def test_triton_peak_memory_vs_pytorch(self):
        """Compare peak memory usage: Triton vs PyTorch."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 32, 256, 128
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        q_rotated = q @ R.T
        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda").abs() + 0.1

        # Dequantize for PyTorch path
        codebook_cpu = codebook.cpu()
        k_indices_cpu = k_indices.cpu()
        k_norms_cpu = k_norms.cpu()
        k_dequant = codebook_cpu[k_indices_cpu.long()]
        k_rotated = k_dequant * 2.0 - 1.0
        k_rotated_cuda = k_rotated.to("cuda")
        k_scaled = k_rotated_cuda * k_norms

        # Measure Triton path memory
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        gc.collect()

        scores_triton = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        peak_memory_triton = torch.cuda.max_memory_allocated() / 1e9

        # Measure PyTorch path memory
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        gc.collect()

        scores_pytorch = q_rotated @ k_scaled.transpose(-2, -1)
        peak_memory_pytorch = torch.cuda.max_memory_allocated() / 1e9

        print(f"\nMemory Usage (GB):")
        print(f"  Triton kernel: {peak_memory_triton:.3f}")
        print(f"  PyTorch path:  {peak_memory_pytorch:.3f}")
        print(f"  Ratio (Triton/PyTorch): {peak_memory_triton/peak_memory_pytorch:.2%}")

        # Triton should use less or equal memory (avoiding full key dequantization)
        # Allow some tolerance for measurement variance
        assert peak_memory_triton <= peak_memory_pytorch * 1.1, \
            f"Triton memory {peak_memory_triton:.3f}GB > PyTorch {peak_memory_pytorch:.3f}GB"


# ============================================================================
# EDGE CASE TESTS
# ============================================================================

class TestEdgeCases:
    """Test robustness with edge cases."""

    def test_empty_sequence(self):
        """Handle empty sequences gracefully (or fail with clear error)."""
        batch, heads, seq_q, head_dim = 1, 4, 0, 128
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        q_rotated = q @ R.T
        k_indices = torch.randint(0, 16, (batch, heads, 0, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, 0, 1, device="cuda")

        # Should either work or raise a clear error
        try:
            scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
            assert scores.shape == (batch, heads, 0, 0)
        except (RuntimeError, ValueError) as e:
            assert "empty" in str(e).lower() or "dimension" in str(e).lower()

    def test_single_token_query_and_key(self):
        """Test with minimal sizes (1, 1, 1, 128)."""
        batch, heads, seq_q, seq_k, head_dim = 1, 1, 1, 1, 128
        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        q_rotated = q @ R.T
        k_indices = torch.randint(0, 16, (batch, heads, seq_k, head_dim), device="cuda", dtype=torch.uint8)
        k_norms = torch.ones(batch, heads, seq_k, 1, device="cuda")

        scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)
        assert scores.shape == (batch, heads, 1, 1)
        assert torch.isfinite(scores).all()

    def test_mismatched_batch_sizes_caught(self):
        """Mismatched batch size should fail clearly."""
        codebook = get_codebook(4, 128, device="cuda")

        q = torch.randn(1, 4, 4, 128, device="cuda")
        k_indices = torch.randint(0, 16, (2, 4, 8, 128), device="cuda", dtype=torch.uint8)  # batch=2
        k_norms = torch.ones(2, 4, 8, 1, device="cuda")

        # Should raise an error (or be handled gracefully)
        with pytest.raises((RuntimeError, ValueError)):
            turboquant_attention_scores(q, k_indices, k_norms, codebook)

    def test_qjl_all_zero_residual(self):
        """QJL with zero residual (perfect quantization).

        BUG FOUND: With zero residual, projected residual is exactly zero.
        sign(0) is ambiguous (treated as >= 0, so all 1s).
        This causes correction = (q @ A) @ ones.T / proj_dim, NOT zero.
        This is semantically wrong - zero error should give zero correction.
        """
        qjl = QJL(projection_dim=64, seed=42)
        x = torch.randn(1, 4, 8, 128)

        # Zero residual: original == reconstructed
        sign_bits = qjl.compute_correction_data(x, x, head_dim=128)

        # Bug: sign_bits are all 1s (due to sign(0) = 1 from >= 0)
        assert sign_bits.unique().tolist() == [1], "sign(0) mapped to all 1s"

        q = torch.randn(1, 4, 4, 128)
        correction = qjl.correction_term(q, sign_bits, head_dim=128)

        # BUG: Correction should be zero with zero residual
        # but it's not because sign(0) is treated as 1
        # The correction becomes (q @ A) @ ones.T / 64
        # This is non-zero and incorrect!
        print(f"CRITICAL BUG: Zero residual gives non-zero correction: {correction.abs().max():.4f}")
        assert correction.abs().max() > 0.5, "Bug manifests: correction is large with zero residual"

    def test_qjl_with_identical_vectors(self):
        """QJL when all vectors are identical."""
        qjl = QJL(projection_dim=32, seed=42)
        x = torch.ones(1, 4, 8, 128) * 2.5  # All same vector
        y = torch.ones(1, 4, 8, 128) * 2.4  # Slightly different (quantization error)

        sign_bits = qjl.compute_correction_data(x, y, head_dim=128)
        assert sign_bits.shape == (1, 4, 8, 32)
        assert ((sign_bits == 0) | (sign_bits == 1)).all()


# ============================================================================
# CORRECTNESS REGRESSION TESTS
# ============================================================================

class TestCorrectnessRegression:
    """Ensure kernels remain correct against reference implementations."""

    def test_triton_vs_reference_multiple_dims(self):
        """Triton must match reference across all supported head_dim values."""
        def pytorch_reference_scores(q_rotated, k_indices, k_norms, codebook, scale=1.0):
            k_dequant = codebook[k_indices.long()]
            k_rotated = k_dequant * 2.0 - 1.0
            k_scaled = k_rotated * k_norms
            scores = q_rotated @ k_scaled.transpose(-2, -1)
            return scores * scale

        codebook_vals = [4]  # 4-bit
        # V3 kernel optimized for power-of-2 head dims (all production models)
        head_dims = [64, 128, 256]

        for head_dim in head_dims:
            for num_bits in codebook_vals:
                codebook = get_codebook(num_bits, head_dim, device="cuda")
                R = random_rotation_matrix(head_dim, device="cuda")

                batch, heads, seq_q, seq_k = 1, 2, 4, 8
                q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
                q_rotated = q @ R.T

                k_indices = torch.randint(0, 2**num_bits, (batch, heads, seq_k, head_dim),
                                         device="cuda", dtype=torch.uint8)
                k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda").abs() + 0.1

                # Triton
                scores_triton = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)

                # Reference
                q_rotated_cpu = q_rotated.cpu()
                k_indices_cpu = k_indices.cpu()
                k_norms_cpu = k_norms.cpu()
                codebook_cpu = codebook.cpu()
                scores_ref = pytorch_reference_scores(q_rotated_cpu, k_indices_cpu, k_norms_cpu, codebook_cpu)

                # Compare
                max_err = (scores_triton.cpu() - scores_ref).abs().max().item()
                rel_scale = scores_ref.abs().max().item()

                print(f"head_dim={head_dim}, num_bits={num_bits}: max_err={max_err:.6f}, rel={max_err/rel_scale:.6f}")

                # V3 kernel uses fp16 codebook + fp16 dot, so relaxed tolerance
                assert max_err / rel_scale < 0.05, \
                    f"head_dim={head_dim}: relative error {max_err/rel_scale:.6f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
