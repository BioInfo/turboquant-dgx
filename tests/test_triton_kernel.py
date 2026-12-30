"""Tests for Triton fused attention kernel.

Compares Triton kernel output against PyTorch reference implementation.
Requires GPU and TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas.
"""

import os
import pytest
import torch

# Ensure system ptxas for sm_121
os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)

pytest.importorskip("triton")

from turboquant.codebook import get_codebook
from turboquant.polarquant import PolarQuant, random_rotation_matrix
from turboquant.kernels.attention import turboquant_attention_scores, turboquant_attention


def _pytorch_reference_scores(q_rotated, k_indices, k_norms, codebook, scale=1.0):
    """PyTorch reference: dequantize keys then compute Q @ K^T."""
    # Dequantize
    k_dequant = codebook[k_indices.long()]  # lookup
    k_rotated = k_dequant * 2.0 - 1.0  # unmap [0,1] -> [-1,1]
    # Scale by norms
    k_scaled = k_rotated * k_norms
    # Q @ K^T
    scores = q_rotated.float() @ k_scaled.float().transpose(-2, -1)
    return scores * scale


class TestTritonQKScores:
    def test_basic_correctness(self):
        """Triton kernel should match PyTorch reference."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 4, 8, 128
        num_bits = 4

        codebook = get_codebook(num_bits, head_dim, device="cuda", dtype=torch.float32)
        R = random_rotation_matrix(head_dim, device="cuda", dtype=torch.float32)

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda", dtype=torch.float32)
        q_rotated = q @ R.T

        k_indices = torch.randint(0, 2**num_bits, (batch, heads, seq_k, head_dim),
                                  device="cuda", dtype=torch.uint8)
        k_norms = torch.randn(batch, heads, seq_k, 1, device="cuda", dtype=torch.float32).abs() + 0.1

        # Triton
        scores_triton = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook)

        # PyTorch reference
        scores_ref = _pytorch_reference_scores(q_rotated, k_indices, k_norms, codebook)

        # Compare
        cos_sim = torch.nn.functional.cosine_similarity(
            scores_triton.reshape(-1, seq_k),
            scores_ref.reshape(-1, seq_k),
            dim=-1
        )
        assert cos_sim.mean() > 0.99, f"Cosine similarity too low: {cos_sim.mean():.6f}"

        # Absolute tolerance
        max_err = (scores_triton - scores_ref).abs().max()
        rel_scale = scores_ref.abs().max()
        assert max_err / rel_scale < 0.01, f"Max relative error: {max_err/rel_scale:.6f}"

    def test_different_seq_lengths(self):
        """Test with various sequence lengths."""
        codebook = get_codebook(4, 128, device="cuda")
        R = random_rotation_matrix(128, device="cuda")

        for seq_q, seq_k in [(1, 16), (8, 8), (1, 128), (4, 64)]:
            q = torch.randn(1, 2, seq_q, 128, device="cuda") @ R.T
            k_idx = torch.randint(0, 16, (1, 2, seq_k, 128), device="cuda", dtype=torch.uint8)
            k_n = torch.randn(1, 2, seq_k, 1, device="cuda").abs() + 0.1

            scores_triton = turboquant_attention_scores(q, k_idx, k_n, codebook)
            scores_ref = _pytorch_reference_scores(q, k_idx, k_n, codebook)

            max_err = (scores_triton - scores_ref).abs().max()
            assert max_err < scores_ref.abs().max() * 0.02, \
                f"seq_q={seq_q}, seq_k={seq_k}: error {max_err:.6f}"

    def test_batch_support(self):
        """Test with batch > 1."""
        codebook = get_codebook(4, 128, device="cuda")
        R = random_rotation_matrix(128, device="cuda")

        q = torch.randn(4, 8, 1, 128, device="cuda") @ R.T
        k_idx = torch.randint(0, 16, (4, 8, 32, 128), device="cuda", dtype=torch.uint8)
        k_n = torch.randn(4, 8, 32, 1, device="cuda").abs() + 0.1

        scores_triton = turboquant_attention_scores(q, k_idx, k_n, codebook)
        scores_ref = _pytorch_reference_scores(q, k_idx, k_n, codebook)

        assert scores_triton.shape == (4, 8, 1, 32)
        max_err = (scores_triton - scores_ref).abs().max()
        assert max_err < scores_ref.abs().max() * 0.02

    def test_2bit_codebook(self):
        """Test with 2-bit quantization (4 centroids).
        Note: V3 kernel uses fp16 codebook, so slightly less precise than float32 reference.
        """
        codebook = get_codebook(2, 128, device="cuda")
        R = random_rotation_matrix(128, device="cuda")

        q = torch.randn(1, 4, 4, 128, device="cuda") @ R.T
        k_idx = torch.randint(0, 4, (1, 4, 16, 128), device="cuda", dtype=torch.uint8)
        k_n = torch.randn(1, 4, 16, 1, device="cuda").abs() + 0.1

        scores_triton = turboquant_attention_scores(q, k_idx, k_n, codebook)
        scores_ref = _pytorch_reference_scores(q, k_idx, k_n, codebook)

        # Relaxed tolerance for 2-bit with fp16 kernel (0.13% relative error typical)
        cos_sim = torch.nn.functional.cosine_similarity(
            scores_triton.reshape(-1, 16), scores_ref.reshape(-1, 16), dim=-1
        ).mean()
        assert cos_sim > 0.999, f"2-bit cosine sim: {cos_sim:.6f}"


class TestTritonFullAttention:
    def test_full_attention_output_shape(self):
        """Test turboquant_attention returns correct shape."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 1, 16, 128

        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        k_idx = torch.randint(0, 16, (batch, heads, seq_k, head_dim),
                              device="cuda", dtype=torch.uint8)
        k_n = torch.randn(batch, heads, seq_k, 1, device="cuda").abs() + 0.1
        v = torch.randn(batch, heads, seq_k, head_dim, device="cuda")

        out = turboquant_attention(q, k_idx, k_n, v, R, codebook)
        assert out.shape == (batch, heads, seq_q, head_dim)

    def test_full_attention_vs_pytorch(self):
        """Compare full attention output against PyTorch reference."""
        batch, heads, seq_q, seq_k, head_dim = 1, 4, 4, 16, 128
        scale = 1.0 / (head_dim ** 0.5)

        codebook = get_codebook(4, head_dim, device="cuda")
        R = random_rotation_matrix(head_dim, device="cuda")

        q = torch.randn(batch, heads, seq_q, head_dim, device="cuda")
        k_idx = torch.randint(0, 16, (batch, heads, seq_k, head_dim),
                              device="cuda", dtype=torch.uint8)
        k_n = torch.randn(batch, heads, seq_k, 1, device="cuda").abs() + 0.1
        v = torch.randn(batch, heads, seq_k, head_dim, device="cuda")

        # Triton path
        out_triton = turboquant_attention(q, k_idx, k_n, v, R, codebook)

        # PyTorch reference path
        q_rot = q.float() @ R.float().T
        scores_ref = _pytorch_reference_scores(q_rot, k_idx, k_n, codebook, scale=scale)
        weights_ref = torch.nn.functional.softmax(scores_ref, dim=-1)
        out_ref = weights_ref @ v.float()

        # Compare
        cos_sim = torch.nn.functional.cosine_similarity(
            out_triton.reshape(-1, head_dim).float(),
            out_ref.reshape(-1, head_dim),
            dim=-1
        )
        assert cos_sim.mean() > 0.99, f"Full attention cosine sim: {cos_sim.mean():.6f}"
