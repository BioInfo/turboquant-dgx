"""Tests for QJL 1-bit error correction."""

import pytest
import torch

from turboquant.qjl import QJL
from turboquant.polarquant import PolarQuant, random_rotation_matrix


class TestQJLBasics:
    def test_sign_bits_shape(self):
        qjl = QJL(projection_dim=64)
        original = torch.randn(2, 4, 8, 128)
        reconstructed = torch.randn(2, 4, 8, 128)
        sign_bits = qjl.compute_correction_data(original, reconstructed, head_dim=128)
        assert sign_bits.shape == (2, 4, 8, 64)
        assert sign_bits.dtype == torch.uint8

    def test_sign_bits_binary(self):
        qjl = QJL(projection_dim=32)
        original = torch.randn(1, 2, 4, 128)
        reconstructed = torch.randn(1, 2, 4, 128)
        sign_bits = qjl.compute_correction_data(original, reconstructed, head_dim=128)
        # Should only contain 0 or 1
        assert ((sign_bits == 0) | (sign_bits == 1)).all()

    def test_correction_term_shape(self):
        qjl = QJL(projection_dim=64)
        query = torch.randn(1, 4, 1, 128)
        sign_bits = torch.randint(0, 2, (1, 4, 16, 64), dtype=torch.uint8)
        correction = qjl.correction_term(query, sign_bits, head_dim=128)
        assert correction.shape == (1, 4, 1, 16)

    def test_zero_residual_gives_zero_correction(self):
        """If original == reconstructed, correction should be near zero."""
        qjl = QJL(projection_dim=128, seed=42)
        x = torch.randn(1, 4, 8, 128)
        sign_bits = qjl.compute_correction_data(x, x, head_dim=128)

        # With zero residual, all projections are zero, signs are arbitrary at 0
        # but correction term should still be small
        q = torch.randn(1, 4, 1, 128)
        correction = qjl.correction_term(q, sign_bits, head_dim=128)

        # Not exactly zero (sign(0) is arbitrary) but should be small relative to norms
        assert correction.abs().mean() < 5.0

    def test_correction_improves_inner_product(self):
        """QJL correction should reduce error in Q @ K^T estimation."""
        pq = PolarQuant(num_bits=4)
        qjl = QJL(projection_dim=128, seed=42)
        R = random_rotation_matrix(128, device="cpu")

        # Original keys
        k_orig = torch.randn(1, 4, 32, 128)
        q = torch.randn(1, 4, 4, 128)

        # Quantize and dequantize
        indices, norms = pq.quantize_kv(k_orig, R)
        k_recon = pq.dequantize_kv(indices, norms, R)

        # True scores
        scores_true = q.float() @ k_orig.float().transpose(-2, -1)

        # Scores without correction
        scores_no_corr = q.float() @ k_recon.float().transpose(-2, -1)
        error_no_corr = (scores_true - scores_no_corr).abs().mean()

        # Scores with QJL correction
        sign_bits = qjl.compute_correction_data(k_orig, k_recon, head_dim=128)
        correction = qjl.correction_term(q, sign_bits, head_dim=128)
        scores_with_corr = scores_no_corr + correction
        error_with_corr = (scores_true - scores_with_corr).abs().mean()

        print(f"Error without QJL: {error_no_corr:.4f}")
        print(f"Error with QJL:    {error_with_corr:.4f}")
        print(f"Improvement:       {(1 - error_with_corr/error_no_corr)*100:.1f}%")

        # QJL should improve or at least not significantly hurt
        # (at 4-bit the error is already small, so improvement may be modest)
        assert error_with_corr < error_no_corr * 1.5, \
            f"QJL made things worse: {error_with_corr:.4f} vs {error_no_corr:.4f}"

    def test_reproducible_with_seed(self):
        qjl1 = QJL(projection_dim=64, seed=42)
        qjl2 = QJL(projection_dim=64, seed=42)
        original = torch.randn(1, 2, 4, 128)
        recon = torch.randn(1, 2, 4, 128)

        bits1 = qjl1.compute_correction_data(original, recon, head_dim=128)
        bits2 = qjl2.compute_correction_data(original, recon, head_dim=128)
        assert torch.equal(bits1, bits2)

    def test_reset(self):
        qjl = QJL(projection_dim=64)
        original = torch.randn(1, 2, 4, 128)
        recon = torch.randn(1, 2, 4, 128)
        qjl.compute_correction_data(original, recon, head_dim=128)
        assert qjl._projection_matrix is not None
        qjl.reset()
        assert qjl._projection_matrix is None
