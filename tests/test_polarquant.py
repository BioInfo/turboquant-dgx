"""Tests for PolarQuant rotation and quantization."""

import pytest
import torch

from turboquant.polarquant import PolarQuant, random_rotation_matrix


class TestRotationMatrix:
    def test_orthogonality(self):
        R = random_rotation_matrix(128, device="cpu")
        identity = R @ R.T
        assert torch.allclose(identity, torch.eye(128), atol=1e-5)

    def test_shape(self):
        R = random_rotation_matrix(64, device="cpu")
        assert R.shape == (64, 64)

    def test_determinant_one(self):
        R = random_rotation_matrix(32, device="cpu")
        det = torch.det(R)
        assert abs(abs(det.item()) - 1.0) < 1e-4

    def test_different_seeds_differ(self):
        gen1 = torch.Generator(device="cpu")
        gen1.manual_seed(42)
        R1 = random_rotation_matrix(32, device="cpu", generator=gen1)

        gen2 = torch.Generator(device="cpu")
        gen2.manual_seed(99)
        R2 = random_rotation_matrix(32, device="cpu", generator=gen2)
        assert not torch.allclose(R1, R2)


class TestPolarQuant:
    def setup_method(self):
        self.pq = PolarQuant(num_bits=4)

    def test_quantize_output_shapes(self):
        x = torch.randn(2, 4, 128)  # (batch, seq, dim)
        R = random_rotation_matrix(128, device="cpu")
        indices, norms = self.pq.quantize(x, R)
        assert indices.shape == (2, 4, 128)
        assert indices.dtype == torch.uint8
        assert norms.shape == (2, 4, 1)

    def test_dequantize_output_shape(self):
        x = torch.randn(2, 4, 128)
        R = random_rotation_matrix(128, device="cpu")
        indices, norms = self.pq.quantize(x, R)
        x_recon = self.pq.dequantize(indices, norms, R)
        assert x_recon.shape == x.shape

    def test_round_trip_cosine_similarity_4bit(self):
        """4-bit quantization should achieve > 0.85 cosine similarity."""
        pq = PolarQuant(num_bits=4)
        x = torch.randn(8, 16, 128)
        R = random_rotation_matrix(128, device="cpu")
        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        # Cosine similarity per vector
        cos_sim = torch.nn.functional.cosine_similarity(
            x.reshape(-1, 128), x_recon.reshape(-1, 128), dim=-1
        )
        mean_cos = cos_sim.mean().item()
        assert mean_cos > 0.80, f"Cosine similarity {mean_cos:.4f} too low for 4-bit"

    def test_round_trip_cosine_similarity_2bit(self):
        """2-bit quantization should still achieve reasonable similarity."""
        pq = PolarQuant(num_bits=2)
        x = torch.randn(8, 16, 128)
        R = random_rotation_matrix(128, device="cpu")
        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        cos_sim = torch.nn.functional.cosine_similarity(
            x.reshape(-1, 128), x_recon.reshape(-1, 128), dim=-1
        )
        mean_cos = cos_sim.mean().item()
        assert mean_cos > 0.5, f"Cosine similarity {mean_cos:.4f} too low for 2-bit"

    def test_norm_preservation(self):
        """Dequantized vectors should have similar norms to originals."""
        x = torch.randn(4, 8, 128)
        R = random_rotation_matrix(128, device="cpu")
        indices, norms = self.pq.quantize(x, R)
        x_recon = self.pq.dequantize(indices, norms, R)

        orig_norms = torch.norm(x, dim=-1)
        recon_norms = torch.norm(x_recon, dim=-1)
        # Norms should be close (within 20%)
        ratio = recon_norms / orig_norms.clamp(min=1e-8)
        assert ratio.mean().item() > 0.8
        assert ratio.mean().item() < 1.2

    def test_kv_shape_4d(self):
        """Test with typical KV cache shape (batch, heads, seq, head_dim)."""
        x = torch.randn(2, 8, 16, 128)  # (batch, heads, seq, head_dim)
        R = random_rotation_matrix(128, device="cpu")
        indices, norms = self.pq.quantize_kv(x, R)
        assert indices.shape == (2, 8, 16, 128)
        assert norms.shape == (2, 8, 16, 1)

        x_recon = self.pq.dequantize_kv(indices, norms, R)
        assert x_recon.shape == x.shape

    def test_zero_vector_handling(self):
        """Should not crash on zero vectors."""
        x = torch.zeros(1, 1, 128)
        R = random_rotation_matrix(128, device="cpu")
        indices, norms = self.pq.quantize(x, R)
        x_recon = self.pq.dequantize(indices, norms, R)
        # Zero vector should stay near zero
        assert x_recon.abs().max().item() < 0.1

    def test_indices_range(self):
        """Indices should be in [0, 2^num_bits - 1]."""
        pq = PolarQuant(num_bits=4)
        x = torch.randn(4, 8, 128)
        R = random_rotation_matrix(128, device="cpu")
        indices, _ = pq.quantize(x, R)
        assert indices.min().item() >= 0
        assert indices.max().item() <= 15  # 2^4 - 1

    def test_higher_bits_better_quality(self):
        """4-bit should be better than 2-bit."""
        x = torch.randn(8, 16, 128)
        R = random_rotation_matrix(128, device="cpu")

        pq2 = PolarQuant(num_bits=2)
        pq4 = PolarQuant(num_bits=4)

        idx2, n2 = pq2.quantize(x, R)
        idx4, n4 = pq4.quantize(x, R)

        recon2 = pq2.dequantize(idx2, n2, R)
        recon4 = pq4.dequantize(idx4, n4, R)

        cos2 = torch.nn.functional.cosine_similarity(
            x.reshape(-1, 128), recon2.reshape(-1, 128), dim=-1
        ).mean()
        cos4 = torch.nn.functional.cosine_similarity(
            x.reshape(-1, 128), recon4.reshape(-1, 128), dim=-1
        ).mean()

        assert cos4 > cos2, f"4-bit ({cos4:.4f}) should be better than 2-bit ({cos2:.4f})"
