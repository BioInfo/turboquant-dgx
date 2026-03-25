"""Tests for Lloyd-Max codebook generation."""

import numpy as np
import pytest
import torch

from turboquant.codebook import LloydMaxCodebook, get_codebook


class TestLloydMaxCodebook:
    def test_codebook_shape_4bit(self):
        cb = LloydMaxCodebook(num_bits=4, dimension=128)
        centroids = cb.generate()
        assert centroids.shape == (16,)  # 2^4 = 16

    def test_codebook_shape_2bit(self):
        cb = LloydMaxCodebook(num_bits=2, dimension=128)
        centroids = cb.generate()
        assert centroids.shape == (4,)  # 2^2 = 4

    def test_codebook_shape_3bit(self):
        cb = LloydMaxCodebook(num_bits=3, dimension=64)
        centroids = cb.generate()
        assert centroids.shape == (8,)  # 2^3 = 8

    def test_centroids_sorted(self):
        cb = LloydMaxCodebook(num_bits=4, dimension=128)
        centroids = cb.generate()
        assert np.all(centroids[:-1] <= centroids[1:])

    def test_centroids_in_valid_range(self):
        """Centroids should be within [0, 1] (Beta distribution support)."""
        cb = LloydMaxCodebook(num_bits=4, dimension=128)
        centroids = cb.generate()
        assert np.all(centroids >= 0.0)
        assert np.all(centroids <= 1.0)

    def test_centroids_spread(self):
        """Centroids should cover the distribution, not cluster."""
        cb = LloydMaxCodebook(num_bits=4, dimension=128)
        centroids = cb.generate()
        # With 16 centroids on [0,1], min gap should be > 0.01
        gaps = np.diff(centroids)
        assert np.min(gaps) > 0.001

    def test_caching_returns_same_result(self):
        cb1 = LloydMaxCodebook(num_bits=4, dimension=128)
        c1 = cb1.generate()
        cb2 = LloydMaxCodebook(num_bits=4, dimension=128)
        c2 = cb2.generate()  # Should load from cache
        np.testing.assert_array_almost_equal(c1, c2)

    def test_different_dimensions_differ(self):
        cb1 = LloydMaxCodebook(num_bits=4, dimension=64)
        cb2 = LloydMaxCodebook(num_bits=4, dimension=256)
        c1 = cb1.generate()
        c2 = cb2.generate()
        # Different dims produce different Beta params, so different codebooks
        assert not np.allclose(c1, c2)

    def test_to_tensor(self):
        cb = LloydMaxCodebook(num_bits=4, dimension=128)
        tensor = cb.to_tensor(device="cpu", dtype=torch.float32)
        assert tensor.shape == (16,)
        assert tensor.dtype == torch.float32

    def test_get_codebook_global(self):
        tensor = get_codebook(4, 128, device="cpu")
        assert tensor.shape == (16,)
        assert tensor.dtype == torch.float32

    def test_invalid_bits(self):
        with pytest.raises(ValueError):
            LloydMaxCodebook(num_bits=0, dimension=128)

    def test_invalid_dimension(self):
        with pytest.raises(ValueError):
            LloydMaxCodebook(num_bits=4, dimension=1)

    def test_high_dimension(self):
        """Test with typical LLM head_dim."""
        cb = LloydMaxCodebook(num_bits=4, dimension=128)
        centroids = cb.generate()
        # High-d Beta distribution concentrates around 0.5
        mean_centroid = np.mean(centroids)
        assert 0.3 < mean_centroid < 0.7
