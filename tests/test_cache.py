"""Tests for TurboQuantCache."""

import pytest
import torch

from turboquant.cache import TurboQuantCache


class TestTurboQuantCache:
    def test_basic_update(self):
        cache = TurboQuantCache(num_bits=4)
        k = torch.randn(1, 4, 1, 128)  # (batch, heads, seq=1, head_dim)
        v = torch.randn(1, 4, 1, 128)

        k_out, v_out = cache.update(k, v, layer_idx=0)
        assert k_out.shape == (1, 4, 1, 128)
        assert v_out.shape == (1, 4, 1, 128)

    def test_sequential_updates(self):
        """Simulate autoregressive decoding: one token at a time."""
        cache = TurboQuantCache(num_bits=4)

        for step in range(5):
            k = torch.randn(1, 4, 1, 128)
            v = torch.randn(1, 4, 1, 128)
            k_out, v_out = cache.update(k, v, layer_idx=0)

            expected_seq_len = step + 1
            assert k_out.shape == (1, 4, expected_seq_len, 128)
            assert v_out.shape == (1, 4, expected_seq_len, 128)

    def test_multi_layer(self):
        """Test multiple transformer layers."""
        cache = TurboQuantCache(num_bits=4)

        for layer in range(3):
            k = torch.randn(1, 4, 1, 128)
            v = torch.randn(1, 4, 1, 128)
            cache.update(k, v, layer_idx=layer)

        assert cache.get_seq_length(0) == 1
        assert cache.get_seq_length(1) == 1
        assert cache.get_seq_length(2) == 1

    def test_seq_length_tracking(self):
        cache = TurboQuantCache(num_bits=4)
        assert cache.get_seq_length() == 0

        k = torch.randn(1, 4, 4, 128)  # 4 tokens at once (prefill)
        v = torch.randn(1, 4, 4, 128)
        cache.update(k, v, layer_idx=0)
        assert cache.get_seq_length() == 4

        k = torch.randn(1, 4, 1, 128)  # 1 more token (decode)
        v = torch.randn(1, 4, 1, 128)
        cache.update(k, v, layer_idx=0)
        assert cache.get_seq_length() == 5

    def test_memory_usage_report(self):
        cache = TurboQuantCache(num_bits=4)
        k = torch.randn(1, 4, 32, 128)
        v = torch.randn(1, 4, 32, 128)
        cache.update(k, v, layer_idx=0)

        usage = cache.memory_usage()
        assert usage["key_indices_bytes"] > 0
        assert usage["key_norms_bytes"] > 0
        assert usage["values_bytes"] > 0
        assert usage["compression_ratio"] > 1.0  # Should compress
        assert usage["stats"]["total_tokens_quantized"] == 32

    def test_reset(self):
        cache = TurboQuantCache(num_bits=4)
        k = torch.randn(1, 4, 8, 128)
        v = torch.randn(1, 4, 8, 128)
        cache.update(k, v, layer_idx=0)

        cache.reset()
        assert cache.get_seq_length() == 0

    def test_batch_support(self):
        cache = TurboQuantCache(num_bits=4)
        k = torch.randn(4, 8, 1, 128)  # batch=4, heads=8
        v = torch.randn(4, 8, 1, 128)
        k_out, v_out = cache.update(k, v, layer_idx=0)
        assert k_out.shape == (4, 8, 1, 128)

    def test_prefill_then_decode(self):
        """Test the typical pattern: prefill multiple tokens, then decode one at a time."""
        cache = TurboQuantCache(num_bits=4)

        # Prefill: 32 tokens
        k = torch.randn(1, 4, 32, 128)
        v = torch.randn(1, 4, 32, 128)
        k_out, v_out = cache.update(k, v, layer_idx=0)
        assert k_out.shape[2] == 32

        # Decode: 1 token at a time
        for i in range(8):
            k = torch.randn(1, 4, 1, 128)
            v = torch.randn(1, 4, 1, 128)
            k_out, v_out = cache.update(k, v, layer_idx=0)
            assert k_out.shape[2] == 33 + i

    def test_output_quality(self):
        """Keys returned should be reasonably close to original."""
        cache = TurboQuantCache(num_bits=4)
        k_orig = torch.randn(1, 4, 8, 128)
        v_orig = torch.randn(1, 4, 8, 128)

        k_out, v_out = cache.update(k_orig, v_orig, layer_idx=0)

        # Values should be exact (not quantized)
        assert torch.allclose(v_out, v_orig)

        # Keys should be close (quantized)
        cos_sim = torch.nn.functional.cosine_similarity(
            k_orig.reshape(-1, 128), k_out.reshape(-1, 128), dim=-1
        )
        assert cos_sim.mean().item() > 0.75, f"Key quality too low: {cos_sim.mean():.4f}"
