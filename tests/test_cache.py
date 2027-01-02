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

    def test_memory_usage_ratio_counts_packed_bits(self):
        """4-bit and 2-bit keys are packed, so the ratio is against fp16 vectors, not bytes."""
        for num_bits, packed_bytes in [(4, 64), (2, 32), (3, 128)]:
            cache = TurboQuantCache(num_bits=num_bits)
            k = torch.randn(1, 4, 32, 128, dtype=torch.float16)
            cache.update(k, k, layer_idx=0)

            usage = cache.memory_usage()
            assert usage["fp16_key_equivalent_bytes"] == k.numel() * 2
            assert usage["compression_ratio"] == pytest.approx(256 / (packed_bytes + 2))

    def test_seed_makes_output_reproducible(self):
        k = torch.randn(1, 4, 8, 128)
        outs = [
            TurboQuantCache(num_bits=2, seed=7).update(k, k, layer_idx=0)[0]
            for _ in range(2)
        ]
        assert torch.equal(outs[0], outs[1])

    def test_reorder_moves_quantized_values(self):
        """Beam search must move quantized values along with their keys."""
        cache = TurboQuantCache(num_bits=4, quantize_values=True)
        cache.update(torch.randn(3, 2, 4, 128), torch.randn(3, 2, 4, 128), layer_idx=0)
        layer = cache.layers[0]
        idx, norms = layer._val_indices.clone(), layer._val_norms.clone()

        order = torch.tensor([2, 0, 1])
        cache.reorder_cache(order)
        assert torch.equal(layer._val_indices, idx[order])
        assert torch.equal(layer._val_norms, norms[order])

    def test_mask_sizes_accept_length_or_positions(self):
        """transformers 5.4 changed this argument from a position tensor to a length."""
        cache = TurboQuantCache(num_bits=4)
        assert cache.get_mask_sizes(3, 0) == (3, 0)
        k = torch.randn(1, 2, 5, 128)
        cache.update(k, k, layer_idx=0)
        assert cache.get_mask_sizes(3, 0) == (8, 0)
        assert cache.get_mask_sizes(torch.arange(3), 0) == (8, 0)

    @pytest.mark.parametrize("quantize_values", [False, True])
    def test_crop_then_append(self, quantize_values):
        cache = TurboQuantCache(num_bits=4, seed=7, quantize_values=quantize_values)
        k, v = torch.randn(2, 1, 2, 6, 16, generator=torch.Generator().manual_seed(42))
        keys, values = cache.update(k, v, layer_idx=0)

        # Reject the last two draft tokens and append a different continuation.
        cache.crop(-2)
        assert cache.get_mask_sizes(1, 0) == (5, 0)
        new_k, new_v = cache.update(k[:, :, :1], v[:, :, :1], layer_idx=0)
        torch.testing.assert_close(new_k, keys[:, :, [0, 1, 2, 3, 0]])
        torch.testing.assert_close(new_v, values[:, :, [0, 1, 2, 3, 0]])

    def test_zero_crop_matches_installed_transformers(self):
        from transformers import DynamicCache

        cache, reference = TurboQuantCache(seed=7), DynamicCache()
        k, v = torch.randn(2, 1, 2, 4, 16)
        for target in (cache, reference):
            target.update(k, v, layer_idx=0)
            target.crop(0)
        assert cache.get_seq_length() == reference.get_seq_length()

    @pytest.mark.parametrize("lookup", [None, 2])
    def test_generate_with_a_tiny_random_model(self, lookup):
        """model.generate() runs on CPU with the installed transformers."""
        from transformers import Qwen3Config, Qwen3ForCausalLM

        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16,
            bos_token_id=None, eos_token_id=63, pad_token_id=0,
        )).eval()
        cache = TurboQuantCache(num_bits=4)
        out = model.generate(
            torch.tensor([[1, 2, 1, 2]]), min_new_tokens=4, max_new_tokens=4,
            prompt_lookup_num_tokens=lookup,
            past_key_values=cache, use_cache=True, do_sample=False,
        )
        assert out.shape == (1, 8)
        assert cache.get_seq_length() == 7
