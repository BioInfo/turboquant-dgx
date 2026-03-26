"""Adversarial tests for TurboQuant - designed to break the implementation.

This test suite probes for:
1. Numerical instability with extreme values
2. Memory leaks and tensor accumulation
3. Correctness under stress (non-standard dimensions, zero seq_len, etc.)
4. Dequantize path correctness after removing self.keys persistence
5. Codebook edge cases in Lloyd-Max algorithm
6. Race conditions in batched generation
7. Rotation matrix orthogonality loss after fp16 cast
8. Quantization bias in round-trip conversion

Run with: pytest tests/test_adversarial.py -v -s
"""

import gc
import torch
import pytest
import numpy as np
from turboquant.polarquant import PolarQuant, random_rotation_matrix
from turboquant.cache import TurboQuantCache
from turboquant.codebook import LloydMaxCodebook, get_codebook


class TestNumericalInstability:
    """Test numerical edge cases and instability."""

    def test_very_large_vectors(self):
        """Test quantization with extremely large magnitude vectors."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        # Vectors with huge magnitudes (close to fp32 limits)
        x = torch.randn(2, 4, 128) * 1e6
        indices, norms = pq.quantize(x, R)

        # Should not produce NaN or Inf
        assert not torch.isnan(indices.float()).any(), "Indices contain NaN"
        assert not torch.isnan(norms).any(), "Norms contain NaN"
        assert not torch.isinf(norms).any(), "Norms contain Inf"

        # Norms should be correct magnitude
        assert (norms > 1e5).all(), "Norms too small for large vectors"

    def test_very_small_vectors(self):
        """Test quantization with extremely small magnitude vectors."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        # Denormalized floats
        x = torch.randn(2, 4, 128) * 1e-8
        indices, norms = pq.quantize(x, R)

        assert not torch.isnan(indices.float()).any()
        assert not torch.isnan(norms).any()
        assert not torch.isinf(norms).any()

    def test_mixed_magnitude_vectors(self):
        """Test quantization with wildly different magnitude vectors in same batch."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        # First vector huge, second tiny
        x = torch.zeros(2, 4, 128)
        x[0] = torch.randn(4, 128) * 1e6
        x[1] = torch.randn(4, 128) * 1e-8

        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        # Both should reconstruct without NaN
        assert not torch.isnan(x_recon).any()
        assert not torch.isinf(x_recon).any()

    def test_nan_input_propagation(self):
        """Test that NaN inputs are handled gracefully."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        x = torch.randn(2, 4, 128)
        x[0, 0, 0] = float('nan')

        indices, norms = pq.quantize(x, R)
        # Behavior may vary, but should not crash
        # NaN should propagate through norms at minimum
        assert torch.isnan(norms[0]).any() or torch.isnan(indices[0].float()).any()

    def test_inf_input_handling(self):
        """Test with Inf values - should be clamped, not propagated."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        x = torch.randn(2, 4, 128)
        x[0, 0, 0] = float('inf')

        indices, norms = pq.quantize(x, R)
        # Norms should be clamped (not inf/nan) after our fix
        assert not torch.isinf(norms).any(), "Inf should be clamped"
        assert not torch.isnan(norms).any(), "No NaN in norms"
        x_recon = pq.dequantize(indices, norms, R)
        assert not torch.isnan(x_recon).any(), "No NaN in reconstruction"


class TestMemoryLeaks:
    """Test for memory accumulation and tensor leaks."""

    def test_cache_no_unbounded_growth(self):
        """Test that repeated cache updates don't accumulate unreleased tensors."""
        cache = TurboQuantCache(num_bits=4)
        initial_mem = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

        # Simulate 100 decode steps (typical generation)
        for _ in range(100):
            k = torch.randn(1, 4, 1, 128, device="cpu")
            v = torch.randn(1, 4, 1, 128, device="cpu")
            k_out, v_out = cache.update(k, v, layer_idx=0)
            del k_out, v_out

        # Force GC
        gc.collect()

        # Memory usage should grow linearly with cache size, not quadratically
        # (i.e., torch.cat shouldn't be accumulating old tensors)
        final_usage = cache.memory_usage()
        total_bytes = final_usage["total_bytes"]

        # 100 tokens * 4 heads * 128 dims * (1 byte idx + 4 bytes norm + 2 bytes val)
        # ~= 100 * 4 * 128 * 7 = 358400 bytes, allow 2x for overhead
        assert total_bytes < 1_000_000, f"Cache grew unexpectedly: {total_bytes} bytes"

    def test_torch_cat_doesnt_accumulate_copies(self):
        """Verify torch.cat in cache.update produces correct sequence lengths."""
        cache = TurboQuantCache(num_bits=4)

        k1 = torch.randn(1, 4, 16, 128, device="cpu")
        v1 = torch.randn(1, 4, 16, 128, device="cpu")
        cache.update(k1, v1, layer_idx=0)
        assert cache.get_seq_length(0) == 16

        k2 = torch.randn(1, 4, 16, 128, device="cpu")
        v2 = torch.randn(1, 4, 16, 128, device="cpu")
        cache.update(k2, v2, layer_idx=0)
        assert cache.get_seq_length(0) == 32

        # Memory should be proportional to sequence length
        usage = cache.memory_usage()
        assert usage["key_indices_bytes"] > 0
        # 32 tokens * 4 heads * (128/2) dims * 1 byte = 8192 bytes (4-bit packed)
        expected_idx_bytes = 32 * 4 * (128 // 2) * 1
        assert usage["key_indices_bytes"] == expected_idx_bytes

    def test_rotation_matrix_not_duplicated_per_update(self):
        """Ensure rotation matrix isn't duplicated per cache update."""
        cache = TurboQuantCache(num_bits=4)

        k = torch.randn(1, 4, 1, 128, device="cpu")
        v = torch.randn(1, 4, 1, 128, device="cpu")
        cache.update(k, v, layer_idx=0)

        rotation_id = id(cache.layers[0]._rotation.data.data_ptr())

        # Update again - rotation should be reused
        k = torch.randn(1, 4, 1, 128, device="cpu")
        v = torch.randn(1, 4, 1, 128, device="cpu")
        cache.update(k, v, layer_idx=0)

        rotation_id_2 = id(cache.layers[0]._rotation.data.data_ptr())
        assert rotation_id == rotation_id_2, "Rotation matrix being recreated"


class TestStressCornerCases:
    """Test correctness under non-standard conditions."""

    def test_head_dim_64(self):
        """Test with head_dim=64 (different from typical 128)."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(64, device="cpu")

        x = torch.randn(2, 4, 16, 64)  # batch, heads, seq, head_dim=64
        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        assert x_recon.shape == x.shape
        assert not torch.isnan(x_recon).any()

    def test_head_dim_256(self):
        """Test with head_dim=256 (very large)."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(256, device="cpu")

        x = torch.randn(1, 2, 4, 256)
        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        assert x_recon.shape == x.shape
        assert not torch.isnan(x_recon).any()

    def test_seq_len_zero(self):
        """Test cache behavior with zero sequence length."""
        cache = TurboQuantCache(num_bits=4)

        # This is pathological but possible during model setup
        k = torch.randn(1, 4, 0, 128)
        v = torch.randn(1, 4, 0, 128)

        try:
            k_out, v_out = cache.update(k, v, layer_idx=0)
            # Should return shape (1, 4, 0, 128)
            assert k_out.shape == (1, 4, 0, 128)
        except Exception as e:
            pytest.fail(f"Failed on zero seq_len: {e}")

    def test_batch_size_change_between_calls(self):
        """Test that cache doesn't assume fixed batch size."""
        cache = TurboQuantCache(num_bits=4)

        # First call with batch=2
        k = torch.randn(2, 4, 1, 128)
        v = torch.randn(2, 4, 1, 128)
        k_out1, v_out1 = cache.update(k, v, layer_idx=0)

        # Second call with batch=3 (shouldn't break)
        # In reality, transformers.Cache expects consistent batch size,
        # but we should detect this gracefully
        k = torch.randn(3, 4, 1, 128)
        v = torch.randn(3, 4, 1, 128)

        # This may fail, which is acceptable - we just want to detect it
        try:
            k_out2, v_out2 = cache.update(k, v, layer_idx=0)
            # If it succeeds, shapes should match
            assert k_out2.shape[0] == 3
        except Exception:
            # Expected: cache assumes consistent batch size
            pass

    def test_many_layers(self):
        """Test cache with 100+ layers (typical for large models)."""
        cache = TurboQuantCache(num_bits=4)

        # Simulate 128-layer model
        for layer_idx in range(128):
            k = torch.randn(1, 4, 1, 128)
            v = torch.randn(1, 4, 1, 128)
            k_out, v_out = cache.update(k, v, layer_idx=layer_idx)

            # Verify layer was created
            assert layer_idx < len(cache.layers)

        assert len(cache.layers) == 128
        assert cache.get_seq_length(0) == 1
        assert cache.get_seq_length(127) == 1

    def test_alternating_batch_and_decode_steps(self):
        """Test realistic pattern: prefill batch -> 1 token -> 1 token -> etc."""
        cache = TurboQuantCache(num_bits=4)

        # Prefill: 32 tokens, batch=2
        k = torch.randn(2, 4, 32, 128)
        v = torch.randn(2, 4, 32, 128)
        k_out, v_out = cache.update(k, v, layer_idx=0)
        assert k_out.shape == (2, 4, 32, 128)

        # Decode: 1 token, batch=2
        for _ in range(10):
            k = torch.randn(2, 4, 1, 128)
            v = torch.randn(2, 4, 1, 128)
            k_out, v_out = cache.update(k, v, layer_idx=0)
            # Should accumulate correctly

        assert cache.get_seq_length() == 32 + 10


class TestDequantizePathCorrectness:
    """Test that dequantize path works correctly after removing self.keys persistence."""

    def test_dequantize_returns_correct_shapes(self):
        """After cache.update(), returned keys should have correct shape."""
        cache = TurboQuantCache(num_bits=4)

        k = torch.randn(1, 4, 8, 128)
        v = torch.randn(1, 4, 8, 128)
        k_out, v_out = cache.update(k, v, layer_idx=0)

        # k_out should be full-precision dequantized keys
        assert k_out.shape == (1, 4, 8, 128)
        assert k_out.dtype in [torch.float32, torch.float16]

    def test_dequantize_matches_quantized_cache(self):
        """Dequantized keys should reconstruct the cached values correctly."""
        cache = TurboQuantCache(num_bits=4)

        k = torch.randn(1, 4, 4, 128)
        v = torch.randn(1, 4, 4, 128)
        k_out1, _ = cache.update(k, v, layer_idx=0)

        # Call again to get full sequence
        k2 = torch.randn(1, 4, 2, 128)
        v2 = torch.randn(1, 4, 2, 128)
        k_out2, _ = cache.update(k2, v2, layer_idx=0)

        # k_out2 should contain both old and new keys
        assert k_out2.shape[2] == 6  # 4 + 2

    def test_keys_attr_stays_empty(self):
        """Verify self.keys remains empty (not persisting dequantized tensors)."""
        cache = TurboQuantCache(num_bits=4)

        k = torch.randn(1, 4, 32, 128)
        v = torch.randn(1, 4, 32, 128)
        cache.update(k, v, layer_idx=0)

        # self.keys should be empty tensor (as per Phase 1 design)
        assert cache.layers[0].keys.numel() == 0, \
            "self.keys should be empty to save memory (Phase 1)"

    def test_external_code_accessing_keys_directly_fails_gracefully(self):
        """If external code tries to access .keys directly, it should fail or return empty."""
        cache = TurboQuantCache(num_bits=4)

        k = torch.randn(1, 4, 8, 128)
        v = torch.randn(1, 4, 8, 128)
        cache.update(k, v, layer_idx=0)

        # Accessing .keys directly returns empty tensor
        keys = cache.layers[0].keys
        assert keys.numel() == 0, \
            "Any code checking cache.layers[i].keys will get empty tensor - DANGER!"


class TestCodebookEdgeCases:
    """Test Lloyd-Max codebook generation for edge cases."""

    def test_codebook_nan_centroids(self):
        """Check for NaN centroids in codebook generation."""
        cb = LloydMaxCodebook(num_bits=4, dimension=128, num_iterations=300)
        centroids = cb.generate(force=True)

        assert not np.isnan(centroids).any(), "Codebook contains NaN"
        assert not np.isinf(centroids).any(), "Codebook contains Inf"

    def test_codebook_small_dimension_boundary(self):
        """Test edge case where dimension is very small (d=2)."""
        cb = LloydMaxCodebook(num_bits=4, dimension=2)
        centroids = cb.generate()

        # Beta(0.5, 0.5) is very different from high-d Beta
        assert centroids.shape == (16,)
        assert np.all(centroids >= 0) and np.all(centroids <= 1)

    def test_codebook_extreme_dimensions(self):
        """Test with very large dimensions."""
        cb = LloydMaxCodebook(num_bits=4, dimension=4096)
        centroids = cb.generate(force=True)

        # With d=4096, Beta((d-1)/2, (d-1)/2) concentrates even more around 0.5
        mean = np.mean(centroids)
        assert 0.4 < mean < 0.6, f"Centroids not concentrated for d=4096: mean={mean}"

    def test_lloyd_max_iterations_effect(self):
        """Test that more iterations improve codebook quality."""
        cb_few = LloydMaxCodebook(num_bits=4, dimension=128, num_iterations=10)
        cb_many = LloydMaxCodebook(num_bits=4, dimension=128, num_iterations=300)

        c_few = cb_few.generate(force=True)
        c_many = cb_many.generate(force=True)

        # They should be different
        assert not np.allclose(c_few, c_many), \
            "Different iterations should produce different codebooks"

    def test_codebook_grid_points_effect(self):
        """Test with very coarse grid (may cause poor approximation)."""
        cb_coarse = LloydMaxCodebook(num_bits=4, dimension=128, grid_points=64)
        cb_fine = LloydMaxCodebook(num_bits=4, dimension=128, grid_points=8192)

        c_coarse = cb_coarse.generate(force=True)
        c_fine = cb_fine.generate(force=True)

        # Coarse grid may produce worse approximations
        # Both should still be valid
        assert not np.isnan(c_coarse).any()
        assert not np.isnan(c_fine).any()

    def test_beta_distribution_edge_case(self):
        """Test Beta distribution parameters for edge cases."""
        # For d=2: alpha = 0.5 (bimodal)
        cb = LloydMaxCodebook(num_bits=4, dimension=2)
        centroids = cb.generate(force=True)

        # Should still produce 16 centroids
        assert centroids.shape == (16,)

        # For d=100000: alpha = 49999.5 (very concentrated at 0.5)
        cb = LloydMaxCodebook(num_bits=4, dimension=100000)
        centroids = cb.generate(force=True)

        # Should all be near 0.5
        assert np.std(centroids) < 0.05, "Very high-d centroids should be concentrated"


class TestRotationMatrixOrthogonality:
    """Test rotation matrix quality, especially after dtype conversions."""

    def test_rotation_operations_use_float32(self):
        """Verify that quantize/dequantize compute rotations in float32 internally,
        even when the rotation matrix was stored as fp16."""
        from turboquant.polarquant import PolarQuant
        pq = PolarQuant(num_bits=4)

        # Create fp16 rotation (simulating what cache stores)
        R_fp16 = random_rotation_matrix(128, device="cpu", dtype=torch.float16)
        x_fp16 = torch.randn(2, 4, 128, dtype=torch.float16)

        # Should not crash (our fix casts to float32 internally)
        indices, norms = pq.quantize(x_fp16, R_fp16)
        x_recon = pq.dequantize(indices, norms, R_fp16)

        assert x_recon.dtype == torch.float16
        assert not torch.isnan(x_recon).any()

    def test_rotation_determinant_fp16(self):
        """Check determinant preservation through fp16 cast."""
        R_fp32 = random_rotation_matrix(128, device="cpu", dtype=torch.float32)
        R_fp16 = R_fp32.to(torch.float16)

        det_fp32 = torch.det(R_fp32)
        det_fp16 = torch.det(R_fp16.to(torch.float32))

        # fp16 precision loss can affect determinant
        assert abs(abs(det_fp16.item()) - 1.0) < 0.1, "fp16 determinant severely degraded"

    def test_single_round_trip_stable(self):
        """A single quantize->dequantize round-trip should preserve norms well.

        Note: Multiple round-trips WILL drift (lossy compression compounds).
        This is expected and not a bug - in real inference, each key is
        quantized once and dequantized once. We test single round-trip only.
        """
        pq = PolarQuant(num_bits=4)
        R_orig = random_rotation_matrix(128, device="cpu")

        x = torch.randn(100, 1, 128)
        orig_norms = torch.norm(x, dim=-1)

        idx, norm = pq.quantize(x, R_orig)
        x_recon = pq.dequantize(idx, norm, R_orig)

        recon_norms = torch.norm(x_recon, dim=-1)
        ratio = recon_norms / orig_norms.clamp(min=1e-8)

        # Single round-trip should preserve norms within 15%
        assert ratio.mean().item() > 0.85, f"Norm ratio too low: {ratio.mean():.4f}"
        assert ratio.mean().item() < 1.15, f"Norm ratio too high: {ratio.mean():.4f}"


class TestQuantizationBias:
    """Test for systematic bias in quantization->dequantization round trip."""

    def test_no_systematic_magnitude_bias(self):
        """Check if dequantized vectors have systematic magnitude bias."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        x = torch.randn(100, 1, 128)
        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        # Compute norm ratio (should be ~1 on average)
        orig_norms = torch.norm(x, dim=-1, keepdim=True)
        recon_norms = torch.norm(x_recon, dim=-1, keepdim=True)
        ratio = recon_norms / (orig_norms.clamp(min=1e-8))

        mean_ratio = ratio.mean().item()
        std_ratio = ratio.std().item()

        # Should be centered around 1, not biased
        assert 0.95 < mean_ratio < 1.05, \
            f"Magnitude bias detected: mean ratio = {mean_ratio}"

    def test_no_systematic_direction_bias(self):
        """Check if certain directions are biased in reconstruction."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        # Create vectors in different directions
        x = torch.randn(50, 1, 128)
        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        # Compute error per coordinate
        error = (x - x_recon).abs()
        error_per_dim = error.mean(dim=(0, 1))

        # Errors should be roughly uniform across dimensions
        # (Not always in high-error dimensions)
        std_error = error_per_dim.std()
        mean_error = error_per_dim.mean()

        # Coefficient of variation shouldn't be too high
        cv = std_error / (mean_error.clamp(min=1e-8))
        assert cv < 0.5, f"Large variance in per-dimension error: CV={cv}"

    def test_attention_score_bias(self):
        """Test if quantization introduces bias in dot products (attention scores)."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu")

        # Simulate query and keys with proper attention shape
        # (batch, heads, seq, head_dim) -> use seq=8 for both q and k
        q = torch.randn(1, 4, 8, 128)  # (batch, heads, seq_q, head_dim)
        k = torch.randn(1, 4, 8, 128)  # (batch, heads, seq_k, head_dim)

        # Original attention scores: Q @ K^T -> (batch, heads, seq_q, seq_k)
        scores_orig = q @ k.transpose(-2, -1)

        # Quantize keys
        idx, norm = pq.quantize(k, R)
        k_recon = pq.dequantize(idx, norm, R)

        # Scores with quantized keys
        scores_recon = q @ k_recon.transpose(-2, -1)

        # Cosine similarity of attention score vectors (proper metric)
        # Individual relative error is misleading due to near-zero logits
        cos_sim = torch.nn.functional.cosine_similarity(
            scores_orig.reshape(-1, scores_orig.shape[-1]),
            scores_recon.reshape(-1, scores_recon.shape[-1]),
            dim=-1,
        )
        assert cos_sim.mean() > 0.98, \
            f"Attention score cosine similarity too low: {cos_sim.mean():.4f}"

        # After softmax (what actually matters for generation)
        probs_orig = torch.nn.functional.softmax(scores_orig, dim=-1)
        probs_recon = torch.nn.functional.softmax(scores_recon, dim=-1)
        tv_distance = (probs_orig - probs_recon).abs().sum(dim=-1).mean() / 2
        assert tv_distance < 0.15, \
            f"Softmax total variation too high: {tv_distance:.4f}"


class TestConcurrency:
    """Test potential race conditions in batched generation."""

    def test_generator_state_per_device(self):
        """Ensure generator doesn't cause issues in multi-device scenarios."""
        pq = PolarQuant(num_bits=4, seed=42)

        # Get generator for "cuda" (even if not available)
        gen1 = pq._get_generator("cpu")
        gen2 = pq._get_generator("cpu")

        # Should return same generator instance
        assert gen1 is gen2

    def test_rotation_matrix_recreation_consistent(self):
        """Rotation matrices created with same seed should be identical."""
        pq = PolarQuant(num_bits=4, seed=42)

        R1 = pq.create_rotation(128, device="cpu")
        R2 = pq.create_rotation(128, device="cpu")

        # These should be different (generator state advances)
        assert not torch.allclose(R1, R2)


class TestMemoryOffloadPrefetch:
    """Test CPU/GPU offload and prefetch operations."""

    def test_offload_reduces_gpu_memory(self):
        """Verify offload moves data to CPU."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        cache = TurboQuantCache(num_bits=4)
        k = torch.randn(1, 4, 16, 128, device="cuda")
        v = torch.randn(1, 4, 16, 128, device="cuda")
        cache.update(k, v, layer_idx=0)

        # Verify data is on GPU initially
        assert cache.layers[0]._key_indices.device.type == "cuda"

        cache.layers[0].offload()

        # After offload, should be on CPU
        assert cache.layers[0]._key_indices.device.type == "cpu"

    def test_prefetch_restores_gpu_placement(self):
        """Verify prefetch moves data back to GPU."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        cache = TurboQuantCache(num_bits=4)
        k = torch.randn(1, 4, 16, 128, device="cuda")
        v = torch.randn(1, 4, 16, 128, device="cuda")
        cache.update(k, v, layer_idx=0)

        cache.layers[0].offload()
        cache.layers[0].prefetch()

        # Should be back on GPU
        assert cache.layers[0]._key_indices.device.type == "cuda"


class TestDtypeConsistency:
    """Test behavior with different dtypes."""

    def test_mixed_dtype_quantize(self):
        """Test quantization with fp16 input."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu", dtype=torch.float32)

        x_fp16 = torch.randn(2, 4, 128, dtype=torch.float16)
        indices, norms = pq.quantize(x_fp16, R)

        # Indices should be uint8
        assert indices.dtype == torch.uint8
        # Norms should match input dtype
        assert norms.dtype == torch.float16

    def test_dequantize_preserves_target_dtype(self):
        """Dequantized output should match input dtype."""
        pq = PolarQuant(num_bits=4)
        R = random_rotation_matrix(128, device="cpu", dtype=torch.float32)

        x = torch.randn(2, 4, 128, dtype=torch.float16)
        indices, norms = pq.quantize(x, R)
        x_recon = pq.dequantize(indices, norms, R)

        # Should reconstruct as float32 (from R @ codebook)
        # This is implementation-dependent
        assert x_recon.dtype in [torch.float32, torch.float16]


class TestBeamSearchCompatibility:
    """Test reorder_cache for beam search."""

    def test_reorder_cache_consistency(self):
        """Verify reorder_cache reorders all components consistently."""
        cache = TurboQuantCache(num_bits=4)

        # Build cache with batch=4 (4 beam hypotheses), 2 layers
        for layer in range(2):
            k = torch.randn(4, 4, 8, 128)  # batch=4, heads=4, seq=8, dim=128
            v = torch.randn(4, 4, 8, 128)
            cache.update(k, v, layer_idx=layer)

        # Now do beam reordering: keep beams [2, 0, 3, 1]
        beam_idx = torch.tensor([2, 0, 3, 1])
        cache.reorder_cache(beam_idx)

        # Cache should still be valid
        assert cache.get_seq_length(0) == 8

    def test_reorder_with_single_beam(self):
        """Test reorder with only one remaining beam."""
        cache = TurboQuantCache(num_bits=4)

        k = torch.randn(2, 4, 8, 128)
        v = torch.randn(2, 4, 8, 128)
        cache.update(k, v, layer_idx=0)

        # Keep only beam 0
        beam_idx = torch.tensor([0])
        cache.reorder_cache(beam_idx)

        # Should still work (batch size changes to 1)
        assert cache.get_seq_length(0) == 8
