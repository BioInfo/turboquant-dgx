"""End-to-end test: load a small model with TurboQuantCache and generate text.

Requires GPU. Run with: pytest tests/test_e2e.py -v -s
"""

import pytest
import torch

# Skip if no GPU available
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


class TestEndToEnd:
    """Test TurboQuantCache with a real (small) model."""

    @pytest.fixture(scope="class")
    def model_and_tokenizer(self):
        """Load Qwen3.5-4B (or smallest available Qwen model)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = "Qwen/Qwen3-0.6B"  # Small model for testing

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            model.eval()
            yield model, tokenizer
        except Exception as e:
            pytest.skip(f"Could not load {model_id}: {e}")

    def test_generate_with_turboquant_cache(self, model_and_tokenizer):
        """Generate tokens using TurboQuantCache as KV cache."""
        from turboquant.cache import TurboQuantCache

        model, tokenizer = model_and_tokenizer
        cache = TurboQuantCache(num_bits=4)

        prompt = "The meaning of life is"
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=20,
                past_key_values=cache,
                use_cache=True,
                do_sample=False,
            )

        response = tokenizer.decode(output[0], skip_special_tokens=True)
        assert len(response) > len(prompt)
        print(f"\nPrompt: {prompt}")
        print(f"Output: {response}")

    def test_generate_without_cache_baseline(self, model_and_tokenizer):
        """Baseline: generate without TurboQuant for comparison."""
        model, tokenizer = model_and_tokenizer

        prompt = "The meaning of life is"
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=20,
                do_sample=False,
            )

        response = tokenizer.decode(output[0], skip_special_tokens=True)
        assert len(response) > len(prompt)
        print(f"\nBaseline output: {response}")

    def test_cache_memory_savings(self, model_and_tokenizer):
        """Verify TurboQuantCache uses less memory than standard cache."""
        from turboquant.cache import TurboQuantCache

        model, tokenizer = model_and_tokenizer
        cache = TurboQuantCache(num_bits=4)

        prompt = "Hello " * 100  # ~100 tokens
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=10,
                past_key_values=cache,
                use_cache=True,
                do_sample=False,
            )

        usage = cache.memory_usage()
        print(f"\nCache memory usage: {usage}")
        assert usage["compression_ratio"] > 1.0
        print(f"Compression ratio: {usage['compression_ratio']:.1f}x")
