"""Shared test fixtures for TurboQuant tests."""

import os
import pytest

os.environ.setdefault("TRITON_PTXAS_PATH", "/usr/local/cuda/bin/ptxas")


@pytest.fixture(autouse=True)
def clear_kernel_caches():
    """Clear Triton kernel caches between tests to prevent data_ptr collisions."""
    yield
    try:
        from turboquant.kernels.attention import _cb_cache, _block_cache
        _cb_cache.clear()
        _block_cache.clear()
    except (ImportError, AttributeError):
        pass
