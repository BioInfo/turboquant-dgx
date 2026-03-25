"""TurboQuant - KV Cache Quantization via PolarQuant + QJL.

Implementation of Google's TurboQuant (ICLR 2026) for compressing
LLM key-value caches to 2-4 bits with near-zero accuracy loss.

Usage:
    from turboquant import TurboQuantCache
    cache = TurboQuantCache(num_bits=4)
    # Use as drop-in replacement for HuggingFace DynamicCache
"""

from turboquant.cache import TurboQuantCache
from turboquant.polarquant import PolarQuant
from turboquant.codebook import LloydMaxCodebook

__version__ = "0.1.0"
__all__ = ["TurboQuantCache", "PolarQuant", "LloydMaxCodebook"]
