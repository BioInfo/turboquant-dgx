"""TurboQuantCache - Drop-in replacement for HuggingFace DynamicCache.

Intercepts KV cache updates to quantize keys via PolarQuant, storing
uint8 indices + norms instead of full fp16 tensors. During attention,
keys are dequantized on-the-fly.

Memory savings: 4-bit quantization reduces key cache by ~4x.
At 128K context with 128-dim heads, this saves ~25GB+ of VRAM.

Usage:
    from turboquant import TurboQuantCache
    cache = TurboQuantCache(num_bits=4)

    # Pass to model.generate()
    output = model.generate(input_ids, past_key_values=cache, use_cache=True)
"""

from typing import Any, Optional

import torch
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicLayer

from turboquant.packing import pack_indices, unpack_indices
from turboquant.polarquant import PolarQuant


def _query_length(query: int | torch.Tensor) -> int:
    """Newer transformers passes the length, older passes the position tensor."""
    return query.shape[0] if isinstance(query, torch.Tensor) else query


class TurboQuantLayer(CacheLayerMixin):
    """A single layer's quantized KV cache.

    Inherits CacheLayerMixin for full transformers compatibility.
    Stores keys as quantized uint8 indices + norms via PolarQuant.
    """

    is_sliding = False
    is_croppable = True

    def __init__(self, polarquant: PolarQuant, quantize_values: bool = False):
        self.polarquant = polarquant
        self.quantize_values = quantize_values
        self.num_bits = polarquant.num_bits
        self.is_initialized = False
        self._head_dim = 0  # Set on first update

        # Quantized key storage (BIT-PACKED for real compression)
        self._key_indices: Optional[torch.Tensor] = None  # packed uint8
        self._key_norms: Optional[torch.Tensor] = None  # float
        self._rotation: Optional[torch.Tensor] = None

        # Value storage (quantized or full-precision)
        self._val_indices: Optional[torch.Tensor] = None  # packed uint8
        self._val_norms: Optional[torch.Tensor] = None
        self._val_rotation: Optional[torch.Tensor] = None

        # Compat attrs
        self.keys = torch.tensor([])
        self.values = torch.tensor([])
        self.dtype = None
        self.device = None

        self._tokens_quantized = 0

    def lazy_initialization(
        self, key_states: torch.Tensor, value_states: Optional[torch.Tensor] = None
    ) -> None:
        self.dtype = key_states.dtype
        self.device = key_states.device
        head_dim = key_states.shape[-1]
        self._rotation = self.polarquant.create_rotation(
            head_dim, device=self.device, dtype=self.dtype
        )
        if self.quantize_values:
            self._val_rotation = self.polarquant.create_rotation(
                head_dim, device=self.device, dtype=self.dtype
            )
        self.keys = torch.tensor([], dtype=self.dtype, device=self.device)
        self.values = torch.tensor([], dtype=self.dtype, device=self.device)
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update cache with new key-value states.

        Keys are quantized via PolarQuant. Returns dequantized full key
        sequence for attention computation.
        """
        if not self.is_initialized:
            self.lazy_initialization(key_states)
            self._head_dim = key_states.shape[-1]

        # Quantize new keys
        new_indices, new_norms = self.polarquant.quantize_kv(
            key_states, self._rotation
        )
        # Bit-pack indices for real compression (2 values per byte for 4-bit)
        new_packed = pack_indices(new_indices, self.num_bits)

        # Append packed indices to storage
        if self._key_indices is None:
            self._key_indices = new_packed
            self._key_norms = new_norms
        else:
            self._key_indices = torch.cat(
                [self._key_indices, new_packed], dim=2
            )
            self._key_norms = torch.cat(
                [self._key_norms, new_norms], dim=2
            )

        # Values: quantize or store full precision
        if self.quantize_values:
            new_v_indices, new_v_norms = self.polarquant.quantize_kv(
                value_states, self._val_rotation
            )
            new_v_packed = pack_indices(new_v_indices, self.num_bits)
            if self._val_indices is None:
                self._val_indices = new_v_packed
                self._val_norms = new_v_norms
            else:
                self._val_indices = torch.cat(
                    [self._val_indices, new_v_packed], dim=2
                )
                self._val_norms = torch.cat(
                    [self._val_norms, new_v_norms], dim=2
                )
        else:
            if self.values.numel() == 0:
                self.values = value_states
            else:
                self.values = torch.cat([self.values, value_states], dim=2)

        self._tokens_quantized += key_states.shape[2]

        # Dequantize keys for attention (unpack first, then dequantize)
        unpacked_keys = unpack_indices(self._key_indices, self.num_bits, self._head_dim)
        full_keys = self.polarquant.dequantize_kv(
            unpacked_keys, self._key_norms, self._rotation
        )

        # Dequantize values if quantized
        if self.quantize_values:
            unpacked_vals = unpack_indices(self._val_indices, self.num_bits, self._head_dim)
            full_values = self.polarquant.dequantize_kv(
                unpacked_vals, self._val_norms, self._val_rotation
            )
        else:
            full_values = self.values

        return full_keys, full_values

    def get_seq_length(self) -> int:
        if self._key_indices is None:
            return 0
        return self._key_indices.shape[2]

    def get_max_length(self) -> int:
        return -1

    # older transformers releases call it this
    get_max_cache_shape = get_max_length

    def get_mask_sizes(self, query_length: int | torch.Tensor) -> tuple[int, int]:
        kv_offset = 0
        kv_length = self.get_seq_length() + _query_length(query_length)
        return kv_length, kv_offset

    def crop(self, size: int) -> None:
        """Drop unaccepted draft tokens without unpacking the retained prefix."""
        if self._key_indices is None:
            return

        # Transformers changed from absolute lengths to relative removals.
        # In particular, crop(0) can mean either clear or keep the whole cache.
        layer = DynamicLayer()
        layer.keys, layer.values = self._key_indices, self._key_norms
        layer.is_initialized = True
        layer.crop(size)
        self._key_indices, self._key_norms = layer.keys, layer.values
        keep = self.get_seq_length()
        if self.quantize_values:
            self._val_indices = self._val_indices[..., :keep, :]
            self._val_norms = self._val_norms[..., :keep, :]
        else:
            self.values = self.values[..., :keep, :]

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        beam_idx = beam_idx.to(self.device or "cpu")
        if self._key_indices is not None:
            batch_size = self._key_indices.shape[0]
            # Clamp beam indices to valid range
            safe_idx = beam_idx.clamp(0, batch_size - 1)
            self._key_indices = self._key_indices.index_select(0, safe_idx)
            self._key_norms = self._key_norms.index_select(0, safe_idx)
        if self._val_indices is not None:
            safe_idx = beam_idx.clamp(0, self._val_indices.shape[0] - 1)
            self._val_indices = self._val_indices.index_select(0, safe_idx)
            self._val_norms = self._val_norms.index_select(0, safe_idx)
        if self.values is not None and self.values.numel() > 0:
            self.values = self.values.index_select(0, beam_idx.clamp(0, self.values.shape[0] - 1))
        if self.keys is not None and self.keys.numel() > 0:
            self.keys = self.keys.index_select(0, beam_idx.clamp(0, self.keys.shape[0] - 1))

    def reset(self) -> None:
        self._key_indices = None
        self._key_norms = None
        self._val_indices = None
        self._val_norms = None
        self._tokens_quantized = 0
        if self.is_initialized:
            self.keys = torch.tensor([], dtype=self.dtype, device=self.device)
            self.values = torch.tensor([], dtype=self.dtype, device=self.device)

    def offload(self):
        if self.is_initialized:
            self.keys = self.keys.to("cpu", non_blocking=True)
            self.values = self.values.to("cpu", non_blocking=True)
            if self._key_indices is not None:
                self._key_indices = self._key_indices.to("cpu", non_blocking=True)
                self._key_norms = self._key_norms.to("cpu", non_blocking=True)
            if self._val_indices is not None:
                self._val_indices = self._val_indices.to("cpu", non_blocking=True)
                self._val_norms = self._val_norms.to("cpu", non_blocking=True)

    def prefetch(self):
        if self.is_initialized and self.keys.device != self.device:
            self.keys = self.keys.to(self.device, non_blocking=True)
            self.values = self.values.to(self.device, non_blocking=True)
            if self._key_indices is not None:
                self._key_indices = self._key_indices.to(self.device, non_blocking=True)
                self._key_norms = self._key_norms.to(self.device, non_blocking=True)
            if self._val_indices is not None:
                self._val_indices = self._val_indices.to(self.device, non_blocking=True)
                self._val_norms = self._val_norms.to(self.device, non_blocking=True)

    @property
    def memory_bytes(self) -> dict:
        idx_bytes = (
            self._key_indices.numel() * self._key_indices.element_size()
            if self._key_indices is not None
            else 0
        )
        norm_bytes = (
            self._key_norms.numel() * self._key_norms.element_size()
            if self._key_norms is not None
            else 0
        )
        # Values: either quantized (indices + norms) or full precision
        if self.quantize_values and self._val_indices is not None:
            val_idx_bytes = self._val_indices.numel() * self._val_indices.element_size()
            val_norm_bytes = self._val_norms.numel() * self._val_norms.element_size()
            val_bytes = val_idx_bytes + val_norm_bytes
        else:
            val_bytes = (
                self.values.numel() * self.values.element_size()
                if self.values is not None and self.values.numel() > 0
                else 0
            )
        rot_bytes = (
            self._rotation.numel() * self._rotation.element_size()
            if self._rotation is not None
            else 0
        )
        if self._val_rotation is not None:
            rot_bytes += self._val_rotation.numel() * self._val_rotation.element_size()
        return {
            "key_indices": idx_bytes,
            "key_norms": norm_bytes,
            "values": val_bytes,
            "rotation": rot_bytes,
            "total": idx_bytes + norm_bytes + val_bytes + rot_bytes,
        }


class TurboQuantCache(Cache):
    """KV cache with TurboQuant key quantization.

    Inherits from transformers Cache for full API compatibility with
    model.generate(). Manages per-layer TurboQuantLayer instances.

    Args:
        num_bits: Quantization bits for keys (2, 3, or 4).
        seed: Random seed for reproducible rotation matrices.
    """

    def __init__(
        self,
        num_bits: int = 4,
        seed: Optional[int] = None,
        quantize_values: bool = False,
    ):
        self.num_bits = num_bits
        self.quantize_values = quantize_values
        self.polarquant = PolarQuant(num_bits=num_bits, seed=seed)

        # Initialize parent Cache with an empty layers list
        super().__init__(layers=[])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update the cache for a given layer.

        Newer transformers models pass extra keyword arguments here. The cache
        doesn't need them.
        """
        while len(self.layers) <= layer_idx:
            self.layers.append(TurboQuantLayer(self.polarquant, quantize_values=self.quantize_values))
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_max_length(self, layer_idx: int = 0) -> int:
        return -1

    get_max_cache_shape = get_max_length

    def get_mask_sizes(
        self, query_length: int | torch.Tensor, layer_idx: int
    ) -> tuple[int, int]:
        if layer_idx >= len(self.layers):
            return _query_length(query_length), 0
        return self.layers[layer_idx].get_mask_sizes(query_length)

    @property
    def seen_tokens(self) -> int:
        return self.get_seq_length(0)

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        for layer in self.layers:
            layer.reorder_cache(beam_idx)

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()
        self.layers.clear()

    def memory_usage(self) -> dict:
        """Report memory usage across all layers."""
        total_indices = 0
        total_norms = 0
        total_values = 0
        total_rotations = 0
        total_tokens = 0
        fp16_equivalent = 0

        for layer in self.layers:
            mb = layer.memory_bytes
            total_indices += mb["key_indices"]
            total_norms += mb["key_norms"]
            total_values += mb["values"]
            total_rotations += mb["rotation"]
            total_tokens += layer._tokens_quantized
            if layer._key_norms is not None:
                # One norm per key vector, two bytes per fp16 coordinate.
                # Counted from vectors because packed indices hold several per byte.
                fp16_equivalent += layer._key_norms.numel() * layer._head_dim * 2

        total_quant = total_indices + total_norms

        return {
            "key_indices_bytes": total_indices,
            "key_norms_bytes": total_norms,
            "values_bytes": total_values,
            "rotation_bytes": total_rotations,
            "total_bytes": total_indices + total_norms + total_values + total_rotations,
            "fp16_key_equivalent_bytes": fp16_equivalent,
            "compression_ratio": fp16_equivalent / max(total_quant, 1),
            "num_layers": len(self.layers),
            "stats": {
                "total_tokens_quantized": total_tokens,
                "layers_initialized": sum(
                    1 for l in self.layers if l.is_initialized
                ),
            },
        }
