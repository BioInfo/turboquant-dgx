"""Bit-packing utilities for TurboQuant quantized indices.

Packs multiple low-bit indices into uint8 bytes to halve storage:
- 4-bit: 2 values per byte (3.9x total KV compression)
- 2-bit: 4 values per byte (7.5x total KV compression)

Without packing, 4-bit indices stored as uint8 waste half the bits,
limiting compression to ~2x. With packing, we achieve the paper's
claimed compression ratios.
"""

import torch


def pack_4bit(indices: torch.Tensor) -> torch.Tensor:
    """Pack 4-bit uint8 indices: two values per byte.

    Args:
        indices: uint8 tensor with values in [0, 15]. Last dim must be even.

    Returns:
        Packed uint8 tensor with last dim halved.
    """
    assert indices.dtype == torch.uint8
    assert indices.shape[-1] % 2 == 0, f"Last dim must be even, got {indices.shape[-1]}"
    even = indices[..., 0::2]
    odd = indices[..., 1::2]
    return (even << 4) | odd


def unpack_4bit(packed: torch.Tensor, original_last_dim: int) -> torch.Tensor:
    """Unpack 4-bit packed bytes back to individual uint8 indices.

    Args:
        packed: Packed uint8 tensor with last dim = original_last_dim // 2.
        original_last_dim: Original last dimension size (before packing).

    Returns:
        uint8 tensor with values in [0, 15], last dim = original_last_dim.
    """
    even = packed >> 4      # high nibble
    odd = packed & 0x0F     # low nibble
    # Interleave: stack along a new dim then reshape
    # even: (..., packed_dim), odd: (..., packed_dim)
    # -> interleaved: (..., packed_dim, 2) -> (..., original_last_dim)
    interleaved = torch.stack([even, odd], dim=-1)
    return interleaved.reshape(*packed.shape[:-1], original_last_dim)


def pack_2bit(indices: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit uint8 indices: four values per byte.

    Args:
        indices: uint8 tensor with values in [0, 3]. Last dim must be divisible by 4.

    Returns:
        Packed uint8 tensor with last dim quartered.
    """
    assert indices.dtype == torch.uint8
    assert indices.shape[-1] % 4 == 0, f"Last dim must be divisible by 4, got {indices.shape[-1]}"
    a = indices[..., 0::4]
    b = indices[..., 1::4]
    c = indices[..., 2::4]
    d = indices[..., 3::4]
    return (a << 6) | (b << 4) | (c << 2) | d


def unpack_2bit(packed: torch.Tensor, original_last_dim: int) -> torch.Tensor:
    """Unpack 2-bit packed bytes back to individual uint8 indices."""
    a = (packed >> 6) & 0x03
    b = (packed >> 4) & 0x03
    c = (packed >> 2) & 0x03
    d = packed & 0x03
    interleaved = torch.stack([a, b, c, d], dim=-1)
    return interleaved.reshape(*packed.shape[:-1], original_last_dim)


def pack_indices(indices: torch.Tensor, num_bits: int) -> torch.Tensor:
    """Pack indices based on bit width."""
    if num_bits == 4:
        return pack_4bit(indices)
    elif num_bits == 2:
        return pack_2bit(indices)
    else:
        return indices  # 3-bit and others: no packing (complex)


def unpack_indices(packed: torch.Tensor, num_bits: int, original_last_dim: int) -> torch.Tensor:
    """Unpack indices based on bit width."""
    if num_bits == 4:
        return unpack_4bit(packed, original_last_dim)
    elif num_bits == 2:
        return unpack_2bit(packed, original_last_dim)
    else:
        return packed
