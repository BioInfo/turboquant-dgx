"""Triton fused attention kernel for TurboQuant quantized KV cache.

V2: Replaced 16-iteration gather loop with direct codebook indexing.

Requires: TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas for GB10 sm_121.
"""

import os
import torch
import triton
import triton.language as tl

if "TRITON_PTXAS_PATH" not in os.environ:
    system_ptxas = "/usr/local/cuda/bin/ptxas"
    if os.path.exists(system_ptxas):
        os.environ["TRITON_PTXAS_PATH"] = system_ptxas


@triton.jit
def _turboquant_qk_kernel(
    Q_ptr, K_idx_ptr, K_norm_ptr, CB_ptr, Out_ptr,
    stride_q_bh, stride_q_sq, stride_q_d,
    stride_k_bh, stride_k_sk, stride_k_d,
    stride_kn_bh, stride_kn_sk,
    stride_o_bh, stride_o_sq, stride_o_sk,
    seq_q: tl.constexpr, seq_k: tl.constexpr,
    head_dim: tl.constexpr, num_centroids: tl.constexpr,
    BLOCK_SQ: tl.constexpr, BLOCK_SK: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Compute Q @ K^T where K is stored as quantized indices.

    V3: Grid-parallel over sk blocks (no serial loop).
    """
    bh_idx = tl.program_id(0)
    sq_block = tl.program_id(1)
    sk_block = tl.program_id(2)

    sq_offsets = tl.multiple_of(sq_block * BLOCK_SQ + tl.arange(0, BLOCK_SQ), BLOCK_SQ)
    sq_mask = sq_offsets < seq_q
    sk_offsets = tl.multiple_of(sk_block * BLOCK_SK + tl.arange(0, BLOCK_SK), BLOCK_SK)
    sk_mask = sk_offsets < seq_k

    acc = tl.zeros((BLOCK_SQ, BLOCK_SK), dtype=tl.float32)

    for d_start in range(0, head_dim, BLOCK_D):
        d_offsets = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim

        q_ptrs = (Q_ptr + bh_idx * stride_q_bh
                  + sq_offsets[:, None] * stride_q_sq
                  + d_offsets[None, :] * stride_q_d)
        q_block = tl.load(q_ptrs, mask=sq_mask[:, None] & d_mask[None, :], other=0.0)

        k_idx_ptrs = (K_idx_ptr + bh_idx * stride_k_bh
                      + sk_offsets[:, None] * stride_k_sk
                      + d_offsets[None, :] * stride_k_d)
        k_indices = tl.load(k_idx_ptrs, mask=sk_mask[:, None] & d_mask[None, :], other=0, eviction_policy="evict_first")

        k_flat = tl.reshape(k_indices, (BLOCK_SK * BLOCK_D,))
        k_vals_flat = tl.load(CB_ptr + k_flat)
        k_centroids = tl.reshape(k_vals_flat, (BLOCK_SK, BLOCK_D))

        k_rotated = k_centroids * 2.0 - 1.0

        acc += tl.dot(q_block.to(tl.float16), tl.trans(k_rotated)).to(tl.float32)

    # Apply key norms
    kn_ptrs = (K_norm_ptr + bh_idx * stride_kn_bh + sk_offsets * stride_kn_sk)
    k_norms = tl.load(kn_ptrs, mask=sk_mask, other=1.0)
    acc = acc * k_norms[None, :]

    # Store
    out_ptrs = (Out_ptr + bh_idx * stride_o_bh
                + sq_offsets[:, None] * stride_o_sq
                + sk_offsets[None, :] * stride_o_sk)
    tl.store(out_ptrs, acc.to(tl.float32), mask=sq_mask[:, None] & sk_mask[None, :])


_cb_cache = {}
_out_cache = {}
_block_cache = {}
_grid_cache = {}


def turboquant_attention_scores(
    q_rotated: torch.Tensor,
    k_indices: torch.Tensor,
    k_norms: torch.Tensor,
    codebook: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute attention scores Q @ K^T from quantized keys."""
    batch, heads, seq_q, head_dim = q_rotated.shape
    seq_k = k_indices.shape[2]
    num_centroids = codebook.shape[0]

    if head_dim < 16:
        raise ValueError(
            f"head_dim must be >= 16 for Triton kernel (got {head_dim}). "
            f"Triton's tl.dot() requires minimum K dimension of 16."
        )

    BH = batch * heads
    q_flat = q_rotated.view(BH, seq_q, head_dim)
    if q_flat.dtype != torch.float32:
        q_flat = q_flat.float()
    if not q_flat.is_contiguous():
        q_flat = q_flat.contiguous()
    k_idx_flat = k_indices.view(BH, seq_k, head_dim)
    if not k_idx_flat.is_contiguous():
        k_idx_flat = k_idx_flat.contiguous()
    k_norm_flat = k_norms.view(BH, seq_k)
    if k_norm_flat.dtype != torch.float32:
        k_norm_flat = k_norm_flat.float()
    if not k_norm_flat.is_contiguous():
        k_norm_flat = k_norm_flat.contiguous()

    # Cache codebook conversion
    cb_key = codebook.data_ptr()
    cb = _cb_cache.get(cb_key)
    if cb is None:
        NC = max(1, 1 << (num_centroids - 1).bit_length()) if num_centroids > 1 else 1
        cb = codebook.half().contiguous()
        if NC > num_centroids:
            cb = torch.nn.functional.pad(cb, (0, NC - num_centroids))
        _cb_cache[cb_key] = (cb, NC)
    else:
        cb, NC = cb

    # Cache output buffer
    out_key = (BH, seq_q, seq_k)
    out = _out_cache.get(out_key)
    if out is None or out.device != q_flat.device:
        out = torch.empty(BH, seq_q, seq_k, device=q_flat.device, dtype=torch.float32)
        _out_cache[out_key] = out

    # Cache block sizes
    block_key = (seq_q, seq_k, head_dim)
    cached_blocks = _block_cache.get(block_key)
    if cached_blocks is None:
        BLOCK_SQ = min(32, seq_q)
        BLOCK_SK = min(64, seq_k)
        BLOCK_D = min(128, head_dim)
        BLOCK_SQ = max(1, 1 << (BLOCK_SQ - 1).bit_length()) if BLOCK_SQ > 1 else 1
        BLOCK_SK = max(1, 1 << (BLOCK_SK - 1).bit_length()) if BLOCK_SK > 1 else 1
        BLOCK_D = max(1, 1 << (BLOCK_D - 1).bit_length()) if BLOCK_D > 1 else 1
        cached_blocks = (BLOCK_SQ, BLOCK_SK, BLOCK_D)
        _block_cache[block_key] = cached_blocks
    BLOCK_SQ, BLOCK_SK, BLOCK_D = cached_blocks

    grid_key = (BH, seq_q, seq_k, BLOCK_SQ, BLOCK_SK)
    grid = _grid_cache.get(grid_key)
    if grid is None:
        grid = (BH, triton.cdiv(seq_q, BLOCK_SQ), triton.cdiv(seq_k, BLOCK_SK))
        _grid_cache[grid_key] = grid

    # Pre-compute strides for contiguous tensors
    sq_hd = seq_q * head_dim
    sk_hd = seq_k * head_dim
    sq_sk = seq_q * seq_k

    _turboquant_qk_kernel[grid](
        q_flat, k_idx_flat, k_norm_flat, cb, out,
        sq_hd, head_dim, 1,
        sk_hd, head_dim, 1,
        seq_k, 1,
        sq_sk, seq_k, 1,
        seq_q=seq_q, seq_k=seq_k, head_dim=head_dim, num_centroids=NC,
        BLOCK_SQ=BLOCK_SQ, BLOCK_SK=BLOCK_SK, BLOCK_D=BLOCK_D,
    )

    if scale != 1.0:
        out *= scale

    return out.reshape(batch, heads, seq_q, seq_k)


def turboquant_attention(
    query: torch.Tensor,
    k_indices: torch.Tensor,
    k_norms: torch.Tensor,
    value: torch.Tensor,
    rotation: torch.Tensor,
    codebook: torch.Tensor,
) -> torch.Tensor:
    """Full TurboQuant attention: Q @ K^T (quantized) -> softmax -> @ V."""
    head_dim = query.shape[-1]
    scale = 1.0 / (head_dim ** 0.5)
    q_rotated = query.float() @ rotation.float().T
    scores = turboquant_attention_scores(q_rotated, k_indices, k_norms, codebook, scale=scale)
    attn_weights = torch.nn.functional.softmax(scores, dim=-1)
    output = attn_weights.to(value.dtype) @ value
    return output
