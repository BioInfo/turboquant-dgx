"""Triton fused attention kernel for TurboQuant quantized KV cache.

Computes attention directly from uint8 key indices without dequantizing
to fp16, saving 4x memory bandwidth on key loads.

Key insight: ⟨q, R^T · centroids[idx]⟩ = ⟨R·q, centroids[idx]⟩
So we pre-rotate the query ONCE, then do cheap centroid lookups per key.

Requires: TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas for GB10 sm_121.
"""

import os
import torch
import triton
import triton.language as tl

# Ensure system ptxas is used for sm_121 support
if "TRITON_PTXAS_PATH" not in os.environ:
    system_ptxas = "/usr/local/cuda/bin/ptxas"
    if os.path.exists(system_ptxas):
        os.environ["TRITON_PTXAS_PATH"] = system_ptxas


@triton.jit
def _turboquant_qk_kernel(
    # Query (pre-rotated): [batch*heads, seq_q, head_dim]
    Q_ptr,
    # Key indices (uint8): [batch*heads, seq_k, head_dim]
    K_idx_ptr,
    # Key norms: [batch*heads, seq_k, 1]
    K_norm_ptr,
    # Codebook centroids: [num_centroids]
    CB_ptr,
    # Output scores: [batch*heads, seq_q, seq_k]
    Out_ptr,
    # Strides
    stride_q_bh, stride_q_sq, stride_q_d,
    stride_k_bh, stride_k_sk, stride_k_d,
    stride_kn_bh, stride_kn_sk,
    stride_o_bh, stride_o_sq, stride_o_sk,
    # Dimensions
    seq_q: tl.constexpr,
    seq_k: tl.constexpr,
    head_dim: tl.constexpr,
    num_centroids: tl.constexpr,
    # Block sizes
    BLOCK_SQ: tl.constexpr,
    BLOCK_SK: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Compute Q @ K^T where K is stored as quantized indices.

    Each program instance handles one (batch*head, query_block) tile.
    It iterates over key blocks to compute the full row of attention scores.
    """
    # Program ID: which (batch*head, query_block) pair
    bh_idx = tl.program_id(0)
    sq_block = tl.program_id(1)

    # Load codebook into registers (small: 4-16 entries)
    cb_offsets = tl.arange(0, num_centroids)
    codebook = tl.load(CB_ptr + cb_offsets)  # [num_centroids]

    # Query positions for this block
    sq_offsets = sq_block * BLOCK_SQ + tl.arange(0, BLOCK_SQ)
    sq_mask = sq_offsets < seq_q

    # Iterate over key sequence in blocks
    for sk_start in range(0, seq_k, BLOCK_SK):
        sk_offsets = sk_start + tl.arange(0, BLOCK_SK)
        sk_mask = sk_offsets < seq_k

        # Accumulate dot products for this (query_block, key_block) tile
        acc = tl.zeros((BLOCK_SQ, BLOCK_SK), dtype=tl.float32)

        # Iterate over head_dim in blocks
        for d_start in range(0, head_dim, BLOCK_D):
            d_offsets = d_start + tl.arange(0, BLOCK_D)
            d_mask = d_offsets < head_dim

            # Load query block: [BLOCK_SQ, BLOCK_D]
            q_ptrs = (Q_ptr
                      + bh_idx * stride_q_bh
                      + sq_offsets[:, None] * stride_q_sq
                      + d_offsets[None, :] * stride_q_d)
            q_block = tl.load(q_ptrs, mask=sq_mask[:, None] & d_mask[None, :], other=0.0)

            # Load key indices: [BLOCK_SK, BLOCK_D] as uint8
            k_idx_ptrs = (K_idx_ptr
                          + bh_idx * stride_k_bh
                          + sk_offsets[:, None] * stride_k_sk
                          + d_offsets[None, :] * stride_k_d)
            k_indices = tl.load(k_idx_ptrs, mask=sk_mask[:, None] & d_mask[None, :], other=0)

            # Dequantize: lookup centroids and unmap from [0,1] to [-1,1]
            # codebook[k_indices] gives values in [0, 1] (Beta domain)
            # We need to convert to unit-sphere coordinates: val * 2 - 1
            k_centroids = tl.zeros((BLOCK_SK, BLOCK_D), dtype=tl.float32)
            # Manual gather: for each centroid index, look up the value
            for c in range(num_centroids):
                c_mask = (k_indices == c)
                c_val = tl.load(CB_ptr + c)  # scalar
                k_centroids = tl.where(c_mask, c_val, k_centroids)

            k_rotated = k_centroids * 2.0 - 1.0

            # Dot product: q_block @ k_rotated^T -> [BLOCK_SQ, BLOCK_SK]
            # q_block: [BLOCK_SQ, BLOCK_D], k_rotated: [BLOCK_SK, BLOCK_D]
            acc += tl.dot(q_block.to(tl.float32), tl.trans(k_rotated.to(tl.float32)))

        # Apply key norms: scores = acc * key_norms
        kn_ptrs = (K_norm_ptr
                   + bh_idx * stride_kn_bh
                   + sk_offsets * stride_kn_sk)
        k_norms = tl.load(kn_ptrs, mask=sk_mask, other=1.0)  # [BLOCK_SK]

        # Scale scores by key norms
        acc = acc * k_norms[None, :]

        # Store output
        out_ptrs = (Out_ptr
                    + bh_idx * stride_o_bh
                    + sq_offsets[:, None] * stride_o_sq
                    + sk_offsets[None, :] * stride_o_sk)
        tl.store(out_ptrs, acc.to(tl.float32),
                 mask=sq_mask[:, None] & sk_mask[None, :])


def turboquant_attention_scores(
    q_rotated: torch.Tensor,
    k_indices: torch.Tensor,
    k_norms: torch.Tensor,
    codebook: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute attention scores Q @ K^T from quantized keys.

    Args:
        q_rotated: Pre-rotated query [batch, heads, seq_q, head_dim] in float32.
        k_indices: Key indices [batch, heads, seq_k, head_dim] in uint8.
        k_norms: Key norms [batch, heads, seq_k, 1] in float32.
        codebook: Centroid values [num_centroids] in float32.
        scale: Attention scale factor (typically 1/sqrt(head_dim)).

    Returns:
        Attention scores [batch, heads, seq_q, seq_k] in float32.
    """
    batch, heads, seq_q, head_dim = q_rotated.shape
    _, _, seq_k, _ = k_indices.shape
    num_centroids = codebook.shape[0]

    if head_dim < 16:
        raise ValueError(
            f"head_dim must be >= 16 for Triton kernel (got {head_dim}). "
            f"Triton's tl.dot() requires minimum K dimension of 16."
        )

    # Reshape to [batch*heads, seq, dim]
    q_flat = q_rotated.reshape(batch * heads, seq_q, head_dim).contiguous()
    k_idx_flat = k_indices.reshape(batch * heads, seq_k, head_dim).contiguous()
    k_norm_flat = k_norms.reshape(batch * heads, seq_k).contiguous()

    # Ensure float32
    q_flat = q_flat.float()
    k_norm_flat = k_norm_flat.float()
    codebook = codebook.float().contiguous()

    # Output
    out = torch.empty(batch * heads, seq_q, seq_k, device=q_flat.device, dtype=torch.float32)

    # Block sizes (conservative for GB10)
    BLOCK_SQ = min(32, seq_q)
    BLOCK_SK = min(32, seq_k)
    BLOCK_D = min(64, head_dim)

    # Ensure block sizes are powers of 2
    BLOCK_SQ = max(1, 1 << (BLOCK_SQ - 1).bit_length()) if BLOCK_SQ > 1 else 1
    BLOCK_SK = max(1, 1 << (BLOCK_SK - 1).bit_length()) if BLOCK_SK > 1 else 1
    BLOCK_D = max(1, 1 << (BLOCK_D - 1).bit_length()) if BLOCK_D > 1 else 1

    # Ensure num_centroids is constexpr-friendly (power of 2)
    NC = max(1, 1 << (num_centroids - 1).bit_length()) if num_centroids > 1 else 1

    # Pad codebook to NC if needed
    if NC > num_centroids:
        codebook = torch.nn.functional.pad(codebook, (0, NC - num_centroids))

    grid = (batch * heads, triton.cdiv(seq_q, BLOCK_SQ))

    _turboquant_qk_kernel[grid](
        q_flat, k_idx_flat, k_norm_flat, codebook, out,
        # Strides
        q_flat.stride(0), q_flat.stride(1), q_flat.stride(2),
        k_idx_flat.stride(0), k_idx_flat.stride(1), k_idx_flat.stride(2),
        k_norm_flat.stride(0), k_norm_flat.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        # Dimensions
        seq_q=seq_q, seq_k=seq_k, head_dim=head_dim, num_centroids=NC,
        BLOCK_SQ=BLOCK_SQ, BLOCK_SK=BLOCK_SK, BLOCK_D=BLOCK_D,
    )

    # Apply scale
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
    """Full TurboQuant attention: Q @ K^T (quantized) -> softmax -> @ V.

    Args:
        query: [batch, heads, seq_q, head_dim]
        k_indices: [batch, heads, seq_k, head_dim] uint8
        k_norms: [batch, heads, seq_k, 1]
        value: [batch, heads, seq_k, head_dim]
        rotation: [head_dim, head_dim] orthogonal matrix
        codebook: [num_centroids]

    Returns:
        Attention output [batch, heads, seq_q, head_dim]
    """
    head_dim = query.shape[-1]
    scale = 1.0 / (head_dim ** 0.5)

    # Pre-rotate query: q_rot = q @ R^T
    q_rotated = query.float() @ rotation.float().T

    # Compute Q @ K^T via Triton kernel
    scores = turboquant_attention_scores(
        q_rotated, k_indices, k_norms, codebook, scale=scale
    )

    # Softmax
    attn_weights = torch.nn.functional.softmax(scores, dim=-1)

    # Attention output: weights @ V (V is full precision)
    output = attn_weights.to(value.dtype) @ value

    return output
