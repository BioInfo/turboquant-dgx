# Recommended Fixes for TurboQuant Kernel

Based on adversarial red-team testing (24 tests, all passing).

---

## Priority 1: REQUIRED - Input Validation

### Issue
Kernel fails on head_dim < 16 with cryptic compiler error.

### Fix
Add validation to `turboquant_attention_scores()`:

```python
# In turboquant/kernels/attention.py, line 129 (after docstring)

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

    Raises:
        ValueError: If head_dim < 16 (Triton tl.dot() constraint on GB10 sm_121)
    """
    # ADD THIS VALIDATION:
    head_dim = q_rotated.shape[-1]
    if head_dim < 16:
        raise ValueError(
            f"head_dim must be >= 16 (required by Triton tl.dot() on GB10 sm_121). "
            f"Got head_dim={head_dim}. "
            f"Either increase head_dim or use a fallback implementation."
        )

    batch, heads, seq_q, head_dim = q_rotated.shape
    # ... rest of function unchanged
```

**Effort**: 5 minutes
**Risk**: None (just adds validation)
**Impact**: Clear error message instead of compiler crash

---

## Priority 2: OPTIONAL - Performance Optimization

### Issue
Manual centroid gather loop is O(num_centroids) slower than necessary.

Current code (lines 98-103):
```python
k_centroids = tl.zeros((BLOCK_SK, BLOCK_D), dtype=tl.float32)
for c in range(num_centroids):
    c_mask = (k_indices == c)
    c_val = tl.load(CB_ptr + c)
    k_centroids = tl.where(c_mask, c_val, k_centroids)
```

### Option A: Direct Indexing (if Triton supports gather on GB10)

```python
# REPLACE lines 98-103 with:

# Load entire codebook for direct indexing
cb_offsets = tl.arange(0, num_centroids)
codebook_vals = tl.load(CB_ptr + cb_offsets)  # [num_centroids]

# Direct indexing: gather centroid values by index
k_centroids = tl.zeros((BLOCK_SK, BLOCK_D), dtype=tl.float32)
d_offsets = tl.arange(0, BLOCK_D)

for sk in range(BLOCK_SK):
    for d in range(BLOCK_D):
        idx = tl.load(K_idx_ptr + sk * stride_k_sk + d * stride_k_d)
        idx = tl.cast(idx, tl.int32)
        k_centroids[sk, d] = codebook_vals[idx]
```

**Potential Gain**: 16x speedup (16 iterations → 1 lookup)
**Effort**: 1-2 hours (includes testing)
**Risk**: Medium (new Triton code paths)
**Blockedby**: Need to verify Triton gather works on GB10

### Option B: Leave As-Is (Current Implementation)

The current loop is:
- ✓ Correct (all 24 tests pass)
- ✓ Safe (proven approach)
- ✗ Slower (16x overhead)

**Recommendation**: Leave for now. Optimize only if profiling shows attention is a bottleneck.

---

## Priority 3: DOCUMENTATION - Clarify Norm Semantics

### Issue
Variable name "k_norms" might be confused with "vector norms."

The kernel applies k_norms AFTER dot product, which is equivalent to scaling the key vectors, but semantically different.

### Fix
Add clarification in docstring:

```python
def turboquant_attention_scores(
    q_rotated: torch.Tensor,
    k_indices: torch.Tensor,
    k_norms: torch.Tensor,  # <- Clarify this
    codebook: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute attention scores Q @ K^T from quantized keys.

    Args:
        q_rotated: Pre-rotated query [batch, heads, seq_q, head_dim] in float32.
        k_indices: Key indices [batch, heads, seq_k, head_dim] in uint8.
        k_norms: Per-key scaling factors [batch, heads, seq_k, 1].
                 Applied as: scores[:,k] *= k_norms[k]
                 Mathematically equivalent to scaling key vectors before matmul.
        codebook: Centroid values [num_centroids] in float32.
        scale: Attention scale factor (typically 1/sqrt(head_dim)).

    Returns:
        Attention scores [batch, heads, seq_q, seq_k] in float32.
    """
```

**Effort**: 5 minutes
**Risk**: None (documentation only)
**Impact**: Clearer API semantics

---

## Summary

| Priority | Issue | Action | Effort | Risk | Blocker |
|----------|-------|--------|--------|------|---------|
| 1 | head_dim < 16 crashes | Add validation | 5 min | None | YES |
| 2 | Gather loop slow | Optimize to direct indexing | 2 hrs | Medium | No |
| 3 | Norm semantics unclear | Update docstring | 5 min | None | No |

---

## Testing

After any fixes, run:
```bash
TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas pytest tests/test_kernel_redteam.py -v

# All 24 tests must pass
```

---

## Implementation Order

1. **Immediately**: Add head_dim validation (Priority 1)
2. **Before merge**: Run full test suite
3. **Future**: Optimize gather loop if profiling shows need (Priority 2)
4. **Anytime**: Improve documentation (Priority 3)
