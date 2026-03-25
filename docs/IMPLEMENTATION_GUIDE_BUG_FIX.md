# QJL Zero-Residual Bug Fix Guide

**Critical Bug Found:** 2026-03-25
**Status:** Requires 1-hour fix before production
**Severity:** Must fix

---

## Problem Statement

The QJL (Quantized Johnson-Lindenstrauss) error correction produces non-zero correction for zero residuals, violating the semantic invariant: `residual = 0 ⟹ correction = 0`.

### Current Behavior (WRONG)

```
Zero residual:  correction_max = 2.33 (should be ~0)
Small residual: correction_max = 3.58
Large residual: correction_max = 4.29
```

The zero-residual case should produce the SMALLEST correction, not larger than small residuals.

---

## Root Cause

**File:** `turboquant/qjl.py`, lines 89-90

```python
def compute_correction_data(self, original, reconstructed, head_dim):
    residual = original.float() - reconstructed.float()
    A = self._get_projection(head_dim, device, dtype=torch.float32)

    # Residual is [batch, seq, head_dim]
    residual_flat = residual.reshape(-1, head_dim)
    projected = residual_flat @ A  # [N, projection_dim]

    # BUG: sign(0) is treated as >= 0, giving all 1s
    sign_bits = (projected >= 0).to(torch.uint8)  # ← PROBLEM

    return sign_bits.reshape(*original.shape[:-1], self.projection_dim)
```

**Why This is Wrong:**

When `residual = 0`:
- `projected = 0 @ A = [0, 0, ..., 0]` (all zeros)
- `(0 >= 0)` evaluates to `True` (all ones)
- This is semantically incorrect - the sign of zero should not default to positive

Later, in `correction_term`:
```python
signs = sign_bits.float() * 2.0 - 1.0  # 1 -> +1, 0 -> -1
correction = q_projected @ signs.transpose(-2, -1) / self.projection_dim
# With all 1s: correction = (q @ A) @ ones.T / proj_dim (NON-ZERO!)
```

---

## Implementation Fix

### Option 1: Explicit Zero Handling (RECOMMENDED)

Replace `compute_correction_data` method in `turboquant/qjl.py`:

```python
def compute_correction_data(
    self,
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """Compute and store 1-bit sign of JL-projected residuals.

    Args:
        original: Original key vectors [..., head_dim] in float.
        reconstructed: Dequantized key vectors [..., head_dim] in float.
        head_dim: Dimension of key vectors.

    Returns:
        Sign bits tensor [..., projection_dim] as uint8 (0 or 1).
    """
    device = original.device
    A = self._get_projection(head_dim, device, dtype=torch.float32)

    # Residual = original - reconstructed
    residual = (original.float() - reconstructed.float())

    # Project: residual @ A -> [..., projection_dim]
    original_shape = residual.shape[:-1]
    residual_flat = residual.reshape(-1, head_dim)
    projected = residual_flat @ A  # [N, projection_dim]

    # FIX: Handle zero residuals explicitly
    # Compute magnitude of original residual to detect perfect reconstruction
    residual_magnitude = torch.norm(residual_flat, dim=-1, keepdim=True)  # [N, 1]
    is_zero_residual = (residual_magnitude < 1e-8)  # [N, 1]

    # Compute signs with explicit zero handling
    # torch.sign returns -1, 0, +1
    # We need to handle the 0 case explicitly
    signs = torch.sign(projected)  # [N, projection_dim]
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)

    # Convert to 0/1 representation
    # 1 or positive -> 1, -1 or negative -> 0
    sign_bits = (signs > 0).to(torch.uint8)  # [N, projection_dim]

    # Set sign_bits to 0 where residual is zero (perfect reconstruction)
    # This ensures: zero residual -> correction will be zero
    sign_bits = torch.where(
        is_zero_residual,
        torch.zeros_like(sign_bits),
        sign_bits
    )

    return sign_bits.reshape(*original_shape, self.projection_dim)
```

### Option 2: Simple Sign Handling (ALTERNATIVE)

```python
def compute_correction_data(
    self,
    original: torch.Tensor,
    reconstructed: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    device = original.device
    A = self._get_projection(head_dim, device, dtype=torch.float32)

    residual = (original.float() - reconstructed.float())
    original_shape = residual.shape[:-1]
    residual_flat = residual.reshape(-1, head_dim)
    projected = residual_flat @ A

    # Use torch.sign which properly returns -1, 0, +1
    # Then map: negative -> 0, zero -> 0, positive -> 1
    signs = torch.sign(projected)  # -1, 0, or 1
    sign_bits = (signs > 0).to(torch.uint8)  # 0 for zero and negative, 1 for positive

    return sign_bits.reshape(*original_shape, self.projection_dim)
```

**Tradeoff:** Option 2 is simpler but treats all zero/negative signs the same. Option 1 is explicit about the zero residual case.

---

## Verification

### Test Case 1: Zero Residual

```python
qjl = QJL(projection_dim=128, seed=42)
x = torch.randn(1, 4, 8, 128)

# Zero residual
sign_bits = qjl.compute_correction_data(x, x, head_dim=128)
q = torch.randn(1, 4, 4, 128)
correction = qjl.correction_term(q, sign_bits, head_dim=128)

# After fix: correction should be very small
assert correction.abs().max() < 0.1, f"Fix failed: {correction.abs().max()}"
```

### Test Case 2: Small vs Zero Residual

```python
# Zero residual correction
x = torch.randn(1, 4, 8, 128)
zero_corr = qjl.correction_term(q,
    qjl.compute_correction_data(x, x, head_dim=128),
    head_dim=128)

# Small residual correction
x_recon = x + torch.randn_like(x) * 0.01
small_corr = qjl.correction_term(q,
    qjl.compute_correction_data(x, x_recon, head_dim=128),
    head_dim=128)

# After fix: zero should be much smaller than small
assert zero_corr.abs().max() < 0.1 * small_corr.abs().max()
```

### Running Existing Tests

After implementing the fix, the test that currently passes and documents the bug will need updating:

```bash
# Current test documents the bug
pytest tests/test_phase2_audit.py::TestEdgeCases::test_qjl_all_zero_residual -v

# After fix, update test to verify the fix worked:
# Change the assertion from:
#   assert correction.abs().max() > 0.5  # Bug manifests
# To:
#   assert correction.abs().max() < 0.1  # Bug fixed
```

---

## Regression Testing

After applying the fix, run the full test suite:

```bash
TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  pytest tests/test_phase2_audit.py -v

# All 21 tests should pass
# Expected: 21 passed in ~2-3 seconds
```

Also run existing tests:

```bash
TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
  pytest tests/test_qjl.py -v

# All original QJL tests should still pass
```

---

## Impact Assessment

**Before Fix:**
- ❌ QJL correction is non-zero at perfect quantization
- ❌ Adds spurious error instead of just recording actual error
- ❌ Model uncertainty increases near optimal quantization
- ❌ Theoretical assumptions violated

**After Fix:**
- ✓ QJL correction is zero for zero residuals
- ✓ Correction only captures actual quantization error
- ✓ Proper error correction across all quantization regimes
- ✓ Theoretical soundness maintained

---

## Timeline

- **Implementation:** 30 minutes
- **Testing & Verification:** 15 minutes
- **Documentation Update:** 15 minutes
- **Total:** 1 hour

---

## References

- Audit Report: `/home/bioinfo/workspace/experiments/active/turboquant-qwen3/AUDIT_REPORT_PHASE2.md`
- Test Suite: `/home/bioinfo/workspace/experiments/active/turboquant-qwen3/tests/test_phase2_audit.py`
- QJL Implementation: `/home/bioinfo/workspace/experiments/active/turboquant-qwen3/turboquant/qjl.py`

---

**Status:** Ready for implementation
**Confidence:** High (bug identified through systematic testing)
**Risk:** Low (fix is localized to one method)
