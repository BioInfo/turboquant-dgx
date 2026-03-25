# ARCHITECT MEMO: TurboQuant Implementation Review

**TO**: Project Lead
**FROM**: Claude Code (Architect Reviewer)
**DATE**: 2026-03-25
**RE**: Critical Findings in Phase 1 Implementation

---

## TL;DR

**The Bad News**: The claimed compression (6x+) is not being achieved. Actual compression is **2.0x**, not because the algorithm is wrong, but because **full-precision keys are being materialized and stored in VRAM** on every cache update. This defeats the entire purpose of quantization.

**The Good News**: The underlying PolarQuant algorithm is mathematically correct. The fix is architectural, not algorithmic. With two days of work, Phase 1 can be fixed to achieve the intended 5-6x compression for keys.

**The Urgent Point**: If you ship Phase 1 to users expecting 6x compression, they will hit 128K context limits immediately (current overhead is too high). Do not claim compression gains until fixes are in place.

---

## The Smoking Gun: Why Compression Doesn't Work

**In `TurboQuantLayer.update()` (cache.py, lines 102-106)**:

```python
# Dequantize full key sequence for attention
full_keys = self.polarquant.dequantize_kv(
    self._key_indices, self._key_norms, self._rotation
)
self.keys = full_keys  # <-- STORES FULL PRECISION IN VRAM
return full_keys, self.values
```

This means:
1. Keys are quantized to **393 MB** (indices + norms for 128K context)
2. Immediately dequantized to **1048 MB** (full precision)
3. Stored in `self.keys` (**does not get garbage collected**)
4. Total overhead: 393 + 1048 = **1441 MB** vs **2096 MB** if never quantized

**Result**: 2.0x compression instead of 5.3x

**Math**:
- Quantized: 131 MB (uint8 indices) + 262 MB (float32 norms) = 393 MB
- Expected savings: 2096 - 393 = **1703 MB saved** (5.3x compression)
- Actual savings: 2096 - 1441 = **655 MB saved** (2.0x compression)
- **Gap: 1048 MB** (exactly the dequantized key storage)

---

## Three Core Issues

### 1. Architectural: Full Keys Materialization (CRITICAL)

**Problem**: Every `update()` call dequantizes the entire sequence.

**Impact**:
- Compression claim is false (2.0x != 5.3x)
- O(seq_len) dequantization per token (kills performance at 128K)
- Wastes GPU memory (49 GB instead of 50 GB margin)

**Fix**: Store indices + norms only, use lazy wrapper for on-demand dequantization.

**Effort**: 30 minutes
**Phase**: Phase 1 blocker (must fix before claiming compression)

---

### 2. Algorithmic: [0,1] Mapping (HIGH PRIORITY)

**Problem**: The linear mapping `(x_rotated + 1) / 2` assumes coordinates span [-1, 1], but they actually follow N(0, 1/sqrt(d)).

For d=128:
- 99.7% of coordinates fall in [-0.26, 0.26]
- Linear mapping compresses this into [0.37, 0.63] (25% of codebook range)
- Codebook optimized for Beta distribution (supports [0, 1])
- **Result**: Quantization error inflated, compression ratio lower

**Impact**:
- Suboptimal quantization (more error than necessary)
- Codebook centroids not in high-probability regions
- Violates paper's assumption about coordinate distribution

**Fix**: Use proper statistical normalization (sigmoid mapping or Beta CDF).

**Effort**: 2-4 hours
**Phase**: Phase 1, needed for accurate results

---

### 3. Incomplete: Missing QJL Error Correction (HIGH PRIORITY)

**Problem**: Stage 2 of TurboQuant is not implemented. This includes:
- Johnson-Lindenstrauss residual projection
- 1-bit sign quantization per dimension
- Bias correction for inner products

**Impact**:
- Attention scores are systematically biased (quantization error not corrected)
- Can't claim "quality preservation" without this
- Tests only validate cosine similarity (not the right metric for attention)

**Fix**: Implement residual storage (QJL skeleton for Phase 2 integration).

**Effort**: 2-4 hours
**Phase**: Part of Phase 1 correctness, needed for accuracy claims

---

## What Works Well

1. **PolarQuant algorithm**: QR rotation, norm separation, Lloyd-Max codebook all correct
2. **Cache API integration**: Full transformers compatibility achieved
3. **Test infrastructure**: Good coverage of core functionality
4. **Rotation matrix generation**: Proper Haar sampling

---

## What Doesn't Work

| Issue | Severity | Root Cause | Impact |
|-------|----------|-----------|--------|
| Full keys materialized | CRITICAL | Arch design | 2.0x instead of 5.3x compression |
| [0,1] mapping wrong | HIGH | Math assumption | Inflated quantization error |
| No QJL | HIGH | Incomplete impl | Biased attention scores |
| No accuracy benchmarks | MEDIUM | Testing gap | Can't validate quality |
| SOLID violations | MEDIUM | Code structure | Hard to optimize Phase 2 |
| No long-sequence perf test | MEDIUM | Testing gap | Hidden O(seq_len) bottleneck |

---

## Risk Assessment

### If You Ship Phase 1 as-is

**User Experience**:
- Load a 122B model: works ✓
- Generate at 128K context: fails ✗ (OOM due to full key materialization)
- Get 6x compression: fails ✗ (actually 2x)

**Credibility**: Low. Claims don't match reality.

**Phase 2 Integration**: Difficult. Architecture needs refactoring to support kernel fusion.

### If You Fix Phase 1 First

**User Experience**:
- Load a 122B model: works ✓
- Generate at 128K context: works ✓ (with ~5x compression)
- Get promised compression: works ✓ (5.3x for keys, 3x overall with values)

**Credibility**: High. Delivery matches claims.

**Phase 2 Integration**: Clean. Fused kernel plugs in naturally.

---

## Recommended Timeline

### This Week (3 days)
1. **Day 1** (4 hrs): Fix full key materialization
   - Remove `self.keys` storage
   - Implement lazy wrapper
   - Verify 5.3x compression in tests

2. **Day 1-2** (6 hrs): Fix [0,1] mapping
   - Implement proper normalization
   - Regenerate codebooks
   - Re-validate quantization error

3. **Day 2** (4 hrs): Add QJL skeleton
   - Implement residual storage
   - Add bias correction scaffold
   - Plan Phase 2 integration

4. **Day 2-3** (4 hrs): Enhanced testing
   - Add distribution validation test
   - Add attention score preservation test
   - Add long-sequence performance test

### Week 2 (2 days)
5. **SOLID refactor** (8 hrs): Extract QuantizationStrategy interface
   - Prepare for Phase 2 variants
   - Improve testability

### Week 3+ (Phase 2)
6. **Fused attention kernel**: Triton implementation
7. **QJL integration**: Full error correction
8. **Performance optimization**: Kernel tuning

---

## Decision Points

### For You to Decide

**Q1: Ship Phase 1 now (with caveats) or delay for fixes?**
- **Now**: Faster research iteration, but misleading compression claims
- **Fix first**: Slower, but credible and Phase 2-ready

**Recommendation**: Fix first. 3 days of work is worth getting the architecture right.

---

**Q2: What's the minimum viable Phase 1?**
- Quantization without dequantization?
- Full accuracy (with QJL) or approximation (without)?

**Recommendation**: Full fixes above. Phase 1 should be "correct prototype," not "broken release."

---

## Appendix: File Locations & Severity

### Critical (Must Fix)
- `cache.py:102-106` – Remove full key storage
- `polarquant.py:124-128` – Fix [0,1] mapping

### High (Should Fix)
- `polarquant.py:147-191` – Update dequantize to match fix
- `cache.py` – Add QJL skeleton
- `tests/` – Add distribution/accuracy tests

### Medium (Nice to Have)
- Refactor for SOLID principles
- Performance profiling at 128K
- Rotation matrix sharing across layers

### Documentation
- Add math doc explaining distribution assumptions
- Add architecture doc for Phase 2 planning

---

## Final Assessment

**Verdict**: Phase 1 has a **sound foundation** (correct algorithms) but a **flawed architecture** (materialization of full data). The issues are **fixable in 3-4 days** of focused work. This is not a fundamental problem with TurboQuant; it's an implementation oversight that's easy to correct.

**Confidence**: High that fixes will work. All issues are well-understood, testable, and non-breaking to the core algorithm.

**Next Step**: Review this memo with project lead, decide on timeline, and proceed with fixes per `FIXES_REQUIRED.md`.

---

**Questions?** See `ARCH_REVIEW.md` for detailed analysis or `FIXES_REQUIRED.md` for implementation guidance.
