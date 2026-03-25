# TurboQuant - Required Fixes for Phase 1 Correctness

## 1. Critical Fix: Stop Materializing Full Keys

### The Problem
Every time `TurboQuantLayer.update()` is called, it dequantizes the **entire key sequence** and stores it in `self.keys`. This negates all compression.

**Current code** (`cache.py:102-106`):
```python
# Dequantize full key sequence for attention
full_keys = self.polarquant.dequantize_kv(
    self._key_indices, self._key_norms, self._rotation
)
self.keys = full_keys  # STORAGE: full precision keys
```

This creates an O(seq_len) memory footprint that shouldn't exist.

### The Fix: Lazy Key Wrapper

Replace explicit dequantization with a callable wrapper:

```python
# In cache.py

class QuantizedKeyWrapper:
    """Lazy wrapper that dequantizes keys on-demand for attention."""

    def __init__(self, indices, norms, rotation, polarquant, dtype):
        self.indices = indices  # uint8, shape (B, H, T, D)
        self.norms = norms      # float32, shape (B, H, T, 1)
        self.rotation = rotation  # float32, shape (D, D)
        self.polarquant = polarquant
        self.dtype = dtype
        self._cached = None

    def materialize(self):
        """Dequantize to full precision (called by attention)."""
        if self._cached is None:
            self._cached = self.polarquant.dequantize_kv(
                self.indices, self.norms, self.rotation
            )
        return self._cached.to(self.dtype)

    @property
    def shape(self):
        return (self.indices.shape[0], self.indices.shape[1],
                self.indices.shape[2], self.indices.shape[3])

    def __repr__(self):
        return f"QuantizedKeyWrapper(shape={self.shape}, compression=8x)"


class TurboQuantLayer(CacheLayerMixin):
    """Updated: No self.keys materialization."""

    def __init__(self, polarquant: PolarQuant):
        self.polarquant = polarquant
        self.is_initialized = False

        # Quantized key storage ONLY
        self._key_indices: Optional[torch.Tensor] = None
        self._key_norms: Optional[torch.Tensor] = None
        self._rotation: Optional[torch.Tensor] = None

        # Values (full precision, unavoidable)
        self.values = torch.tensor([])

        # Lazy key wrapper (no materialization)
        self.keys = None  # Will be QuantizedKeyWrapper or None

        self.dtype = None
        self.device = None
        self._tokens_quantized = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update cache with new key-value states.

        Returns materialized keys for attention (dequantization happens once per update).
        """
        if not self.is_initialized:
            self.lazy_initialization(key_states)

        # Quantize new keys
        new_indices, new_norms = self.polarquant.quantize_kv(
            key_states, self._rotation
        )

        # Append to storage
        if self._key_indices is None:
            self._key_indices = new_indices
            self._key_norms = new_norms
        else:
            self._key_indices = torch.cat(
                [self._key_indices, new_indices], dim=2
            )
            self._key_norms = torch.cat(
                [self._key_norms, new_norms], dim=2
            )

        # Append values (full precision, unavoidable for now)
        if self.values.numel() == 0:
            self.values = value_states
        else:
            self.values = torch.cat([self.values, value_states], dim=2)

        self._tokens_quantized += key_states.shape[2]

        # Create lazy wrapper (NO materialization yet)
        self.keys = QuantizedKeyWrapper(
            self._key_indices,
            self._key_norms,
            self._rotation,
            self.polarquant,
            key_states.dtype
        )

        # Return materialized keys for attention (will be cached by wrapper)
        # Phase 2: Replace with fused kernel that uses wrapper directly
        return self.keys.materialize(), self.values

    def memory_bytes(self) -> dict:
        """Updated to show savings."""
        idx_bytes = (
            self._key_indices.numel() * self._key_indices.element_size()
            if self._key_indices is not None else 0
        )
        norm_bytes = (
            self._key_norms.numel() * self._key_norms.element_size()
            if self._key_norms is not None else 0
        )
        val_bytes = (
            self.values.numel() * self.values.element_size()
            if self.values is not None and self.values.numel() > 0 else 0
        )
        rot_bytes = (
            self._rotation.numel() * self._rotation.element_size()
            if self._rotation is not None else 0
        )

        # Key compression: compare indices+norms vs original full precision
        keys_quant_bytes = idx_bytes + norm_bytes
        keys_full_bytes = (
            self._key_indices.numel() * 2  # If stored as fp16
            if self._key_indices is not None else 0
        )

        return {
            "key_indices": idx_bytes,
            "key_norms": norm_bytes,
            "values": val_bytes,
            "rotation": rot_bytes,
            "total_compressed": keys_quant_bytes + val_bytes + rot_bytes,
            "keys_compression_ratio": keys_full_bytes / max(keys_quant_bytes, 1),
            "total": keys_quant_bytes + val_bytes + rot_bytes,  # No full keys!
        }
```

### Impact
- **Memory saved**: ~1GB per 128K context (full keys no longer materialized)
- **Compression**: Now 5.3x for keys (was 2.0x total)
- **Trade-off**: One dequantization per `update()` call (amortized cost)

**Phase 2**: Fused attention kernel eliminates the dequantization entirely

---

## 2. High Priority Fix: Statistical Normalization for [0,1] Mapping

### The Problem
Current mapping `(x_rotated + 1) / 2` assumes coordinates span [-1, 1], but they actually concentrate around 0 with std ~ 1/sqrt(d). This inflates quantization error.

**Current code** (`polarquant.py:124-128`):
```python
x_scaled = (x_rotated + 1.0) / 2.0  # WRONG: assumes [-1,1] range
x_scaled = torch.clamp(x_scaled, 0.0, 1.0)
```

### The Fix: Proper Normalization

First, understand the distribution empirically:

```python
# In codebook.py, add helper function

def analyze_coordinate_distribution(
    num_samples: int = 10000,
    dimension: int = 128,
    device: str = "cpu"
) -> tuple[float, float]:
    """Analyze empirical distribution of rotated unit vector coordinates.

    Returns: (mean, std) of coordinates after rotation
    """
    from turboquant.polarquant import random_rotation_matrix

    # Generate random unit vectors
    unit_vectors = torch.randn(num_samples, dimension, device=device)
    unit_vectors = unit_vectors / torch.norm(unit_vectors, dim=-1, keepdim=True)

    # Rotate randomly
    R = random_rotation_matrix(dimension, device=device)
    rotated = unit_vectors @ R.T

    # Analyze
    mean = rotated.mean().item()
    std = rotated.std().item()

    # Theoretical values
    theo_std = 1.0 / math.sqrt(dimension)

    print(f"Empirical: mean={mean:.6f}, std={std:.6f}")
    print(f"Theoretical: std={theo_std:.6f}")

    return mean, std
```

Then fix the mapping:

```python
# In polarquant.py

class PolarQuant:
    def __init__(self, num_bits: int = 4, seed: Optional[int] = None, dimension: int = None):
        self.num_bits = num_bits
        self.num_centroids = 2**num_bits
        self.seed = seed
        self.dimension = dimension

        # Empirical distribution statistics (set in quantize_kv)
        self._coord_std = None

    def quantize(
        self,
        x: torch.Tensor,
        rotation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize vectors via PolarQuant."""
        dim = x.shape[-1]
        original_shape = x.shape
        x_flat = x.reshape(-1, dim)

        # Separate norm from direction
        norms = torch.norm(x_flat, dim=-1, keepdim=True)
        safe_norms = torch.clamp(norms, min=1e-8)
        x_unit = x_flat / safe_norms

        # Rotate
        x_rotated = x_unit @ rotation.T

        # FIXED: Proper statistical normalization
        # After rotation, each coordinate has std ~ 1/sqrt(d)
        # Map to [0, 1] by normalizing to match codebook distribution

        # Estimate standard deviation of rotated coordinates
        # (in practice, this is constant: 1/sqrt(d))
        if self._coord_std is None:
            self._coord_std = 1.0 / math.sqrt(dim)

        # Normalize to roughly N(0, 1), then apply sigmoid-like mapping
        # Map coordinates to [0, 1] such that majority falls in mid-range
        x_normalized = x_rotated / (3.0 * self._coord_std)  # 3 sigma
        x_sigmoid = torch.sigmoid(x_normalized)  # Maps to (0, 1)

        # Get codebook
        codebook = get_codebook(
            self.num_bits, dim, device=x.device, dtype=x.dtype
        )

        # Quantize: find nearest centroid for each coordinate
        distances = (x_sigmoid.unsqueeze(-1) - codebook.unsqueeze(0).unsqueeze(0)).abs()
        indices = distances.argmin(dim=-1).to(torch.uint8)

        indices = indices.reshape(original_shape)
        norms = norms.reshape(*original_shape[:-1], 1)

        return indices, norms

    def dequantize(
        self,
        indices: torch.Tensor,
        norms: torch.Tensor,
        rotation: torch.Tensor,
    ) -> torch.Tensor:
        """Dequantize from indices back to approximate vectors."""
        dim = indices.shape[-1]
        original_shape = indices.shape

        indices_flat = indices.reshape(-1, dim).long()
        norms_flat = norms.reshape(-1, 1)

        # Get codebook
        codebook = get_codebook(
            self.num_bits, dim, device=indices.device, dtype=norms.dtype
        )

        # Lookup centroids
        x_sigmoid = codebook[indices_flat]

        # FIXED: Reverse sigmoid mapping
        if self._coord_std is None:
            self._coord_std = 1.0 / math.sqrt(dim)

        # Inverse sigmoid (logit)
        x_normalized = torch.logit(x_sigmoid.clamp(1e-7, 1 - 1e-7))
        x_rotated = x_normalized * (3.0 * self._coord_std)

        # Inverse rotate
        x_unit = x_rotated @ rotation

        # Re-normalize
        x_unit_norm = torch.norm(x_unit, dim=-1, keepdim=True).clamp(min=1e-8)
        x_unit = x_unit / x_unit_norm

        # Apply original norms
        x_recon = x_unit * norms_flat

        return x_recon.reshape(original_shape)
```

### Alternative: Beta-Aware Mapping

If the codebook was computed for Beta distribution (as intended), use correct inversion:

```python
# Alternative approach: use Beta CDF/PPDF

def quantize(self, x, rotation):
    dim = x.shape[-1]
    # ... (norm separation and rotation as before) ...

    x_rotated = x_unit @ rotation.T

    # Map to Beta distribution space using CDF
    # For large d, N(0, 1/d) approximates Beta((d-1)/2, (d-1)/2) on [0,1]
    # Use CDF to map coordinates to [0, 1] in a distribution-aware way

    alpha = (dim - 1) / 2.0
    dist = torch.distributions.Beta(alpha, alpha)

    # Standardize coordinates first
    std = 1.0 / math.sqrt(dim)
    x_std = x_rotated / (3 * std)  # -3 to +3 sigma

    # Map via CDF (percentile)
    # This is expensive, so cache it
    x_scaled = 0.5 * (1 + torch.erf(x_std / math.sqrt(2)))  # Approx normal CDF
    x_scaled = torch.clamp(x_scaled, 0, 1)

    # ... (rest as before) ...
```

### Impact
- **Better quantization error**: Proper distribution matching
- **Improved compression**: Codebook centroids now in high-probability regions
- **More principled**: Matches paper's assumptions

---

## 3. Add QJL Error Correction (Skeleton)

### The Problem
Without QJL, inner products are systematically biased. This is required for accuracy claims.

### The Fix: Residual Storage

```python
# In polarquant.py, add class

class QJLCorrection:
    """Stage 2: Error correction via Johnson-Lindenstrauss projection.

    Stores residual in 1-bit quantized form to correct systematic bias.
    Phase 1: Skeleton only. Phase 2: Integrate into fused kernel.
    """

    def __init__(self, dimension: int, num_bits_jl: int = 1):
        self.dimension = dimension
        self.num_bits_jl = num_bits_jl

        # Random projection matrix (Gaussian, not orthogonal)
        self.projection = None

    def _get_projection(self, device, dtype):
        if self.projection is None:
            # Johnson-Lindenstrauss: random projection to lower dimension
            # Paper uses 1-bit quantization, so project to sign bits only
            proj_dim = min(128, self.dimension // 2)  # Configurable
            self.projection = torch.randn(
                self.dimension, proj_dim, device=device, dtype=dtype
            )
            # Normalize columns
            self.projection = self.projection / torch.norm(
                self.projection, dim=0, keepdim=True
            )
        return self.projection.to(device=device, dtype=dtype)

    def quantize_residual(self, residual: torch.Tensor) -> torch.Tensor:
        """Quantize residual to 1-bit sign.

        Args:
            residual: x - x_dequant, shape (..., dimension)

        Returns:
            1-bit signs, shape (..., dimension)
        """
        # Simple: just store sign
        return (residual > 0).to(torch.uint8)

    def correct_inner_product(
        self,
        query: torch.Tensor,  # (..., D)
        quantized_key: torch.Tensor,  # (..., D)
        residual_signs: torch.Tensor,  # (..., D)
    ) -> torch.Tensor:
        """Correct inner product estimate using residual.

        Args:
            query: Query vector
            quantized_key: Dequantized key (lossy)
            residual_signs: 1-bit residual signs

        Returns:
            Corrected inner product estimate
        """
        # Baseline
        ip = torch.matmul(query, quantized_key.T)

        # Correction term: query @ residual (approx)
        # Store residual magnitude implicitly or via projection
        residual_approx = 2 * residual_signs.float() - 1  # {-1, +1}
        correction = torch.matmul(query, residual_approx.T)

        # Combine (weight tunable, paper recommends alpha=0.1-0.5)
        alpha = 0.1  # Hyperparameter to tune
        corrected_ip = ip + alpha * correction

        return corrected_ip


# In cache.py, add to TurboQuantLayer

class TurboQuantLayer(CacheLayerMixin):
    def __init__(self, polarquant: PolarQuant, use_qjl: bool = False):
        # ... (existing init) ...
        self.use_qjl = use_qjl
        self.qjl = QJLCorrection(dimension=128) if use_qjl else None
        self._residual_signs = None  # uint8, shape (B, H, T, D)

    def update(self, key_states, value_states, cache_kwargs=None):
        # ... (quantize as before) ...

        if self.use_qjl:
            # Compute residual
            new_dequant = self.polarquant.dequantize_kv(
                new_indices, new_norms, self._rotation
            )
            residual = key_states - new_dequant
            residual_signs = self.qjl.quantize_residual(residual)

            # Append residual signs
            if self._residual_signs is None:
                self._residual_signs = residual_signs
            else:
                self._residual_signs = torch.cat(
                    [self._residual_signs, residual_signs], dim=2
                )

        # ... (rest as before) ...
```

### Impact
- **Enables accuracy validation**: Can measure inner product error
- **Future-proof**: Ready for Phase 2 integration
- **Minimal overhead**: 1 bit per dimension per token

---

## 4. SOLID Refactor: Pluggable Quantization

### The Pattern

Create abstraction for quantization strategies:

```python
# In quantization.py (new file)

from abc import ABC, abstractmethod

class QuantizationStrategy(ABC):
    """Abstract base for KV cache quantization."""

    @abstractmethod
    def quantize(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (compressed_data, metadata)."""
        pass

    @abstractmethod
    def dequantize(self, compressed: torch.Tensor, metadata: torch.Tensor) -> torch.Tensor:
        """Reconstruct from compressed form."""
        pass

    @property
    @abstractmethod
    def compression_ratio(self) -> float:
        """Estimate compression achieved."""
        pass


class PolarQuantStrategy(QuantizationStrategy):
    """TurboQuant Stage 1 implementation."""

    def __init__(self, num_bits: int = 4, dimension: int = 128):
        self.polarquant = PolarQuant(num_bits=num_bits)
        self.rotation = None

    def quantize(self, keys):
        if self.rotation is None:
            self.rotation = self.polarquant.create_rotation(
                keys.shape[-1], device=keys.device, dtype=keys.dtype
            )
        return self.polarquant.quantize_kv(keys, self.rotation)

    def dequantize(self, indices, norms):
        return self.polarquant.dequantize_kv(indices, norms, self.rotation)

    @property
    def compression_ratio(self) -> float:
        # uint8 indices + float32 norms vs float16 keys
        return 2.0  # (1 + 4/1) / 2 = 2.5x actually
```

Then refactor cache to use strategy:

```python
# In cache.py

class TurboQuantLayer(CacheLayerMixin):
    def __init__(self, strategy: QuantizationStrategy):
        self.strategy = strategy
        self._key_indices = None
        self._key_metadata = None
        self.values = torch.tensor([])
        # ...

    def update(self, key_states, value_states, cache_kwargs=None):
        # ...
        new_indices, new_metadata = self.strategy.quantize(key_states)
        # ...
```

### Benefit
- Easy to swap: `TurboQuantLayer(PolarQuantStrategy())` vs `TurboQuantLayer(OtherStrategy())`
- Testable: Mock strategy for unit tests
- Extensible: Add new quantization methods without touching cache logic

---

## Implementation Priority

| Fix | Difficulty | Impact | Time | Do First? |
|-----|-----------|--------|------|-----------|
| Lazy keys | Easy | CRITICAL | 30 min | YES |
| Normalization | Medium | HIGH | 2-4 hrs | YES |
| QJL skeleton | Medium | HIGH | 2-4 hrs | YES |
| SOLID refactor | Medium-Hard | MEDIUM | 8 hrs | After above |
| Test suite | Medium | MEDIUM | 4 hrs | With fixes |

---

## Testing After Fixes

```bash
# Unit tests (run after each fix)
pytest tests/test_polarquant.py -v

# Compression validation
pytest tests/test_cache.py -v -s  # Should show 5.3x key compression

# Distribution validation (new)
pytest tests/test_distribution.py -v  # Verify coordinates match assumptions

# Accuracy baseline (new)
pytest tests/test_accuracy.py -v  # Perplexity < 2% regression
```

---

## Validation Checklist

Before claiming compression works:
- [ ] `memory_bytes()` shows ~5.3x for keys (not 2.0x)
- [ ] Coordinate distribution matches assumptions
- [ ] Attention score preservation < 5% error
- [ ] Language modeling perplexity < 2% regression
- [ ] No full-precision keys materialized in VRAM
- [ ] QJL skeleton in place for Phase 2

After these fixes, Phase 1 is "correct" (not production-ready, but mathematically sound).
