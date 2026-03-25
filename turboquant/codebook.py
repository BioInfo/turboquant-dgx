"""Lloyd-Max optimal codebook generation for TurboQuant.

After random rotation, each coordinate of a d-dimensional vector follows
Beta((d-1)/2, (d-1)/2). The Lloyd-Max algorithm finds the optimal scalar
quantizer centroids for this distribution, minimizing MSE.

Codebooks are cached to disk since they only depend on (dimension, num_bits).
"""

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy import stats as sp_stats


CACHE_DIR = Path.home() / ".cache" / "turboquant" / "codebooks"


def _beta_params(dimension: int) -> tuple[float, float]:
    """Beta distribution parameters for rotated coordinates."""
    alpha = (dimension - 1) / 2.0
    return alpha, alpha


def _lloyd_max_1d(
    pdf_x: np.ndarray,
    pdf_y: np.ndarray,
    num_centroids: int,
    num_iterations: int = 300,
) -> np.ndarray:
    """Run Lloyd-Max algorithm on a 1D distribution defined by (pdf_x, pdf_y).

    Args:
        pdf_x: Grid points where PDF is evaluated.
        pdf_y: PDF values at grid points.
        num_centroids: Number of quantization levels (2^num_bits).
        num_iterations: Optimization iterations.

    Returns:
        Sorted centroid array of shape (num_centroids,).
    """
    # Initialize centroids from quantiles of the CDF
    cdf = np.cumsum(pdf_y)
    cdf = cdf / cdf[-1]
    quantile_positions = np.linspace(
        0.5 / num_centroids, 1.0 - 0.5 / num_centroids, num_centroids
    )
    centroids = np.interp(quantile_positions, cdf, pdf_x)

    dx = pdf_x[1] - pdf_x[0]

    for _ in range(num_iterations):
        # Compute decision boundaries (midpoints between centroids)
        boundaries = (centroids[:-1] + centroids[1:]) / 2.0

        # Update each centroid as conditional mean of its region
        new_centroids = np.zeros_like(centroids)
        for i in range(num_centroids):
            lo = boundaries[i - 1] if i > 0 else pdf_x[0]
            hi = boundaries[i] if i < num_centroids - 1 else pdf_x[-1]

            mask = (pdf_x >= lo) & (pdf_x <= hi)
            region_pdf = pdf_y[mask]
            region_x = pdf_x[mask]

            total_mass = np.sum(region_pdf) * dx
            if total_mass > 1e-12:
                new_centroids[i] = np.sum(region_x * region_pdf) * dx / total_mass
            else:
                new_centroids[i] = centroids[i]

        centroids = np.sort(new_centroids)

    return centroids


class LloydMaxCodebook:
    """Generate and cache Lloyd-Max optimal codebooks for the Beta distribution
    arising from random rotation of high-dimensional vectors.

    Args:
        num_bits: Quantization bit width (2, 3, or 4).
        dimension: Vector dimension (typically head_dim, e.g. 128).
        num_iterations: Lloyd-Max optimization iterations.
        grid_points: Number of grid points for PDF evaluation.
    """

    def __init__(
        self,
        num_bits: int = 4,
        dimension: int = 128,
        num_iterations: int = 300,
        grid_points: int = 4096,
    ):
        if num_bits < 1 or num_bits > 8:
            raise ValueError(f"num_bits must be 1-8, got {num_bits}")
        if dimension < 2:
            raise ValueError(f"dimension must be >= 2, got {dimension}")

        self.num_bits = num_bits
        self.dimension = dimension
        self.num_centroids = 2**num_bits
        self.num_iterations = num_iterations
        self.grid_points = grid_points

        self._centroids: Optional[np.ndarray] = None

    @property
    def cache_key(self) -> str:
        return f"b{self.num_bits}_d{self.dimension}_i{self.num_iterations}"

    @property
    def cache_path(self) -> Path:
        return CACHE_DIR / f"{self.cache_key}.json"

    def _load_from_cache(self) -> Optional[np.ndarray]:
        if self.cache_path.exists():
            data = json.loads(self.cache_path.read_text())
            return np.array(data["centroids"], dtype=np.float64)
        return None

    def _save_to_cache(self, centroids: np.ndarray) -> None:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        data = {
            "num_bits": self.num_bits,
            "dimension": self.dimension,
            "num_centroids": self.num_centroids,
            "num_iterations": self.num_iterations,
            "centroids": centroids.tolist(),
        }
        self.cache_path.write_text(json.dumps(data, indent=2))

    def generate(self, force: bool = False) -> np.ndarray:
        """Generate or load the optimal codebook.

        Args:
            force: If True, regenerate even if cached.

        Returns:
            Centroid array of shape (num_centroids,).
        """
        if not force and self._centroids is not None:
            return self._centroids

        if not force:
            cached = self._load_from_cache()
            if cached is not None:
                self._centroids = cached
                return cached

        alpha, beta_param = _beta_params(self.dimension)
        dist = sp_stats.beta(alpha, beta_param)

        # Build PDF grid over the support [0, 1] with concentration at +/- 6 sigma
        # Beta distribution is on [0, 1], but we add small margin
        lo = max(0.0, dist.ppf(1e-6))
        hi = min(1.0, dist.ppf(1.0 - 1e-6))
        pdf_x = np.linspace(lo, hi, self.grid_points)
        pdf_y = dist.pdf(pdf_x)

        centroids = _lloyd_max_1d(
            pdf_x, pdf_y, self.num_centroids, self.num_iterations
        )

        self._centroids = centroids
        self._save_to_cache(centroids)
        return centroids

    def to_tensor(self, device: str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Return centroids as a PyTorch tensor.

        Args:
            device: Target device.
            dtype: Target dtype.

        Returns:
            Tensor of shape (num_centroids,).
        """
        centroids = self.generate()
        return torch.tensor(centroids, device=device, dtype=dtype)


# Module-level codebook registry to avoid regenerating
_codebook_registry: dict[str, LloydMaxCodebook] = {}


def get_codebook(
    num_bits: int, dimension: int, device: str = "cpu", dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Get or create a codebook tensor (cached globally).

    Args:
        num_bits: Quantization bits.
        dimension: Vector dimension.
        device: Target device.
        dtype: Target dtype.

    Returns:
        Centroid tensor of shape (num_centroids,).
    """
    key = f"b{num_bits}_d{dimension}"
    if key not in _codebook_registry:
        _codebook_registry[key] = LloydMaxCodebook(num_bits=num_bits, dimension=dimension)
    return _codebook_registry[key].to_tensor(device=device, dtype=dtype)
