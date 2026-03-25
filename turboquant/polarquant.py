"""PolarQuant - Stage 1 of TurboQuant.

Randomly rotates input vectors so each coordinate follows a Beta distribution,
then applies per-coordinate Lloyd-Max optimal scalar quantization.

The key insight: after random rotation in high dimensions, coordinates become
nearly independent and follow Beta((d-1)/2, (d-1)/2). This makes coordinate-wise
scalar quantization near-optimal, avoiding the complexity of full vector quantizers.
"""

from typing import Optional

import torch
import torch.nn.functional as F

from turboquant.codebook import get_codebook


def random_rotation_matrix(
    dimension: int,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Generate a random orthogonal rotation matrix via QR decomposition.

    Uses QR decomposition of a random Gaussian matrix, which gives a
    uniformly random orthogonal matrix (Haar measure on O(d)).

    Args:
        dimension: Matrix size (d x d).
        device: Target device.
        dtype: Target dtype.
        generator: Optional random generator for reproducibility.

    Returns:
        Orthogonal matrix of shape (dimension, dimension).
    """
    # QR decomposition requires float32 on CUDA; cast back afterward
    compute_dtype = torch.float32
    rand_matrix = torch.randn(
        dimension, dimension, device=device, dtype=compute_dtype, generator=generator
    )
    q, r = torch.linalg.qr(rand_matrix)
    # Ensure proper rotation (det = +1) by fixing sign ambiguity
    # Multiply columns of Q by sign of diagonal of R
    d = torch.diag(r)
    sign = torch.sign(d)
    # Handle any zero diagonal elements
    sign[sign == 0] = 1.0
    q = q * sign.unsqueeze(0)
    return q.to(dtype=dtype)


class PolarQuant:
    """PolarQuant quantizer for KV cache vectors.

    Quantizes vectors by:
    1. Separating magnitude (norm) from direction
    2. Rotating direction vector by random orthogonal matrix
    3. Quantizing each rotated coordinate independently via Lloyd-Max codebook

    Args:
        num_bits: Bits per coordinate (2, 3, or 4).
        seed: Random seed for reproducible rotation matrices.
    """

    def __init__(self, num_bits: int = 4, seed: Optional[int] = None):
        self.num_bits = num_bits
        self.num_centroids = 2**num_bits
        self.seed = seed
        self._generators: dict[str, torch.Generator] = {}

    def _get_generator(self, device: torch.device | str) -> Optional[torch.Generator]:
        if self.seed is None:
            return None
        device_str = str(device)
        if device_str not in self._generators:
            gen = torch.Generator(device=device)
            gen.manual_seed(self.seed)
            self._generators[device_str] = gen
        return self._generators[device_str]

    def create_rotation(
        self, dimension: int, device: torch.device | str = "cuda", dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Create a new rotation matrix for the given dimension."""
        return random_rotation_matrix(
            dimension, device=device, dtype=dtype, generator=self._get_generator(device)
        )

    def quantize(
        self,
        x: torch.Tensor,
        rotation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize vectors via PolarQuant.

        Args:
            x: Input tensor of shape (..., dimension).
            rotation: Orthogonal rotation matrix of shape (dimension, dimension).

        Returns:
            Tuple of:
                - indices: uint8 tensor of shape (..., dimension) with codebook indices
                - norms: float tensor of shape (..., 1) with vector norms
        """
        dim = x.shape[-1]
        original_shape = x.shape
        input_dtype = x.dtype
        # Flatten to (N, dim)
        x_flat = x.reshape(-1, dim).float()  # compute in float32

        # Separate norm from direction
        norms = torch.norm(x_flat, dim=-1, keepdim=True)  # (N, 1)
        # Clamp norms to avoid inf/nan propagation
        norms = torch.clamp(norms, min=1e-8, max=1e6)
        x_unit = x_flat / norms  # (N, dim), unit vectors

        # Ensure rotation is float32 for matmul
        rot = rotation.float()

        # Rotate: each coordinate of x_unit @ R.T will follow Beta distribution
        # The Beta distribution is on [0, 1], but unit sphere coordinates are on [-1/sqrt(d), 1/sqrt(d)]
        # After rotation, we need to map to [0, 1] for codebook lookup
        x_rotated = x_unit @ rot.T  # (N, dim)

        # Map from [-1, 1] range to [0, 1] for Beta distribution codebook
        # For high-d unit vectors, coordinates concentrate around 0 with std ~ 1/sqrt(d)
        # We scale and shift to match the Beta distribution support
        x_scaled = (x_rotated + 1.0) / 2.0  # Rough mapping to [0, 1]
        x_scaled = torch.clamp(x_scaled, 0.0, 1.0)

        # Get codebook centroids
        codebook = get_codebook(
            self.num_bits, dim, device=x.device, dtype=x.dtype
        )  # (num_centroids,)

        # Quantize: find nearest centroid for each coordinate
        # x_scaled: (N, dim), codebook: (num_centroids,)
        # distances: (N, dim, num_centroids)
        distances = (x_scaled.unsqueeze(-1) - codebook.unsqueeze(0).unsqueeze(0)).abs()
        indices = distances.argmin(dim=-1).to(torch.uint8)  # (N, dim)

        # Reshape back and restore original dtype for norms
        indices = indices.reshape(original_shape)
        norms = norms.to(input_dtype).reshape(*original_shape[:-1], 1)

        return indices, norms

    def dequantize(
        self,
        indices: torch.Tensor,
        norms: torch.Tensor,
        rotation: torch.Tensor,
    ) -> torch.Tensor:
        """Dequantize from indices back to approximate vectors.

        Args:
            indices: uint8 tensor of shape (..., dimension) with codebook indices.
            norms: float tensor of shape (..., 1) with vector norms.
            rotation: Orthogonal rotation matrix of shape (dimension, dimension).

        Returns:
            Reconstructed tensor of shape (..., dimension).
        """
        dim = indices.shape[-1]
        original_shape = indices.shape
        output_dtype = norms.dtype

        # Flatten, compute in float32
        indices_flat = indices.reshape(-1, dim).long()
        norms_flat = norms.float().reshape(-1, 1)

        # Get codebook in float32
        codebook = get_codebook(
            self.num_bits, dim, device=indices.device, dtype=torch.float32
        )

        # Lookup centroids
        x_scaled = codebook[indices_flat]  # (N, dim)

        # Unmap from [0, 1] back to [-1, 1]
        x_rotated = x_scaled * 2.0 - 1.0

        # Inverse rotate: R is orthogonal, so R^-1 = R^T
        rot = rotation.float()
        x_unit = x_rotated @ rot  # (N, dim), since R.T.T = R

        # Re-normalize to unit length (rotation preserves norm but quantization doesn't)
        x_unit_norm = torch.norm(x_unit, dim=-1, keepdim=True).clamp(min=1e-8)
        x_unit = x_unit / x_unit_norm

        # Apply original norms
        x_recon = x_unit * norms_flat

        return x_recon.to(output_dtype).reshape(original_shape)

    def quantize_kv(
        self,
        key_states: torch.Tensor,
        rotation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize key states from attention layer.

        Convenience wrapper handling the typical shape:
        (batch, num_heads, seq_len, head_dim)

        Args:
            key_states: Key tensor of shape (batch, num_heads, seq_len, head_dim).
            rotation: Rotation matrix of shape (head_dim, head_dim).

        Returns:
            Tuple of (indices, norms).
        """
        return self.quantize(key_states, rotation)

    def dequantize_kv(
        self,
        indices: torch.Tensor,
        norms: torch.Tensor,
        rotation: torch.Tensor,
    ) -> torch.Tensor:
        """Dequantize key states back to full precision.

        Args:
            indices: uint8 indices of shape (batch, num_heads, seq_len, head_dim).
            norms: Norms of shape (batch, num_heads, seq_len, 1).
            rotation: Rotation matrix of shape (head_dim, head_dim).

        Returns:
            Reconstructed key tensor.
        """
        return self.dequantize(indices, norms, rotation)
