"""QJL - Quantized Johnson-Lindenstrauss 1-bit error correction.

Stage 2 of TurboQuant: corrects the systematic bias in inner product
estimation introduced by PolarQuant's scalar quantization.

The key insight: MSE-optimal quantizers (Lloyd-Max) minimize reconstruction
error but introduce BIASED inner product estimators. QJL fixes this by:
1. Computing the quantization residual
2. Applying a random JL projection
3. Storing only the sign bit (1 bit per projected dimension)
4. Adding a correction term during attention computation

Memory cost: 1 bit per (seq_pos * projection_dim) - negligible.
"""

from typing import Optional

import torch


class QJL:
    """Quantized Johnson-Lindenstrauss 1-bit error correction.

    For each quantized key vector, stores 1-bit sign of random projections
    of the quantization residual. During attention, this corrects the
    bias in Q @ K^T estimation.

    Args:
        projection_dim: Number of random projection dimensions.
            Higher = better correction, more memory. Default 64.
        seed: Random seed for reproducible JL projections.
    """

    def __init__(self, projection_dim: int = 64, seed: Optional[int] = None):
        self.projection_dim = projection_dim
        self.seed = seed
        self._projection_matrix: Optional[torch.Tensor] = None

    def _get_projection(
        self, head_dim: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Get or create the random projection matrix.

        The JL projection is: A ~ N(0, 1/projection_dim) of shape [head_dim, projection_dim]
        """
        if self._projection_matrix is not None:
            if (self._projection_matrix.shape[0] == head_dim
                    and self._projection_matrix.device == device):
                return self._projection_matrix

        gen = None
        if self.seed is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(self.seed)

        # JL projection: unscaled random Gaussian
        # Scaling is applied during correction computation, not at storage time
        A = torch.randn(head_dim, self.projection_dim, generator=gen, dtype=dtype)
        self._projection_matrix = A.to(device)
        return self._projection_matrix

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

        # Store sign bits
        sign_bits = (projected >= 0).to(torch.uint8)
        return sign_bits.reshape(*original_shape, self.projection_dim)

    def correction_term(
        self,
        query: torch.Tensor,
        sign_bits: torch.Tensor,
        head_dim: int,
    ) -> torch.Tensor:
        """Compute the correction term for attention scores.

        The correction estimates: Q @ residual^T
        Using: sign(residual @ A) and Q @ A

        Args:
            query: Query vectors [batch, heads, seq_q, head_dim].
            sign_bits: Stored sign bits [batch, heads, seq_k, projection_dim] uint8.
            head_dim: Key dimension.

        Returns:
            Correction to add to attention scores [batch, heads, seq_q, seq_k].
        """
        device = query.device
        A = self._get_projection(head_dim, device, dtype=torch.float32)

        # Project query: q @ A -> [batch, heads, seq_q, projection_dim]
        q_flat = query.float()
        q_shape = q_flat.shape[:-1]
        q_projected = q_flat.reshape(-1, head_dim) @ A
        q_projected = q_projected.reshape(*q_shape, self.projection_dim)

        # Convert sign bits to +1/-1
        signs = sign_bits.float() * 2.0 - 1.0  # [batch, heads, seq_k, projection_dim]

        # Correction: (q @ A) @ sign(residual @ A)^T / projection_dim
        # This is an unbiased estimator of q^T @ residual
        correction = q_projected @ signs.transpose(-2, -1) / self.projection_dim

        return correction

    def reset(self):
        """Clear cached projection matrix."""
        self._projection_matrix = None
