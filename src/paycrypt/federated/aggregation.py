"""
Secure Aggregation Implementations.

Provides secure aggregation methods for federated learning,
ensuring model updates are protected during aggregation.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


class BaseAggregator(ABC):
    """Base class for model aggregators."""

    @abstractmethod
    def aggregate(
        self,
        results: list[tuple[list[NDArray[Any]], int]],
    ) -> list[NDArray[Any]]:
        """
        Aggregate model updates from multiple clients.

        Args:
            results: List of (weights, num_samples) from clients.

        Returns:
            Aggregated weights.
        """
        pass


class FedAvgAggregator(BaseAggregator):
    """
    Standard Federated Averaging aggregator.

    Performs weighted average of client updates based on sample counts.
    """

    def aggregate(
        self,
        results: list[tuple[list[NDArray[Any]], int]],
    ) -> list[NDArray[Any]]:
        """
        Aggregate using FedAvg algorithm.

        Args:
            results: List of (weights, num_samples) from clients.

        Returns:
            Aggregated weights as weighted average.
        """
        if not results:
            raise ValueError("No results to aggregate")

        # Calculate total samples
        total_samples = sum(num_samples for _, num_samples in results)

        if total_samples == 0:
            raise ValueError("Total samples is zero")

        # Initialize aggregated weights with zeros
        num_layers = len(results[0][0])
        aggregated: list[NDArray[Any]] = [
            np.zeros_like(results[0][0][i]) for i in range(num_layers)
        ]

        # Weighted sum
        for weights, num_samples in results:
            weight_factor = num_samples / total_samples
            for i, layer_weights in enumerate(weights):
                aggregated[i] += layer_weights * weight_factor

        logger.info(
            "fedavg_aggregation_completed",
            num_clients=len(results),
            total_samples=total_samples,
        )

        return aggregated


class SecureAggregator(BaseAggregator):
    """
    Secure Aggregation implementation.

    Uses secret sharing to aggregate model updates without
    revealing individual client contributions.
    """

    def __init__(
        self,
        threshold: int = 2,
        modulus: int = 2**32,
    ) -> None:
        """
        Initialize secure aggregator.

        Args:
            threshold: Minimum clients needed for reconstruction.
            modulus: Modulus for secret sharing arithmetic.
        """
        self.threshold = threshold
        self.modulus = modulus
        self._rng = np.random.default_rng()

    def _generate_shares(
        self,
        secret: NDArray[Any],
        num_shares: int,
    ) -> list[NDArray[Any]]:
        """Generate additive secret shares."""
        shares = []
        remaining = secret.copy().astype(np.int64) % self.modulus

        for _ in range(num_shares - 1):
            share = self._rng.integers(
                0, self.modulus,
                size=secret.shape,
                dtype=np.int64,
            )
            shares.append(share)
            remaining = (remaining - share) % self.modulus

        shares.append(remaining)
        return shares

    def _reconstruct(self, shares: list[NDArray[Any]]) -> NDArray[Any]:
        """Reconstruct secret from shares."""
        result = np.zeros_like(shares[0], dtype=np.int64)
        for share in shares:
            result = (result + share) % self.modulus
        return result

    def _quantize(
        self,
        weights: NDArray[Any],
        scale: float = 1e6,
    ) -> NDArray[Any]:
        """Quantize floating point weights to integers."""
        return (weights * scale).astype(np.int64)

    def _dequantize(
        self,
        quantized: NDArray[Any],
        scale: float = 1e6,
    ) -> NDArray[Any]:
        """Dequantize integers back to floating point."""
        return quantized.astype(np.float64) / scale

    def aggregate(
        self,
        results: list[tuple[list[NDArray[Any]], int]],
    ) -> list[NDArray[Any]]:
        """
        Aggregate using secure aggregation.

        In a real implementation, clients would:
        1. Generate pairwise masks with other clients
        2. Add/subtract masks to their updates
        3. Server aggregates masked updates
        4. Masks cancel out in the sum

        This implementation simulates the secure aggregation
        protocol for demonstration purposes.

        Args:
            results: List of (weights, num_samples) from clients.

        Returns:
            Securely aggregated weights.
        """
        if len(results) < self.threshold:
            raise ValueError(
                f"Need at least {self.threshold} clients, got {len(results)}"
            )

        # For production, use a proper secure aggregation library
        # This is a simplified simulation

        total_samples = sum(num_samples for _, num_samples in results)
        num_layers = len(results[0][0])

        # Quantize and aggregate
        aggregated: list[NDArray[Any]] = []

        for layer_idx in range(num_layers):
            # Collect all layer weights
            layer_contributions = []
            for weights, num_samples in results:
                # Quantize for integer arithmetic
                quantized = self._quantize(weights[layer_idx])
                weighted = quantized * num_samples
                layer_contributions.append(weighted)

            # Sum contributions (masks would cancel here in real protocol)
            total = np.sum(layer_contributions, axis=0)
            
            # Dequantize and normalize
            aggregated_layer = self._dequantize(total) / total_samples
            aggregated.append(aggregated_layer)

        logger.info(
            "secure_aggregation_completed",
            num_clients=len(results),
            total_samples=total_samples,
        )

        return aggregated


class WeightedSecureAggregator(SecureAggregator):
    """
    Weighted secure aggregation with quality-based weighting.

    Weights client contributions based on data quality metrics.
    """

    def __init__(
        self,
        threshold: int = 2,
        modulus: int = 2**32,
        quality_weights: dict[str, float] | None = None,
    ) -> None:
        """
        Initialize weighted secure aggregator.

        Args:
            threshold: Minimum clients for reconstruction.
            modulus: Modulus for arithmetic.
            quality_weights: Optional quality weights per client ID.
        """
        super().__init__(threshold, modulus)
        self.quality_weights = quality_weights or {}

    def set_quality_weights(self, weights: dict[str, float]) -> None:
        """Set quality weights for clients."""
        self.quality_weights = weights

    def aggregate_with_ids(
        self,
        results: list[tuple[str, list[NDArray[Any]], int]],
    ) -> list[NDArray[Any]]:
        """
        Aggregate with client IDs for quality weighting.

        Args:
            results: List of (client_id, weights, num_samples).

        Returns:
            Aggregated weights with quality weighting.
        """
        # Apply quality weights
        weighted_results = []
        for client_id, weights, num_samples in results:
            quality = self.quality_weights.get(client_id, 1.0)
            effective_samples = int(num_samples * quality)
            weighted_results.append((weights, effective_samples))

        return self.aggregate(weighted_results)


class ByzantineRobustAggregator(BaseAggregator):
    """
    Byzantine-robust aggregation.

    Robust to malicious clients by using coordinate-wise median.
    """

    def __init__(self, trim_ratio: float = 0.1) -> None:
        """
        Initialize Byzantine-robust aggregator.

        Args:
            trim_ratio: Ratio of extreme values to trim.
        """
        self.trim_ratio = trim_ratio

    def aggregate(
        self,
        results: list[tuple[list[NDArray[Any]], int]],
    ) -> list[NDArray[Any]]:
        """
        Aggregate using trimmed mean for Byzantine robustness.

        Args:
            results: List of (weights, num_samples) from clients.

        Returns:
            Robustly aggregated weights.
        """
        if not results:
            raise ValueError("No results to aggregate")

        num_clients = len(results)
        trim_count = int(num_clients * self.trim_ratio)
        num_layers = len(results[0][0])

        aggregated: list[NDArray[Any]] = []

        for layer_idx in range(num_layers):
            # Stack all weights for this layer
            all_weights = np.stack([
                weights[layer_idx] for weights, _ in results
            ])

            if trim_count > 0 and num_clients > 2 * trim_count:
                # Sort along client axis and trim extremes
                sorted_weights = np.sort(all_weights, axis=0)
                trimmed = sorted_weights[trim_count:-trim_count]
                layer_aggregated = np.mean(trimmed, axis=0)
            else:
                # Not enough clients to trim, use median
                layer_aggregated = np.median(all_weights, axis=0)

            aggregated.append(layer_aggregated)

        logger.info(
            "byzantine_robust_aggregation_completed",
            num_clients=num_clients,
            trim_count=trim_count,
        )

        return aggregated
