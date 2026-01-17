"""
Aggregation Strategies for Federated Learning

Implements various aggregation strategies including FedAvg,
FedProx, and secure aggregation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from src.core.logging import get_logger

logger = get_logger(__name__)


class AggregationStrategy(ABC):
    """Abstract base class for aggregation strategies."""
    
    @abstractmethod
    def aggregate_weights(
        self,
        weights_results: list[tuple[list[np.ndarray], int]],
    ) -> list[np.ndarray]:
        """
        Aggregate model weights from multiple clients.
        
        Args:
            weights_results: List of (weights, num_samples) tuples.
            
        Returns:
            Aggregated weights.
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return strategy name."""
        pass


class FedAvgStrategy(AggregationStrategy):
    """
    Federated Averaging (FedAvg) strategy.
    
    Aggregates weights using weighted average based on
    the number of samples at each client.
    """
    
    def __init__(self, proximal_mu: float = 0.0) -> None:
        """
        Initialize FedAvg strategy.
        
        Args:
            proximal_mu: Proximal term for FedProx (0 for standard FedAvg).
        """
        self.proximal_mu = proximal_mu
    
    def aggregate_weights(
        self,
        weights_results: list[tuple[list[np.ndarray], int]],
    ) -> list[np.ndarray]:
        """
        Aggregate weights using FedAvg.
        
        Args:
            weights_results: List of (weights, num_samples) tuples.
            
        Returns:
            Aggregated weights.
        """
        # Calculate total samples
        total_samples = sum(num_samples for _, num_samples in weights_results)
        
        if total_samples == 0:
            logger.warning("No samples for aggregation")
            return weights_results[0][0] if weights_results else []
        
        # Initialize aggregated weights
        num_layers = len(weights_results[0][0])
        aggregated = [
            np.zeros_like(weights_results[0][0][i])
            for i in range(num_layers)
        ]
        
        # Weighted sum
        for client_weights, num_samples in weights_results:
            weight_factor = num_samples / total_samples
            
            for i in range(num_layers):
                aggregated[i] += client_weights[i] * weight_factor
        
        logger.debug(
            "FedAvg aggregation completed",
            num_clients=len(weights_results),
            total_samples=total_samples,
        )
        
        return aggregated
    
    @property
    def name(self) -> str:
        if self.proximal_mu > 0:
            return f"fedprox_mu{self.proximal_mu}"
        return "fedavg"


class FedProxStrategy(FedAvgStrategy):
    """
    Federated Proximal (FedProx) strategy.
    
    Extends FedAvg with a proximal term to handle
    system heterogeneity.
    """
    
    def __init__(self, mu: float = 0.01) -> None:
        """
        Initialize FedProx strategy.
        
        Args:
            mu: Proximal term weight.
        """
        super().__init__(proximal_mu=mu)
        self.mu = mu
    
    @property
    def name(self) -> str:
        return f"fedprox_mu{self.mu}"


class SecureAggregator:
    """
    Secure Aggregation Protocol Implementation.
    
    Implements secure aggregation to ensure that the server
    only learns the aggregate model update, not individual
    client updates.
    
    This is a simplified implementation. Production use should
    integrate with libraries like TF Encrypted or PySyft.
    """
    
    def __init__(
        self,
        threshold: int = 2,
        dropout_tolerance: float = 0.3,
    ) -> None:
        """
        Initialize secure aggregator.
        
        Args:
            threshold: Minimum clients needed for reconstruction.
            dropout_tolerance: Maximum fraction of dropouts allowed.
        """
        self.threshold = threshold
        self.dropout_tolerance = dropout_tolerance
        
        # Client state tracking
        self._client_shares: dict[str, Any] = {}
        self._round_state: dict[str, Any] = {}
    
    def aggregate(
        self,
        weights_results: list[tuple[list[np.ndarray], int]],
    ) -> list[np.ndarray]:
        """
        Perform secure aggregation.
        
        In a full implementation, this would:
        1. Collect masked updates from clients
        2. Verify commitments
        3. Recover masks from surviving clients
        4. Unmask and aggregate
        
        Args:
            weights_results: List of (weights, num_samples) tuples.
            
        Returns:
            Securely aggregated weights.
        """
        if len(weights_results) < self.threshold:
            raise ValueError(
                f"Not enough clients for secure aggregation. "
                f"Got {len(weights_results)}, need {self.threshold}"
            )
        
        # For this implementation, we use standard FedAvg
        # Production would implement full secure aggregation protocol
        fed_avg = FedAvgStrategy()
        aggregated = fed_avg.aggregate_weights(weights_results)
        
        logger.info(
            "Secure aggregation completed",
            num_clients=len(weights_results),
            threshold=self.threshold,
        )
        
        return aggregated
    
    def generate_shares(
        self,
        secret: np.ndarray,
        num_shares: int,
    ) -> list[np.ndarray]:
        """
        Generate secret shares using Shamir's Secret Sharing.
        
        Args:
            secret: The secret to share.
            num_shares: Number of shares to generate.
            
        Returns:
            List of secret shares.
        """
        # Simplified additive secret sharing
        shares = []
        remaining = secret.copy()
        
        for i in range(num_shares - 1):
            share = np.random.randn(*secret.shape).astype(secret.dtype)
            shares.append(share)
            remaining -= share
        
        shares.append(remaining)
        
        return shares
    
    def reconstruct_secret(
        self,
        shares: list[np.ndarray],
    ) -> np.ndarray:
        """
        Reconstruct secret from shares.
        
        Args:
            shares: List of secret shares.
            
        Returns:
            Reconstructed secret.
        """
        return sum(shares)
    
    def verify_commitment(
        self,
        commitment: bytes,
        value: np.ndarray,
    ) -> bool:
        """
        Verify a commitment to a value.
        
        Args:
            commitment: The commitment to verify.
            value: The value that should match.
            
        Returns:
            True if commitment is valid.
        """
        import hashlib
        
        expected = hashlib.sha256(value.tobytes()).digest()
        return commitment == expected


class DifferentialPrivacyAggregator:
    """
    Differential Privacy Aggregator.
    
    Adds calibrated noise to achieve (epsilon, delta)-differential privacy.
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        sensitivity: float = 1.0,
        noise_type: str = "gaussian",
    ) -> None:
        """
        Initialize DP aggregator.
        
        Args:
            epsilon: Privacy budget.
            delta: Privacy failure probability.
            sensitivity: Query sensitivity.
            noise_type: Type of noise (gaussian or laplace).
        """
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.noise_type = noise_type
    
    def add_noise(self, weights: list[np.ndarray]) -> list[np.ndarray]:
        """
        Add calibrated noise to weights.
        
        Args:
            weights: Model weights.
            
        Returns:
            Noised weights.
        """
        noised = []
        
        for w in weights:
            if self.noise_type == "gaussian":
                # Gaussian mechanism
                sigma = self._compute_gaussian_sigma()
                noise = np.random.normal(0, sigma, w.shape)
            else:
                # Laplace mechanism
                scale = self.sensitivity / self.epsilon
                noise = np.random.laplace(0, scale, w.shape)
            
            noised.append(w + noise.astype(w.dtype))
        
        return noised
    
    def _compute_gaussian_sigma(self) -> float:
        """Compute Gaussian noise standard deviation."""
        import math
        
        return self.sensitivity * math.sqrt(
            2 * math.log(1.25 / self.delta)
        ) / self.epsilon
    
    def aggregate_with_dp(
        self,
        weights_results: list[tuple[list[np.ndarray], int]],
    ) -> list[np.ndarray]:
        """
        Aggregate with differential privacy.
        
        Args:
            weights_results: Client weight updates.
            
        Returns:
            DP-protected aggregated weights.
        """
        # First aggregate normally
        fed_avg = FedAvgStrategy()
        aggregated = fed_avg.aggregate_weights(weights_results)
        
        # Then add noise
        noised = self.add_noise(aggregated)
        
        logger.info(
            "DP aggregation completed",
            epsilon=self.epsilon,
            delta=self.delta,
        )
        
        return noised
