"""
PayCrypt Federated Learning Package

Cross-silo federated learning components for privacy-preserving
model training across multiple financial institutions.
"""

from src.federated.server import FederatedServer
from src.federated.client import FederatedClient
from src.federated.aggregation import (
    FedAvgStrategy,
    FedProxStrategy,
    SecureAggregator,
)
from src.federated.encryption import (
    EncryptionManager,
    SecureAggregationProtocol,
)
from src.federated.registry import ModelRegistry

__all__ = [
    "FederatedServer",
    "FederatedClient",
    "FedAvgStrategy",
    "FedProxStrategy",
    "SecureAggregator",
    "EncryptionManager",
    "SecureAggregationProtocol",
    "ModelRegistry",
]
