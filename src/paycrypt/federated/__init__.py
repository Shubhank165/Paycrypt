"""Federated learning module."""

from paycrypt.federated.client import FederatedLearningClient
from paycrypt.federated.server import FederatedLearningServer
from paycrypt.federated.aggregation import SecureAggregator, FedAvgAggregator
from paycrypt.federated.encryption import HomomorphicEncryption, SecureAggregationProtocol

__all__ = [
    "FederatedLearningClient",
    "FederatedLearningServer",
    "SecureAggregator",
    "FedAvgAggregator",
    "HomomorphicEncryption",
    "SecureAggregationProtocol",
]
