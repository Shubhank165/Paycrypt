"""
PayCrypt Core Package

Core interfaces, protocols, and utilities for the privacy-preserving
fraud detection platform.
"""

from src.core.interfaces import (
    FraudModel,
    FeatureEncoder,
    AggregationStrategy,
    EncryptionProvider,
    ExplanationProvider,
    EventPublisher,
    EventSubscriber,
)
from src.core.types import (
    Transaction,
    RiskScore,
    ModelUpdate,
    Explanation,
    AuditLog,
)
from src.core.config import Settings, get_settings

__all__ = [
    "FraudModel",
    "FeatureEncoder",
    "AggregationStrategy",
    "EncryptionProvider",
    "ExplanationProvider",
    "EventPublisher",
    "EventSubscriber",
    "Transaction",
    "RiskScore",
    "ModelUpdate",
    "Explanation",
    "AuditLog",
    "Settings",
    "get_settings",
]
