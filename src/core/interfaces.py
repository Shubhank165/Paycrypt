"""
Core Interfaces and Protocols

This module defines the abstract interfaces and protocols that all
implementations must adhere to. Following SOLID principles for
extensibility and testability.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Callable, Generic, Optional, Protocol, TypeVar

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.core.types import (
    AuditLog,
    Explanation,
    ModelUpdate,
    RiskScore,
    Transaction,
)

# Type variables for generic interfaces
T = TypeVar("T")
ModelT = TypeVar("ModelT", bound=nn.Module)


class FeatureEncoder(ABC):
    """
    Abstract base class for encoding raw transactions into feature vectors.
    
    Implementations must handle feature engineering, normalization,
    and encoding while ensuring no PII leakage.
    """
    
    @abstractmethod
    def encode(self, transaction: Transaction) -> torch.Tensor:
        """
        Encode a single transaction into a feature tensor.
        
        Args:
            transaction: The transaction to encode.
            
        Returns:
            A tensor of encoded features.
        """
        pass
    
    @abstractmethod
    def encode_batch(self, transactions: list[Transaction]) -> torch.Tensor:
        """
        Encode a batch of transactions.
        
        Args:
            transactions: List of transactions to encode.
            
        Returns:
            A batched tensor of encoded features.
        """
        pass
    
    @abstractmethod
    def get_feature_names(self) -> list[str]:
        """Return the names of all encoded features."""
        pass
    
    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """Return the dimensionality of encoded features."""
        pass


class FraudModel(ABC, Generic[ModelT]):
    """
    Abstract base class for fraud detection models.
    
    Supports both training and inference modes, with hooks
    for federated learning integration.
    """
    
    @abstractmethod
    def predict(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Make fraud predictions.
        
        Args:
            features: Encoded feature tensor.
            
        Returns:
            Tuple of (fraud_probabilities, confidence_scores).
        """
        pass
    
    @abstractmethod
    def train_step(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, float]:
        """
        Perform a single training step.
        
        Args:
            features: Encoded feature tensor.
            labels: Ground truth labels (0=legit, 1=fraud).
            
        Returns:
            Dictionary of training metrics (loss, accuracy, etc.).
        """
        pass
    
    @abstractmethod
    def get_weights(self) -> list[torch.Tensor]:
        """Get model weights for federated aggregation."""
        pass
    
    @abstractmethod
    def set_weights(self, weights: list[torch.Tensor]) -> None:
        """Set model weights from federated aggregation."""
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save model to disk."""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load model from disk."""
        pass
    
    @property
    @abstractmethod
    def model(self) -> ModelT:
        """Return the underlying PyTorch model."""
        pass
    
    @property
    @abstractmethod
    def version(self) -> str:
        """Return the model version identifier."""
        pass


class AggregationStrategy(ABC):
    """
    Abstract base class for federated learning aggregation strategies.
    
    Implementations include FedAvg, FedProx, and custom strategies.
    """
    
    @abstractmethod
    def aggregate(
        self,
        updates: list[ModelUpdate],
        global_weights: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """
        Aggregate model updates from multiple institutions.
        
        Args:
            updates: List of model updates from institutions.
            global_weights: Current global model weights.
            
        Returns:
            New aggregated global model weights.
        """
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the strategy name."""
        pass


class EncryptionProvider(ABC):
    """
    Abstract base class for encryption providers.
    
    Supports both secure aggregation and optional
    homomorphic encryption for enhanced privacy.
    """
    
    @abstractmethod
    def encrypt_weights(
        self,
        weights: list[torch.Tensor],
    ) -> bytes:
        """
        Encrypt model weights for transmission.
        
        Args:
            weights: Model weights to encrypt.
            
        Returns:
            Encrypted bytes.
        """
        pass
    
    @abstractmethod
    def decrypt_weights(
        self,
        encrypted: bytes,
    ) -> list[torch.Tensor]:
        """
        Decrypt model weights.
        
        Args:
            encrypted: Encrypted weight bytes.
            
        Returns:
            Decrypted model weights.
        """
        pass
    
    @abstractmethod
    def aggregate_encrypted(
        self,
        encrypted_updates: list[bytes],
        sample_counts: list[int],
    ) -> bytes:
        """
        Aggregate encrypted updates (for homomorphic encryption).
        
        Args:
            encrypted_updates: List of encrypted model updates.
            sample_counts: Number of samples per update.
            
        Returns:
            Encrypted aggregated result.
        """
        pass
    
    @property
    @abstractmethod
    def supports_homomorphic(self) -> bool:
        """Return True if homomorphic operations are supported."""
        pass


class ExplanationProvider(ABC):
    """
    Abstract base class for generating model explanations.
    
    Implementations must produce GDPR and PCI-DSS compliant
    explanations that can be presented to regulators.
    """
    
    @abstractmethod
    def explain(
        self,
        model: FraudModel,
        transaction: Transaction,
        prediction: RiskScore,
    ) -> Explanation:
        """
        Generate an explanation for a fraud prediction.
        
        Args:
            model: The fraud detection model.
            transaction: The scored transaction.
            prediction: The risk score produced.
            
        Returns:
            An Explanation object with SHAP values and narrative.
        """
        pass
    
    @abstractmethod
    def generate_narrative(
        self,
        explanation: Explanation,
        audience: str,  # regulator, analyst, customer
    ) -> str:
        """
        Generate a human-readable narrative from the explanation.
        
        Args:
            explanation: The SHAP-based explanation.
            audience: Target audience for the narrative.
            
        Returns:
            Human-readable explanation text.
        """
        pass


class EventPublisher(ABC):
    """
    Abstract base class for publishing events to the event bus.
    """
    
    @abstractmethod
    async def publish(
        self,
        topic: str,
        event: dict[str, Any],
    ) -> None:
        """
        Publish an event to a topic.
        
        Args:
            topic: The topic/channel to publish to.
            event: The event payload.
        """
        pass
    
    @abstractmethod
    async def publish_batch(
        self,
        topic: str,
        events: list[dict[str, Any]],
    ) -> None:
        """
        Publish multiple events to a topic.
        
        Args:
            topic: The topic/channel to publish to.
            events: List of event payloads.
        """
        pass


class EventSubscriber(ABC):
    """
    Abstract base class for subscribing to events from the event bus.
    """
    
    @abstractmethod
    async def subscribe(
        self,
        topics: list[str],
        handler: Callable[[dict[str, Any]], None],
    ) -> None:
        """
        Subscribe to topics with a handler function.
        
        Args:
            topics: List of topics to subscribe to.
            handler: Callback function for received events.
        """
        pass
    
    @abstractmethod
    async def stream(
        self,
        topics: list[str],
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream events from topics as an async iterator.
        
        Args:
            topics: List of topics to stream from.
            
        Yields:
            Event payloads.
        """
        pass
    
    @abstractmethod
    async def unsubscribe(self, topics: list[str]) -> None:
        """
        Unsubscribe from topics.
        
        Args:
            topics: List of topics to unsubscribe from.
        """
        pass


class ModelRegistry(ABC):
    """
    Abstract base class for the federated model registry.
    
    Handles versioning, storage, and retrieval of global models.
    """
    
    @abstractmethod
    async def register_model(
        self,
        model: FraudModel,
        metrics: dict[str, float],
        metadata: dict[str, Any],
    ) -> str:
        """
        Register a new model version.
        
        Args:
            model: The trained model to register.
            metrics: Training/validation metrics.
            metadata: Additional metadata.
            
        Returns:
            The version identifier for the registered model.
        """
        pass
    
    @abstractmethod
    async def get_model(
        self,
        version: Optional[str] = None,
    ) -> FraudModel:
        """
        Retrieve a model by version.
        
        Args:
            version: The version to retrieve. None for latest.
            
        Returns:
            The requested model.
        """
        pass
    
    @abstractmethod
    async def get_latest_version(self) -> str:
        """Get the latest model version identifier."""
        pass
    
    @abstractmethod
    async def list_versions(
        self,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """List available model versions with metadata."""
        pass
    
    @abstractmethod
    async def promote_model(
        self,
        version: str,
        stage: str,  # staging, production
    ) -> None:
        """Promote a model version to a stage."""
        pass


class AuditLogger(ABC):
    """
    Abstract base class for audit logging.
    
    All logs must be immutable and tamper-evident for compliance.
    """
    
    @abstractmethod
    async def log(self, entry: AuditLog) -> str:
        """
        Record an audit log entry.
        
        Args:
            entry: The audit log entry to record.
            
        Returns:
            The log entry ID.
        """
        pass
    
    @abstractmethod
    async def query(
        self,
        filters: dict[str, Any],
        limit: int = 100,
    ) -> list[AuditLog]:
        """
        Query audit logs with filters.
        
        Args:
            filters: Query filters (entity_id, time range, etc.).
            limit: Maximum results to return.
            
        Returns:
            Matching audit log entries.
        """
        pass
    
    @abstractmethod
    async def verify_integrity(
        self,
        log_id: str,
    ) -> bool:
        """
        Verify the integrity of an audit log entry.
        
        Args:
            log_id: The log entry ID to verify.
            
        Returns:
            True if integrity is verified, False otherwise.
        """
        pass


class DriftDetector(ABC):
    """
    Abstract base class for detecting model and data drift.
    """
    
    @abstractmethod
    def detect_feature_drift(
        self,
        reference_data: torch.Tensor,
        current_data: torch.Tensor,
    ) -> dict[str, float]:
        """
        Detect drift in feature distributions.
        
        Args:
            reference_data: Historical/training data.
            current_data: Current production data.
            
        Returns:
            Drift scores per feature.
        """
        pass
    
    @abstractmethod
    def detect_prediction_drift(
        self,
        reference_predictions: torch.Tensor,
        current_predictions: torch.Tensor,
    ) -> float:
        """
        Detect drift in model predictions.
        
        Args:
            reference_predictions: Historical predictions.
            current_predictions: Current predictions.
            
        Returns:
            Prediction drift score.
        """
        pass
    
    @abstractmethod
    def should_retrain(
        self,
        drift_scores: dict[str, float],
    ) -> bool:
        """
        Determine if retraining is recommended.
        
        Args:
            drift_scores: Feature and prediction drift scores.
            
        Returns:
            True if retraining is recommended.
        """
        pass


# Protocol for type checking agent message handlers
class AgentMessageHandler(Protocol):
    """Protocol for handling agent messages."""
    
    async def handle(self, message: dict[str, Any]) -> dict[str, Any]:
        """Handle an incoming message and return response."""
        ...
