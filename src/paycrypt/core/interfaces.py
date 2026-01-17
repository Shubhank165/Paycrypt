"""
Abstract interfaces defining core contracts for PayCrypt components.

These interfaces ensure loose coupling and enable dependency injection.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Generic, TypeVar

import torch
from pydantic import BaseModel

from paycrypt.core.models import (
    AuditLogEntry,
    DriftMetrics,
    FraudExplanation,
    ModelMetadata,
    RiskAssessment,
    Transaction,
)

T = TypeVar("T", bound=BaseModel)


class ITransactionRepository(ABC):
    """Interface for transaction data access."""

    @abstractmethod
    async def save(self, transaction: Transaction) -> None:
        """Persist a transaction."""
        pass

    @abstractmethod
    async def get_by_id(self, transaction_id: str) -> Transaction | None:
        """Retrieve a transaction by ID."""
        pass

    @abstractmethod
    async def get_batch(
        self, customer_id_hash: str, limit: int = 100
    ) -> list[Transaction]:
        """Get recent transactions for a customer."""
        pass

    @abstractmethod
    async def stream_transactions(
        self, batch_size: int = 100
    ) -> AsyncIterator[list[Transaction]]:
        """Stream transactions in batches."""
        pass


class IFraudModel(ABC):
    """Interface for fraud detection models."""

    @abstractmethod
    def predict(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Make fraud predictions.

        Args:
            features: Input feature tensor.

        Returns:
            Tuple of (predictions, confidence scores).
        """
        pass

    @abstractmethod
    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance scores."""
        pass

    @abstractmethod
    def get_state_dict(self) -> dict[str, Any]:
        """Get model state for serialization."""
        pass

    @abstractmethod
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load model state from serialization."""
        pass


class IFeatureEncoder(ABC):
    """Interface for transaction feature encoding."""

    @abstractmethod
    def encode(self, transaction: Transaction) -> torch.Tensor:
        """
        Encode a transaction into a feature tensor.

        Args:
            transaction: Transaction to encode.

        Returns:
            Feature tensor ready for model input.
        """
        pass

    @abstractmethod
    def encode_batch(self, transactions: list[Transaction]) -> torch.Tensor:
        """
        Encode multiple transactions.

        Args:
            transactions: List of transactions to encode.

        Returns:
            Batched feature tensor.
        """
        pass

    @abstractmethod
    def get_feature_names(self) -> list[str]:
        """Get ordered list of feature names."""
        pass


class IRiskEngine(ABC):
    """Interface for risk decision engine."""

    @abstractmethod
    async def assess(self, transaction: Transaction) -> RiskAssessment:
        """
        Assess transaction risk and make a decision.

        Args:
            transaction: Transaction to assess.

        Returns:
            Risk assessment with decision.
        """
        pass

    @abstractmethod
    async def assess_batch(
        self, transactions: list[Transaction]
    ) -> list[RiskAssessment]:
        """Assess multiple transactions."""
        pass


class IExplainer(ABC):
    """Interface for model explainability."""

    @abstractmethod
    async def explain(
        self, transaction: Transaction, assessment: RiskAssessment
    ) -> FraudExplanation:
        """
        Generate explanation for a risk assessment.

        Args:
            transaction: The assessed transaction.
            assessment: The risk assessment result.

        Returns:
            SHAP-based explanation with narrative.
        """
        pass

    @abstractmethod
    async def generate_narrative(
        self, explanation: FraudExplanation
    ) -> str:
        """Generate human-readable narrative from explanation."""
        pass


class IDriftDetector(ABC):
    """Interface for model drift detection."""

    @abstractmethod
    async def detect(
        self, recent_predictions: list[RiskAssessment]
    ) -> DriftMetrics:
        """
        Detect model drift from recent predictions.

        Args:
            recent_predictions: Recent risk assessments.

        Returns:
            Drift metrics including drift scores.
        """
        pass

    @abstractmethod
    def update_baseline(self, predictions: list[RiskAssessment]) -> None:
        """Update the baseline for drift detection."""
        pass


class IModelRegistry(ABC):
    """Interface for model version registry."""

    @abstractmethod
    async def register(self, metadata: ModelMetadata, model: IFraudModel) -> str:
        """
        Register a new model version.

        Args:
            metadata: Model metadata.
            model: The trained model.

        Returns:
            Model version identifier.
        """
        pass

    @abstractmethod
    async def get_active_model(self, model_type: str) -> tuple[ModelMetadata, IFraudModel]:
        """Get the currently active model for a type."""
        pass

    @abstractmethod
    async def activate(self, model_id: str) -> None:
        """Activate a specific model version."""
        pass

    @abstractmethod
    async def list_versions(self, model_type: str) -> list[ModelMetadata]:
        """List all versions of a model type."""
        pass


class IEventBus(ABC):
    """Interface for inter-agent event communication."""

    @abstractmethod
    async def publish(self, topic: str, event: BaseModel) -> None:
        """
        Publish an event to a topic.

        Args:
            topic: Event topic/channel.
            event: Event payload.
        """
        pass

    @abstractmethod
    async def subscribe(
        self, topic: str, group: str
    ) -> AsyncIterator[BaseModel]:
        """
        Subscribe to events on a topic.

        Args:
            topic: Event topic/channel.
            group: Consumer group for load balancing.

        Yields:
            Events from the topic.
        """
        pass

    @abstractmethod
    async def publish_batch(self, topic: str, events: list[BaseModel]) -> None:
        """Publish multiple events."""
        pass


class IAuditLogger(ABC):
    """Interface for compliance audit logging."""

    @abstractmethod
    async def log(self, entry: AuditLogEntry) -> None:
        """Log an audit entry."""
        pass

    @abstractmethod
    async def query(
        self,
        transaction_id: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        limit: int = 100,
    ) -> list[AuditLogEntry]:
        """Query audit logs."""
        pass


class IEncryptionProvider(ABC):
    """Interface for encryption operations."""

    @abstractmethod
    def encrypt_model_update(
        self, gradients: dict[str, torch.Tensor]
    ) -> bytes:
        """Encrypt model gradients for secure aggregation."""
        pass

    @abstractmethod
    def decrypt_model_update(self, encrypted: bytes) -> dict[str, torch.Tensor]:
        """Decrypt model gradients."""
        pass

    @abstractmethod
    def aggregate_encrypted(
        self, encrypted_updates: list[bytes]
    ) -> bytes:
        """Aggregate encrypted updates (for HE)."""
        pass


class IFederatedClient(ABC):
    """Interface for federated learning client."""

    @abstractmethod
    async def train_local(
        self, global_model: IFraudModel, round_num: int
    ) -> tuple[dict[str, torch.Tensor], int]:
        """
        Perform local training round.

        Args:
            global_model: Current global model.
            round_num: Current federated round number.

        Returns:
            Tuple of (model updates, number of samples trained on).
        """
        pass

    @abstractmethod
    async def evaluate_local(
        self, model: IFraudModel
    ) -> dict[str, float]:
        """Evaluate model on local data."""
        pass


class IFederatedServer(ABC):
    """Interface for federated learning server."""

    @abstractmethod
    async def aggregate(
        self, client_updates: list[tuple[dict[str, torch.Tensor], int]]
    ) -> dict[str, torch.Tensor]:
        """
        Aggregate client model updates.

        Args:
            client_updates: List of (updates, num_samples) from clients.

        Returns:
            Aggregated model state dict.
        """
        pass

    @abstractmethod
    async def run_round(self, round_num: int) -> ModelMetadata:
        """Run a federated learning round."""
        pass

    @abstractmethod
    async def start_training(self, num_rounds: int) -> None:
        """Start federated training loop."""
        pass


class IGenerativeModel(ABC):
    """Interface for fraud pattern generation."""

    @abstractmethod
    def generate(
        self, num_samples: int, condition: dict[str, Any] | None = None
    ) -> list[Transaction]:
        """
        Generate synthetic fraud transactions.

        Args:
            num_samples: Number of samples to generate.
            condition: Optional conditioning parameters.

        Returns:
            List of synthetic transactions.
        """
        pass

    @abstractmethod
    def get_latent_embeddings(
        self, transactions: list[Transaction]
    ) -> torch.Tensor:
        """Extract latent fraud pattern embeddings."""
        pass

    @abstractmethod
    def train_step(
        self, real_samples: list[Transaction]
    ) -> dict[str, float]:
        """Perform one training step."""
        pass
