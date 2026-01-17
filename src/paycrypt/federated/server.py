"""
Federated Learning Server Implementation.

Orchestrates cross-silo federated learning across multiple financial institutions.
Implements secure aggregation and model versioning.
"""
from __future__ import annotations
import asyncio
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import flwr as fl
from flwr.common import (
    EvaluateRes,
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

import torch
import numpy as np

from paycrypt.core.config import settings
from paycrypt.core.interfaces import IEventBus, IFederatedServer, IFraudModel, IModelRegistry
from paycrypt.core.logging import get_logger
from paycrypt.core.models import ModelMetadata
from paycrypt.core.events import (
    FederatedRoundCompletedEvent,
    FederatedRoundStartedEvent,
)
from paycrypt.federated.aggregation import SecureAggregator

logger = get_logger(__name__)


class PayCryptStrategy(FedAvg):
    """
    Custom Flower strategy for PayCrypt federated learning.

    Extends FedAvg with:
    - Secure aggregation support
    - Model versioning
    - Event publishing for monitoring
    - Custom metrics aggregation
    """

    def __init__(
        self,
        model_registry: IModelRegistry,
        event_bus: IEventBus,
        secure_aggregator: SecureAggregator | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the strategy.

        Args:
            model_registry: Registry for storing model versions.
            event_bus: Event bus for publishing events.
            secure_aggregator: Optional secure aggregation handler.
            **kwargs: Additional FedAvg arguments.
        """
        super().__init__(**kwargs)
        self.model_registry = model_registry
        self.event_bus = event_bus
        self.secure_aggregator = secure_aggregator
        self.current_round = 0
        self.participating_clients: list[str] = []
        self._loop = asyncio.new_event_loop()

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: fl.server.ClientManager,
    ) -> list[tuple[ClientProxy, fl.common.FitIns]]:
        """Configure the next round of training."""
        self.current_round = server_round
        self.participating_clients = []

        # Publish round started event
        event = FederatedRoundStartedEvent(
            source="federated_server",
            round_number=server_round,
            participating_clients=[],
        )
        self._loop.run_until_complete(
            self.event_bus.publish("federated.events", event)
        )

        logger.info(
            "configuring_fit_round",
            round=server_round,
            available_clients=client_manager.num_available(),
        )

        return super().configure_fit(server_round, parameters, client_manager)

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        """
        Aggregate training results from clients.

        Uses secure aggregation if enabled.
        """
        if not results:
            logger.warning("no_results_to_aggregate", round=server_round)
            return None, {}

        # Track participating clients
        self.participating_clients = [
            client.cid for client, _ in results
        ]

        logger.info(
            "aggregating_fit_results",
            round=server_round,
            num_results=len(results),
            num_failures=len(failures),
        )

        if self.secure_aggregator and settings.federated_learning.enable_secure_aggregation:
            # Use secure aggregation
            aggregated = self._secure_aggregate(results)
            metrics: dict[str, Scalar] = {
                "num_clients": len(results),
                "secure_aggregation": True,
            }
            return aggregated, metrics
        else:
            # Use standard FedAvg aggregation
            return super().aggregate_fit(server_round, results, failures)

    def _secure_aggregate(
        self,
        results: list[tuple[ClientProxy, FitRes]],
    ) -> Parameters:
        """Perform secure aggregation of client updates."""
        # Extract weights and sample counts
        weights_results = [
            (parameters_to_ndarrays(fit_res.parameters), fit_res.num_examples)
            for _, fit_res in results
        ]

        # Use secure aggregator
        aggregated_weights = self.secure_aggregator.aggregate(weights_results)

        return ndarrays_to_parameters(aggregated_weights)

    def aggregate_evaluate(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, EvaluateRes]],
        failures: list[tuple[ClientProxy, EvaluateRes] | BaseException],
    ) -> tuple[float | None, dict[str, Scalar]]:
        """Aggregate evaluation results from clients."""
        if not results:
            return None, {}

        # Weighted average of losses
        total_examples = sum(r.num_examples for _, r in results)
        weighted_loss = sum(
            r.loss * r.num_examples for _, r in results
        ) / total_examples

        # Aggregate metrics
        aggregated_metrics: dict[str, Scalar] = {
            "num_clients_evaluated": len(results),
        }

        # Average all numeric metrics
        metric_sums: dict[str, float] = {}
        for _, r in results:
            if r.metrics:
                for key, value in r.metrics.items():
                    if isinstance(value, (int, float)):
                        metric_sums[key] = metric_sums.get(key, 0.0) + float(value)

        for key, total in metric_sums.items():
            aggregated_metrics[f"avg_{key}"] = total / len(results)

        # Publish round completed event
        event = FederatedRoundCompletedEvent(
            source="federated_server",
            round_number=server_round,
            participating_clients=self.participating_clients,
            aggregated_metrics={k: float(v) for k, v in aggregated_metrics.items()},
            new_model_version=f"v{server_round}",
        )
        self._loop.run_until_complete(
            self.event_bus.publish("federated.events", event)
        )

        logger.info(
            "round_completed",
            round=server_round,
            loss=weighted_loss,
            metrics=aggregated_metrics,
        )

        return weighted_loss, aggregated_metrics


class FederatedLearningServer(IFederatedServer):
    """
    Federated Learning Server for PayCrypt.

    Manages federated training rounds, model aggregation,
    and version control across multiple financial institutions.
    """

    def __init__(
        self,
        model: IFraudModel,
        model_registry: IModelRegistry,
        event_bus: IEventBus,
        secure_aggregator: SecureAggregator | None = None,
    ) -> None:
        """
        Initialize the federated learning server.

        Args:
            model: Initial global model.
            model_registry: Registry for model versions.
            event_bus: Event bus for communication.
            secure_aggregator: Optional secure aggregation handler.
        """
        self.model = model
        self.model_registry = model_registry
        self.event_bus = event_bus
        self.secure_aggregator = secure_aggregator
        self.config = settings.federated_learning
        self.current_round = 0
        self._server: fl.server.Server | None = None

        logger.info(
            "federated_server_initialized",
            address=self.config.server_address,
            min_clients=self.config.min_clients,
            secure_aggregation=self.config.enable_secure_aggregation,
        )

    def _get_initial_parameters(self) -> Parameters:
        """Get initial model parameters."""
        state_dict = self.model.get_state_dict()
        ndarrays = [v.cpu().numpy() for v in state_dict.values()]
        return ndarrays_to_parameters(ndarrays)

    def _create_strategy(self) -> PayCryptStrategy:
        """Create the federated learning strategy."""
        return PayCryptStrategy(
            model_registry=self.model_registry,
            event_bus=self.event_bus,
            secure_aggregator=self.secure_aggregator,
            fraction_fit=self.config.fraction_fit,
            fraction_evaluate=self.config.fraction_evaluate,
            min_fit_clients=self.config.min_clients,
            min_evaluate_clients=self.config.min_clients,
            min_available_clients=self.config.min_available_clients,
            initial_parameters=self._get_initial_parameters(),
        )

    async def aggregate(
        self,
        client_updates: list[tuple[dict[str, torch.Tensor], int]],
    ) -> dict[str, torch.Tensor]:
        """
        Aggregate client model updates.

        Args:
            client_updates: List of (state_dict, num_samples) from clients.

        Returns:
            Aggregated model state dict.
        """
        if not client_updates:
            raise ValueError("No client updates to aggregate")

        # Convert to numpy arrays for aggregation
        total_samples = sum(n for _, n in client_updates)
        
        # Initialize aggregated state
        first_state = client_updates[0][0]
        aggregated: dict[str, torch.Tensor] = {}

        for key in first_state.keys():
            # Weighted average of parameters
            weighted_sum = sum(
                state[key].float() * (n / total_samples)
                for state, n in client_updates
            )
            aggregated[key] = weighted_sum

        logger.info(
            "aggregated_updates",
            num_clients=len(client_updates),
            total_samples=total_samples,
        )

        return aggregated

    async def run_round(self, round_num: int) -> ModelMetadata:
        """
        Run a single federated learning round.

        Args:
            round_num: Round number.

        Returns:
            Metadata for the new model version.
        """
        self.current_round = round_num

        logger.info("starting_fl_round", round=round_num)

        # Create model metadata
        metadata = ModelMetadata(
            model_id=uuid4(),
            version=f"v{round_num}",
            model_type="fraud_classifier",
            architecture="transformer",
            federated_round=round_num,
            training_started_at=datetime.utcnow(),
        )

        # This would be called by the Flower server internally
        # Here we just create the metadata for tracking
        metadata.training_completed_at = datetime.utcnow()

        # Register the new model version
        await self.model_registry.register(metadata, self.model)

        logger.info(
            "fl_round_completed",
            round=round_num,
            model_version=metadata.version,
        )

        return metadata

    async def start_training(self, num_rounds: int) -> None:
        """
        Start the federated training loop.

        Args:
            num_rounds: Number of training rounds.
        """
        logger.info(
            "starting_federated_training",
            num_rounds=num_rounds,
            address=self.config.server_address,
        )

        strategy = self._create_strategy()

        # Configure server
        server_config = fl.server.ServerConfig(num_rounds=num_rounds)

        # Start Flower server
        fl.server.start_server(
            server_address=self.config.server_address,
            config=server_config,
            strategy=strategy,
        )

    async def start_training_async(self, num_rounds: int) -> None:
        """Start federated training asynchronously."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: fl.server.start_server(
                server_address=self.config.server_address,
                config=fl.server.ServerConfig(num_rounds=num_rounds),
                strategy=self._create_strategy(),
            ),
        )

    def update_global_model(self, state_dict: dict[str, torch.Tensor]) -> None:
        """
        Update the global model with new parameters.

        Args:
            state_dict: New model state dictionary.
        """
        self.model.load_state_dict(state_dict)
        logger.info("global_model_updated")

    async def get_current_model(self) -> tuple[ModelMetadata, IFraudModel]:
        """Get the current global model."""
        return await self.model_registry.get_active_model("fraud_classifier")


class ModelVersionManager:
    """
    Manages model versions and artifacts.

    Handles storage, loading, and lifecycle of model versions.
    """

    def __init__(self, registry_path: str | None = None) -> None:
        """
        Initialize the version manager.

        Args:
            registry_path: Path to store model artifacts.
        """
        self.registry_path = Path(
            registry_path or settings.federated_learning.model_registry_path
        )
        self.registry_path.mkdir(parents=True, exist_ok=True)
        self.versions: dict[str, ModelMetadata] = {}
        self.active_version: str | None = None

    def _get_artifact_path(self, version: str) -> Path:
        """Get the path for a model version's artifacts."""
        return self.registry_path / f"model_{version}"

    async def save_model(
        self,
        model: IFraudModel,
        metadata: ModelMetadata,
    ) -> str:
        """
        Save a model version.

        Args:
            model: Model to save.
            metadata: Model metadata.

        Returns:
            Version identifier.
        """
        artifact_path = self._get_artifact_path(metadata.version)
        artifact_path.mkdir(parents=True, exist_ok=True)

        # Save model weights
        model_path = artifact_path / "model.pt"
        torch.save(model.get_state_dict(), model_path)

        # Save metadata
        metadata.artifact_path = str(artifact_path)
        metadata_path = artifact_path / "metadata.json"
        metadata_path.write_text(metadata.model_dump_json(indent=2))

        self.versions[metadata.version] = metadata

        logger.info(
            "model_saved",
            version=metadata.version,
            path=str(artifact_path),
        )

        return metadata.version

    async def load_model(
        self,
        version: str,
        model_class: type[IFraudModel],
    ) -> tuple[ModelMetadata, IFraudModel]:
        """
        Load a model version.

        Args:
            version: Version to load.
            model_class: Model class to instantiate.

        Returns:
            Tuple of (metadata, model).
        """
        artifact_path = self._get_artifact_path(version)
        
        if not artifact_path.exists():
            raise ValueError(f"Model version {version} not found")

        # Load metadata
        metadata_path = artifact_path / "metadata.json"
        metadata = ModelMetadata.model_validate_json(metadata_path.read_text())

        # Load model weights
        model_path = artifact_path / "model.pt"
        state_dict = torch.load(model_path, map_location="cpu")

        # Instantiate and load model
        model = model_class()
        model.load_state_dict(state_dict)

        logger.info("model_loaded", version=version)

        return metadata, model

    async def set_active(self, version: str) -> None:
        """Set the active model version."""
        if version not in self.versions:
            raise ValueError(f"Version {version} not found")
        
        # Deactivate current
        if self.active_version and self.active_version in self.versions:
            self.versions[self.active_version].is_active = False

        # Activate new version
        self.versions[version].is_active = True
        self.active_version = version

        logger.info("active_version_changed", version=version)

    async def list_versions(self, model_type: str | None = None) -> list[ModelMetadata]:
        """List all model versions."""
        versions = list(self.versions.values())
        if model_type:
            versions = [v for v in versions if v.model_type == model_type]
        return sorted(versions, key=lambda v: v.created_at, reverse=True)
