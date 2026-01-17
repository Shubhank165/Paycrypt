"""
Federated Learning Server

Central aggregation server for cross-silo federated learning.
Implements the Flower framework for FL orchestration.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent import futures
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import flwr as fl
from flwr.common import (
    Code,
    FitRes,
    EvaluateRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import Strategy

import torch
import torch.nn as nn

from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import FederatedRound, ModelUpdate
from src.federated.aggregation import FedAvgStrategy, SecureAggregator
from src.federated.encryption import EncryptionManager
from src.federated.registry import ModelRegistry

logger = get_logger(__name__)


class PayCryptStrategy(Strategy):
    """
    Custom Flower strategy for PayCrypt federated learning.
    
    Implements secure aggregation, model versioning, and
    comprehensive metrics tracking.
    """
    
    def __init__(
        self,
        model: nn.Module,
        aggregation_strategy: str = "fedavg",
        min_fit_clients: int = 2,
        min_evaluate_clients: int = 2,
        min_available_clients: int = 2,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        secure_aggregation: bool = True,
        encryption_enabled: bool = False,
        model_registry: Optional[ModelRegistry] = None,
    ) -> None:
        """
        Initialize the PayCrypt FL strategy.
        
        Args:
            model: The PyTorch model architecture.
            aggregation_strategy: Strategy name (fedavg, fedprox).
            min_fit_clients: Minimum clients for training.
            min_evaluate_clients: Minimum clients for evaluation.
            min_available_clients: Minimum clients before starting.
            fraction_fit: Fraction of clients for training.
            fraction_evaluate: Fraction of clients for evaluation.
            secure_aggregation: Enable secure aggregation.
            encryption_enabled: Enable homomorphic encryption.
            model_registry: Model version registry.
        """
        super().__init__()
        
        self.model = model
        self.aggregation_strategy = aggregation_strategy
        self.min_fit_clients = min_fit_clients
        self.min_evaluate_clients = min_evaluate_clients
        self.min_available_clients = min_available_clients
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.secure_aggregation = secure_aggregation
        self.encryption_enabled = encryption_enabled
        self.model_registry = model_registry
        
        # Initialize aggregator
        if aggregation_strategy == "fedprox":
            settings = get_settings()
            self.aggregator = FedAvgStrategy(proximal_mu=settings.federated.fedprox_mu)
        else:
            self.aggregator = FedAvgStrategy()
        
        # Secure aggregation handler
        self.secure_aggregator = SecureAggregator() if secure_aggregation else None
        
        # Encryption manager
        self.encryption_manager = EncryptionManager() if encryption_enabled else None
        
        # Round tracking
        self.current_round = 0
        self.round_history: list[FederatedRound] = []
        
        # Initial parameters from model
        self._initial_parameters = self._get_model_parameters()
        
        logger.info(
            "PayCrypt FL strategy initialized",
            aggregation=aggregation_strategy,
            secure_aggregation=secure_aggregation,
            encryption=encryption_enabled,
        )
    
    def _get_model_parameters(self) -> Parameters:
        """Extract parameters from the model."""
        weights = [val.cpu().numpy() for val in self.model.state_dict().values()]
        return ndarrays_to_parameters(weights)
    
    def initialize_parameters(
        self,
        client_manager: Any,
    ) -> Optional[Parameters]:
        """
        Initialize global model parameters.
        
        Called once at server startup to set initial weights.
        """
        logger.info("Initializing global model parameters")
        return self._initial_parameters
    
    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: Any,
    ) -> list[tuple[ClientProxy, Any]]:
        """
        Configure the next round of training.
        
        Selects clients and prepares training configuration.
        """
        self.current_round = server_round
        
        # Sample clients for this round
        sample_size = max(
            self.min_fit_clients,
            int(client_manager.num_available() * self.fraction_fit),
        )
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_fit_clients,
        )
        
        # Prepare fit configuration
        settings = get_settings()
        config = {
            "round": server_round,
            "local_epochs": settings.model.local_epochs,
            "learning_rate": settings.model.learning_rate,
            "batch_size": settings.model.batch_size,
        }
        
        logger.info(
            "Configured training round",
            round=server_round,
            num_clients=len(clients),
        )
        
        # Return client-config pairs
        return [(client, fl.common.FitIns(parameters, config)) for client in clients]
    
    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, Any] | BaseException],
    ) -> tuple[Optional[Parameters], dict[str, Scalar]]:
        """
        Aggregate training results from clients.
        
        Implements secure aggregation if enabled.
        """
        if not results:
            logger.warning("No results received for aggregation", round=server_round)
            return None, {}
        
        # Log any failures
        if failures:
            logger.warning(
                "Training failures",
                round=server_round,
                num_failures=len(failures),
            )
        
        # Extract weights and sample counts
        weights_results = []
        for client, fit_res in results:
            if fit_res.status.code == Code.OK:
                weights = parameters_to_ndarrays(fit_res.parameters)
                num_examples = fit_res.num_examples
                weights_results.append((weights, num_examples))
        
        if not weights_results:
            return None, {}
        
        # Perform aggregation
        if self.secure_aggregator and self.secure_aggregation:
            aggregated_weights = self.secure_aggregator.aggregate(weights_results)
        else:
            aggregated_weights = self.aggregator.aggregate_weights(weights_results)
        
        # Convert back to Parameters
        aggregated_parameters = ndarrays_to_parameters(aggregated_weights)
        
        # Calculate aggregate metrics
        total_examples = sum(n for _, n in weights_results)
        avg_loss = sum(
            fit_res.metrics.get("loss", 0.0) * fit_res.num_examples
            for _, fit_res in results
            if fit_res.status.code == Code.OK
        ) / total_examples if total_examples > 0 else 0.0
        
        metrics: dict[str, Scalar] = {
            "num_clients": len(results),
            "total_examples": total_examples,
            "avg_loss": avg_loss,
        }
        
        # Record round
        round_record = FederatedRound(
            round_number=server_round,
            participants=[str(client.cid) for client, _ in results],
            avg_loss=avg_loss,
            total_samples=total_examples,
            status="completed",
            completed_at=datetime.utcnow(),
        )
        self.round_history.append(round_record)
        
        logger.info(
            "Aggregation completed",
            round=server_round,
            num_clients=len(results),
            total_examples=total_examples,
            avg_loss=avg_loss,
        )
        
        return aggregated_parameters, metrics
    
    def configure_evaluate(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: Any,
    ) -> list[tuple[ClientProxy, Any]]:
        """Configure evaluation round."""
        if self.fraction_evaluate == 0.0:
            return []
        
        sample_size = max(
            self.min_evaluate_clients,
            int(client_manager.num_available() * self.fraction_evaluate),
        )
        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_evaluate_clients,
        )
        
        config = {"round": server_round}
        
        return [(client, fl.common.EvaluateIns(parameters, config)) for client in clients]
    
    def aggregate_evaluate(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, EvaluateRes]],
        failures: list[tuple[ClientProxy, Any] | BaseException],
    ) -> tuple[Optional[float], dict[str, Scalar]]:
        """Aggregate evaluation results."""
        if not results:
            return None, {}
        
        # Weighted average of losses
        total_examples = sum(res.num_examples for _, res in results if res.status.code == Code.OK)
        weighted_loss = sum(
            res.loss * res.num_examples
            for _, res in results
            if res.status.code == Code.OK
        ) / total_examples if total_examples > 0 else 0.0
        
        # Aggregate accuracy
        weighted_accuracy = sum(
            res.metrics.get("accuracy", 0.0) * res.num_examples
            for _, res in results
            if res.status.code == Code.OK
        ) / total_examples if total_examples > 0 else 0.0
        
        metrics: dict[str, Scalar] = {
            "num_clients": len(results),
            "total_examples": total_examples,
            "accuracy": weighted_accuracy,
        }
        
        logger.info(
            "Evaluation completed",
            round=server_round,
            loss=weighted_loss,
            accuracy=weighted_accuracy,
        )
        
        return weighted_loss, metrics
    
    def evaluate(
        self,
        server_round: int,
        parameters: Parameters,
    ) -> Optional[tuple[float, dict[str, Scalar]]]:
        """Server-side model evaluation (optional)."""
        # Could implement centralized evaluation here if needed
        return None


class FederatedServer:
    """
    PayCrypt Federated Learning Server.
    
    Orchestrates cross-silo federated learning across
    multiple financial institutions.
    """
    
    def __init__(
        self,
        model: nn.Module,
        host: str = "0.0.0.0",
        port: int = 8080,
        num_rounds: int = 10,
        strategy_config: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Initialize the federated server.
        
        Args:
            model: The PyTorch model to train.
            host: Server bind address.
            port: Server port.
            num_rounds: Number of FL rounds to run.
            strategy_config: Configuration for the FL strategy.
        """
        self.model = model
        self.host = host
        self.port = port
        self.num_rounds = num_rounds
        
        # Initialize settings
        settings = get_settings()
        
        # Create model registry
        self.model_registry = ModelRegistry(
            base_path=Path(settings.federated.model_registry_path),
        )
        
        # Build strategy config
        config = strategy_config or {}
        self.strategy = PayCryptStrategy(
            model=model,
            aggregation_strategy=config.get(
                "aggregation_strategy",
                settings.federated.aggregation_strategy,
            ),
            min_fit_clients=config.get(
                "min_fit_clients",
                settings.federated.min_fit_clients,
            ),
            min_evaluate_clients=config.get(
                "min_evaluate_clients",
                settings.federated.min_evaluate_clients,
            ),
            min_available_clients=config.get(
                "min_available_clients",
                settings.federated.min_clients,
            ),
            fraction_fit=config.get(
                "fraction_fit",
                settings.federated.fraction_fit,
            ),
            fraction_evaluate=config.get(
                "fraction_evaluate",
                settings.federated.fraction_evaluate,
            ),
            secure_aggregation=config.get(
                "secure_aggregation",
                settings.federated.secure_aggregation,
            ),
            encryption_enabled=config.get(
                "encryption_enabled",
                settings.federated.encryption_enabled,
            ),
            model_registry=self.model_registry,
        )
        
        logger.info(
            "Federated server initialized",
            host=host,
            port=port,
            num_rounds=num_rounds,
        )
    
    def start(self) -> None:
        """
        Start the federated learning server.
        
        This is a blocking call that runs the FL process.
        """
        logger.info(
            "Starting federated learning server",
            address=f"{self.host}:{self.port}",
        )
        
        # Create server config
        config = ServerConfig(num_rounds=self.num_rounds)
        
        # Start Flower server
        fl.server.start_server(
            server_address=f"{self.host}:{self.port}",
            config=config,
            strategy=self.strategy,
        )
        
        logger.info("Federated learning completed", rounds=self.num_rounds)
    
    async def start_async(self) -> None:
        """Start the server asynchronously."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.start)
    
    def get_global_model(self) -> nn.Module:
        """Get the current global model."""
        return self.model
    
    def get_round_history(self) -> list[FederatedRound]:
        """Get history of all training rounds."""
        return self.strategy.round_history
    
    def save_model(self, path: str) -> None:
        """Save the global model to disk."""
        torch.save(self.model.state_dict(), path)
        logger.info("Global model saved", path=path)


def main() -> None:
    """Main entry point for running the FL server."""
    from src.models.fraud_classifier import FraudClassifier
    
    settings = get_settings()
    
    # Create model
    model = FraudClassifier(
        input_dim=settings.model.feature_dim,
        hidden_dim=settings.model.hidden_dim,
        num_layers=settings.model.num_layers,
    )
    
    # Create and start server
    server = FederatedServer(
        model=model,
        host=settings.federated.server_host,
        port=settings.federated.server_port,
        num_rounds=settings.federated.num_rounds,
    )
    
    server.start()


if __name__ == "__main__":
    main()
