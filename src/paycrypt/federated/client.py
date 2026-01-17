"""
Federated Learning Client Implementation.

Handles local training at each financial institution without sharing raw data.
"""
from __future__ import annotations
import asyncio
from datetime import datetime
from typing import Any
from uuid import uuid4

import flwr as fl
from flwr.client import NumPyClient
from flwr.common import NDArrays, Scalar

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from paycrypt.core.config import settings
from paycrypt.core.interfaces import (
    IEventBus,
    IFeatureEncoder,
    IFederatedClient,
    IFraudModel,
    ITransactionRepository,
)
from paycrypt.core.logging import get_logger
from paycrypt.core.models import Transaction

logger = get_logger(__name__)


class LocalTrainer:
    """
    Handles local model training on institution data.

    Ensures raw transaction data never leaves the institution.
    """

    def __init__(
        self,
        model: IFraudModel,
        feature_encoder: IFeatureEncoder,
        transaction_repo: ITransactionRepository,
    ) -> None:
        """
        Initialize the local trainer.

        Args:
            model: Local fraud detection model.
            feature_encoder: Feature encoder for transactions.
            transaction_repo: Repository for local transaction data.
        """
        self.model = model
        self.feature_encoder = feature_encoder
        self.transaction_repo = transaction_repo
        self.config = settings.federated_learning
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._optimizer: torch.optim.Optimizer | None = None

    def _create_dataloader(
        self,
        transactions: list[Transaction],
    ) -> DataLoader:
        """Create a DataLoader from transactions."""
        # Encode features
        features = self.feature_encoder.encode_batch(transactions)
        
        # Extract labels
        labels = torch.tensor([
            1.0 if t.fraud_label.value == "fraud" else 0.0
            for t in transactions
        ])

        dataset = TensorDataset(features, labels)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )

    async def load_training_data(self) -> list[Transaction]:
        """Load local training data."""
        transactions: list[Transaction] = []
        
        async for batch in self.transaction_repo.stream_transactions(
            batch_size=1000
        ):
            transactions.extend(batch)
            
            # Limit for memory efficiency
            if len(transactions) >= 100000:
                break

        logger.info("loaded_training_data", num_transactions=len(transactions))
        return transactions

    def train_epoch(
        self,
        dataloader: DataLoader,
        criterion: torch.nn.Module,
    ) -> dict[str, float]:
        """
        Train for one epoch.

        Args:
            dataloader: Training data loader.
            criterion: Loss function.

        Returns:
            Training metrics.
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        if self._optimizer is None:
            # Get model parameters (assuming PyTorch model underneath)
            if hasattr(self.model, 'parameters'):
                self._optimizer = torch.optim.Adam(
                    self.model.parameters(),
                    lr=self.config.learning_rate,
                )
            else:
                raise ValueError("Model must have parameters() method")

        for features, labels in dataloader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            self._optimizer.zero_grad()
            predictions, _ = self.model.predict(features)
            loss = criterion(predictions.squeeze(), labels)
            loss.backward()
            self._optimizer.step()

            total_loss += loss.item()
            predicted = (predictions.squeeze() > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        return {
            "loss": total_loss / len(dataloader),
            "accuracy": correct / total if total > 0 else 0.0,
        }

    async def train(
        self,
        num_epochs: int | None = None,
    ) -> tuple[dict[str, torch.Tensor], int, dict[str, float]]:
        """
        Perform local training.

        Args:
            num_epochs: Number of epochs (defaults to config).

        Returns:
            Tuple of (model state dict, num samples, metrics).
        """
        num_epochs = num_epochs or self.config.local_epochs

        # Load local data
        transactions = await self.load_training_data()
        if not transactions:
            logger.warning("no_training_data_available")
            return self.model.get_state_dict(), 0, {}

        dataloader = self._create_dataloader(transactions)
        criterion = torch.nn.BCEWithLogitsLoss()

        logger.info(
            "starting_local_training",
            num_epochs=num_epochs,
            num_samples=len(transactions),
        )

        metrics: dict[str, float] = {}
        for epoch in range(num_epochs):
            epoch_metrics = self.train_epoch(dataloader, criterion)
            logger.debug(
                "epoch_completed",
                epoch=epoch + 1,
                **epoch_metrics,
            )
            metrics = epoch_metrics

        logger.info("local_training_completed", **metrics)

        return self.model.get_state_dict(), len(transactions), metrics


class PayCryptFlowerClient(NumPyClient):
    """
    Flower client implementation for PayCrypt.

    Wraps LocalTrainer to interface with Flower framework.
    """

    def __init__(
        self,
        model: IFraudModel,
        local_trainer: LocalTrainer,
        institution_id: str,
    ) -> None:
        """
        Initialize the Flower client.

        Args:
            model: Local fraud detection model.
            local_trainer: Local training handler.
            institution_id: Unique institution identifier.
        """
        self.model = model
        self.local_trainer = local_trainer
        self.institution_id = institution_id
        self._loop = asyncio.new_event_loop()

    def get_parameters(self, config: dict[str, Scalar]) -> NDArrays:
        """Get current model parameters."""
        state_dict = self.model.get_state_dict()
        return [v.cpu().numpy() for v in state_dict.values()]

    def set_parameters(self, parameters: NDArrays) -> None:
        """Set model parameters from server."""
        state_dict = self.model.get_state_dict()
        keys = list(state_dict.keys())

        new_state_dict = {
            k: torch.tensor(v) for k, v in zip(keys, parameters)
        }
        self.model.load_state_dict(new_state_dict)

    def fit(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[NDArrays, int, dict[str, Scalar]]:
        """
        Perform local training round.

        Args:
            parameters: Global model parameters.
            config: Training configuration from server.

        Returns:
            Tuple of (updated parameters, num samples, metrics).
        """
        # Set global model parameters
        self.set_parameters(parameters)

        # Perform local training
        _, num_samples, metrics = self._loop.run_until_complete(
            self.local_trainer.train()
        )

        # Get updated parameters
        updated_params = self.get_parameters({})

        return updated_params, num_samples, {k: float(v) for k, v in metrics.items()}

    def evaluate(
        self,
        parameters: NDArrays,
        config: dict[str, Scalar],
    ) -> tuple[float, int, dict[str, Scalar]]:
        """
        Evaluate model on local data.

        Args:
            parameters: Model parameters to evaluate.
            config: Evaluation configuration.

        Returns:
            Tuple of (loss, num samples, metrics).
        """
        self.set_parameters(parameters)

        # Run evaluation
        metrics = self._loop.run_until_complete(
            self._evaluate_local()
        )

        return metrics["loss"], metrics["num_samples"], {
            k: float(v) for k, v in metrics.items() if k != "num_samples"
        }

    async def _evaluate_local(self) -> dict[str, Any]:
        """Evaluate model on local validation data."""
        transactions = await self.local_trainer.load_training_data()
        
        if not transactions:
            return {"loss": 0.0, "num_samples": 0}

        # Use last 20% as validation
        val_size = len(transactions) // 5
        val_transactions = transactions[-val_size:] if val_size > 0 else transactions

        features = self.local_trainer.feature_encoder.encode_batch(val_transactions)
        labels = torch.tensor([
            1.0 if t.fraud_label.value == "fraud" else 0.0
            for t in val_transactions
        ])

        self.model.eval()
        with torch.no_grad():
            predictions, _ = self.model.predict(features)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                predictions.squeeze(), labels
            )
            predicted = (torch.sigmoid(predictions.squeeze()) > 0.5).float()
            accuracy = (predicted == labels).float().mean().item()

        return {
            "loss": loss.item(),
            "accuracy": accuracy,
            "num_samples": len(val_transactions),
        }


class FederatedLearningClient(IFederatedClient):
    """
    High-level federated learning client for PayCrypt.

    Manages connection to FL server and local training lifecycle.
    """

    def __init__(
        self,
        model: IFraudModel,
        feature_encoder: IFeatureEncoder,
        transaction_repo: ITransactionRepository,
        event_bus: IEventBus,
    ) -> None:
        """
        Initialize the federated learning client.

        Args:
            model: Local fraud detection model.
            feature_encoder: Feature encoder for transactions.
            transaction_repo: Repository for local transaction data.
            event_bus: Event bus for communication.
        """
        self.model = model
        self.feature_encoder = feature_encoder
        self.transaction_repo = transaction_repo
        self.event_bus = event_bus
        self.config = settings.federated_learning
        self.institution_id = settings.institution_id

        self.local_trainer = LocalTrainer(
            model=model,
            feature_encoder=feature_encoder,
            transaction_repo=transaction_repo,
        )

        self._flower_client: PayCryptFlowerClient | None = None

        logger.info(
            "federated_client_initialized",
            institution_id=self.institution_id,
            server_address=self.config.server_address,
        )

    async def train_local(
        self,
        global_model: IFraudModel,
        round_num: int,
    ) -> tuple[dict[str, torch.Tensor], int]:
        """
        Perform local training round.

        Args:
            global_model: Current global model from server.
            round_num: Current federated round number.

        Returns:
            Tuple of (model updates, number of samples trained on).
        """
        # Load global model parameters
        self.model.load_state_dict(global_model.get_state_dict())

        logger.info(
            "starting_local_training_round",
            round=round_num,
            institution_id=self.institution_id,
        )

        # Perform local training
        state_dict, num_samples, metrics = await self.local_trainer.train()

        logger.info(
            "local_training_round_completed",
            round=round_num,
            num_samples=num_samples,
            metrics=metrics,
        )

        return state_dict, num_samples

    async def evaluate_local(self, model: IFraudModel) -> dict[str, float]:
        """
        Evaluate model on local data.

        Args:
            model: Model to evaluate.

        Returns:
            Evaluation metrics.
        """
        # Load model
        self.model.load_state_dict(model.get_state_dict())

        # Get flower client
        flower_client = self._get_flower_client()
        
        # Evaluate
        metrics = await flower_client._evaluate_local()
        return {k: float(v) for k, v in metrics.items()}

    def _get_flower_client(self) -> PayCryptFlowerClient:
        """Get or create Flower client."""
        if self._flower_client is None:
            self._flower_client = PayCryptFlowerClient(
                model=self.model,
                local_trainer=self.local_trainer,
                institution_id=self.institution_id,
            )
        return self._flower_client

    def start(self) -> None:
        """Start the federated learning client."""
        logger.info(
            "starting_fl_client",
            server_address=self.config.server_address,
        )

        flower_client = self._get_flower_client()

        fl.client.start_client(
            server_address=self.config.server_address,
            client=flower_client.to_client(),
        )

    async def start_async(self) -> None:
        """Start the federated learning client asynchronously."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.start)


class DifferentialPrivacyHandler:
    """
    Handles differential privacy for local training.

    Adds noise to gradients to ensure privacy guarantees.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        max_grad_norm: float = 1.0,
    ) -> None:
        """
        Initialize differential privacy handler.

        Args:
            epsilon: Privacy budget.
            delta: Probability of privacy breach.
            max_grad_norm: Maximum gradient norm for clipping.
        """
        self.epsilon = epsilon
        self.delta = delta
        self.max_grad_norm = max_grad_norm

    def clip_gradients(
        self,
        gradients: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Clip gradients to max norm."""
        # Calculate total norm
        total_norm = torch.sqrt(
            sum(torch.sum(g ** 2) for g in gradients.values())
        )

        # Clip if necessary
        clip_factor = self.max_grad_norm / (total_norm + 1e-6)
        if clip_factor < 1.0:
            return {k: v * clip_factor for k, v in gradients.items()}
        return gradients

    def add_noise(
        self,
        gradients: dict[str, torch.Tensor],
        num_samples: int,
    ) -> dict[str, torch.Tensor]:
        """Add Gaussian noise for differential privacy."""
        # Calculate noise scale
        sensitivity = 2.0 * self.max_grad_norm / num_samples
        noise_scale = sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon

        noisy_gradients = {}
        for key, grad in gradients.items():
            noise = torch.randn_like(grad) * noise_scale
            noisy_gradients[key] = grad + noise

        return noisy_gradients

    def privatize(
        self,
        gradients: dict[str, torch.Tensor],
        num_samples: int,
    ) -> dict[str, torch.Tensor]:
        """Apply differential privacy to gradients."""
        clipped = self.clip_gradients(gradients)
        noisy = self.add_noise(clipped, num_samples)
        return noisy
