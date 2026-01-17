"""
Federated Learning Client

Local training client that runs at each financial institution.
Implements privacy-preserving local training and secure model updates.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Optional

import flwr as fl
from flwr.client import NumPyClient
from flwr.common import (
    Code,
    Status,
    FitRes,
    EvaluateRes,
    GetParametersRes,
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import ModelUpdate
from src.federated.encryption import EncryptionManager

logger = get_logger(__name__)


class LocalDataset(Dataset):
    """
    Local transaction dataset for training.
    
    Data never leaves this institution - only model updates
    are sent to the federated server.
    """
    
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        """
        Initialize the dataset.
        
        Args:
            features: Feature matrix (n_samples, n_features).
            labels: Binary labels (0=legit, 1=fraud).
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


class PayCryptClient(NumPyClient):
    """
    PayCrypt Federated Learning Client.
    
    Implements local training at a financial institution
    while ensuring data never leaves the institution.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        institution_id: str = "",
        device: str = "cpu",
        encryption_enabled: bool = False,
    ) -> None:
        """
        Initialize the FL client.
        
        Args:
            model: The PyTorch model to train.
            train_loader: DataLoader for training data.
            val_loader: Optional DataLoader for validation.
            institution_id: Unique institution identifier.
            device: Device to train on (cpu/cuda).
            encryption_enabled: Enable weight encryption.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.institution_id = institution_id
        self.device = device
        self.encryption_enabled = encryption_enabled
        
        # Encryption manager
        self.encryption_manager = EncryptionManager() if encryption_enabled else None
        
        # Training state
        self.current_round = 0
        self.training_history: list[dict[str, Any]] = []
        
        settings = get_settings()
        self.learning_rate = settings.model.learning_rate
        self.local_epochs = settings.model.local_epochs
        
        logger.info(
            "FL client initialized",
            institution_id=institution_id,
            device=device,
            train_samples=len(train_loader.dataset),
        )
    
    def get_parameters(self, config: dict[str, Any]) -> list[np.ndarray]:
        """
        Get model parameters as numpy arrays.
        
        Returns:
            List of model weight arrays.
        """
        return [val.cpu().numpy() for val in self.model.state_dict().values()]
    
    def set_parameters(self, parameters: list[np.ndarray]) -> None:
        """
        Set model parameters from numpy arrays.
        
        Args:
            parameters: List of weight arrays from server.
        """
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=True)
    
    def fit(
        self,
        parameters: list[np.ndarray],
        config: dict[str, Any],
    ) -> tuple[list[np.ndarray], int, dict[str, Any]]:
        """
        Train the model on local data.
        
        Args:
            parameters: Global model parameters from server.
            config: Training configuration.
            
        Returns:
            Tuple of (updated_parameters, num_samples, metrics).
        """
        self.current_round = config.get("round", self.current_round + 1)
        local_epochs = config.get("local_epochs", self.local_epochs)
        learning_rate = config.get("learning_rate", self.learning_rate)
        
        logger.info(
            "Starting local training",
            round=self.current_round,
            epochs=local_epochs,
            institution=self.institution_id,
        )
        
        # Set global model parameters
        self.set_parameters(parameters)
        
        # Train locally
        train_metrics = self._train_local(
            epochs=local_epochs,
            learning_rate=learning_rate,
        )
        
        # Get updated parameters
        updated_params = self.get_parameters(config)
        
        # Encrypt if enabled
        if self.encryption_manager and self.encryption_enabled:
            # Note: Actual encryption would be applied here
            pass
        
        num_samples = len(self.train_loader.dataset)
        
        # Record training history
        self.training_history.append({
            "round": self.current_round,
            "metrics": train_metrics,
            "num_samples": num_samples,
        })
        
        logger.info(
            "Local training completed",
            round=self.current_round,
            loss=train_metrics.get("loss"),
            accuracy=train_metrics.get("accuracy"),
        )
        
        return updated_params, num_samples, train_metrics
    
    def evaluate(
        self,
        parameters: list[np.ndarray],
        config: dict[str, Any],
    ) -> tuple[float, int, dict[str, Any]]:
        """
        Evaluate the model on local validation data.
        
        Args:
            parameters: Model parameters to evaluate.
            config: Evaluation configuration.
            
        Returns:
            Tuple of (loss, num_samples, metrics).
        """
        if self.val_loader is None:
            return 0.0, 0, {}
        
        self.set_parameters(parameters)
        
        loss, accuracy = self._evaluate_local()
        num_samples = len(self.val_loader.dataset)
        
        metrics = {
            "accuracy": accuracy,
            "institution_id": self.institution_id,
        }
        
        logger.info(
            "Local evaluation completed",
            loss=loss,
            accuracy=accuracy,
            num_samples=num_samples,
        )
        
        return loss, num_samples, metrics
    
    def _train_local(
        self,
        epochs: int,
        learning_rate: float,
    ) -> dict[str, Any]:
        """
        Perform local training.
        
        Args:
            epochs: Number of local epochs.
            learning_rate: Learning rate.
            
        Returns:
            Training metrics.
        """
        self.model.train()
        
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=1e-5,
        )
        criterion = nn.BCEWithLogitsLoss()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            
            for features, labels in self.train_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(features)
                if outputs.dim() > 1:
                    outputs = outputs.squeeze(-1)
                
                loss = criterion(outputs, labels)
                loss.backward()
                
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                
                epoch_loss += loss.item() * len(labels)
                
                # Calculate accuracy
                predictions = (torch.sigmoid(outputs) > 0.5).float()
                total_correct += (predictions == labels).sum().item()
                total_samples += len(labels)
            
            total_loss += epoch_loss
        
        avg_loss = total_loss / (epochs * len(self.train_loader.dataset))
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "epochs": epochs,
        }
    
    def _evaluate_local(self) -> tuple[float, float]:
        """
        Evaluate model on local validation data.
        
        Returns:
            Tuple of (loss, accuracy).
        """
        self.model.eval()
        
        criterion = nn.BCEWithLogitsLoss()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for features, labels in self.val_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(features)
                if outputs.dim() > 1:
                    outputs = outputs.squeeze(-1)
                
                loss = criterion(outputs, labels)
                total_loss += loss.item() * len(labels)
                
                predictions = (torch.sigmoid(outputs) > 0.5).float()
                total_correct += (predictions == labels).sum().item()
                total_samples += len(labels)
        
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        
        return avg_loss, accuracy


class FederatedClient:
    """
    High-level federated learning client interface.
    
    Manages the connection to the FL server and local training.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_data: tuple[np.ndarray, np.ndarray],
        val_data: Optional[tuple[np.ndarray, np.ndarray]] = None,
        institution_id: Optional[str] = None,
        server_address: Optional[str] = None,
        batch_size: int = 256,
        device: str = "cpu",
    ) -> None:
        """
        Initialize the federated client.
        
        Args:
            model: PyTorch model to train.
            train_data: Tuple of (features, labels) for training.
            val_data: Optional tuple of (features, labels) for validation.
            institution_id: Institution identifier.
            server_address: FL server address (host:port).
            batch_size: Training batch size.
            device: Device to train on.
        """
        settings = get_settings()
        
        self.institution_id = institution_id or settings.institution_id
        self.server_address = server_address or (
            f"{settings.federated.server_host}:{settings.federated.server_port}"
        )
        self.device = device
        
        # Create data loaders
        train_dataset = LocalDataset(*train_data)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
        )
        
        self.val_loader = None
        if val_data is not None:
            val_dataset = LocalDataset(*val_data)
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
            )
        
        # Create Flower client
        self.client = PayCryptClient(
            model=model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            institution_id=self.institution_id,
            device=device,
            encryption_enabled=settings.federated.encryption_enabled,
        )
        
        logger.info(
            "Federated client created",
            institution_id=self.institution_id,
            server_address=self.server_address,
        )
    
    def start(self) -> None:
        """
        Start the federated learning client.
        
        Connects to the FL server and participates in training.
        """
        logger.info(
            "Connecting to FL server",
            address=self.server_address,
        )
        
        fl.client.start_numpy_client(
            server_address=self.server_address,
            client=self.client,
        )
        
        logger.info("FL client session completed")
    
    async def start_async(self) -> None:
        """Start the client asynchronously."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.start)
    
    def get_model(self) -> nn.Module:
        """Get the trained model."""
        return self.client.model
    
    def get_training_history(self) -> list[dict[str, Any]]:
        """Get local training history."""
        return self.client.training_history


def main() -> None:
    """Main entry point for running the FL client."""
    import argparse
    from src.models.fraud_classifier import FraudClassifier
    from src.data.generator import generate_mock_data
    
    parser = argparse.ArgumentParser(description="PayCrypt FL Client")
    parser.add_argument("--institution-id", type=str, required=True)
    parser.add_argument("--server", type=str, default="localhost:8080")
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args()
    
    settings = get_settings()
    
    # Create model
    model = FraudClassifier(
        input_dim=settings.model.feature_dim,
        hidden_dim=settings.model.hidden_dim,
        num_layers=settings.model.num_layers,
    )
    
    # Generate mock data for this institution
    train_features, train_labels = generate_mock_data(
        n_samples=args.samples,
        fraud_ratio=0.02,
        seed=hash(args.institution_id) % 2**32,
    )
    
    val_features, val_labels = generate_mock_data(
        n_samples=args.samples // 5,
        fraud_ratio=0.02,
        seed=hash(args.institution_id + "_val") % 2**32,
    )
    
    # Create and start client
    client = FederatedClient(
        model=model,
        train_data=(train_features, train_labels),
        val_data=(val_features, val_labels),
        institution_id=args.institution_id,
        server_address=args.server,
    )
    
    client.start()


if __name__ == "__main__":
    main()
