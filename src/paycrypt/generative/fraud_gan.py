"""
Conditional GAN for Fraud Pattern Generation.

Generates synthetic fraud transactions for training augmentation
and model stress testing.
"""
from __future__ import annotations
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from paycrypt.core.interfaces import IGenerativeModel
from paycrypt.core.logging import get_logger
from paycrypt.core.models import (
    FraudLabel,
    Transaction,
    TransactionChannel,
    TransactionType,
)

logger = get_logger(__name__)


class Generator(nn.Module):
    """Generator network for GAN."""

    def __init__(
        self,
        latent_dim: int = 100,
        condition_dim: int = 10,
        output_dim: int = 45,
        hidden_dim: int = 256,
    ) -> None:
        """
        Initialize generator.

        Args:
            latent_dim: Dimension of latent noise vector.
            condition_dim: Dimension of conditioning vector.
            output_dim: Dimension of output features.
            hidden_dim: Hidden layer dimension.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim

        input_dim = latent_dim + condition_dim

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.LeakyReLU(0.2),

            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.LeakyReLU(0.2),

            nn.Linear(hidden_dim, output_dim),
            nn.Tanh(),  # Output in [-1, 1]
        )

    def forward(
        self,
        noise: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Generate fake samples.

        Args:
            noise: Latent noise vector.
            condition: Optional conditioning vector.

        Returns:
            Generated feature tensor.
        """
        if condition is not None:
            x = torch.cat([noise, condition], dim=1)
        else:
            x = noise
        return self.network(x)


class Discriminator(nn.Module):
    """Discriminator network for GAN."""

    def __init__(
        self,
        input_dim: int = 45,
        condition_dim: int = 10,
        hidden_dim: int = 256,
    ) -> None:
        """
        Initialize discriminator.

        Args:
            input_dim: Dimension of input features.
            condition_dim: Dimension of conditioning vector.
            hidden_dim: Hidden layer dimension.
        """
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim + condition_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),

            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Discriminate real vs fake samples.

        Args:
            x: Input features.
            condition: Optional conditioning vector.

        Returns:
            Probability of being real.
        """
        if condition is not None:
            x = torch.cat([x, condition], dim=1)
        return self.network(x)


class FraudGAN(IGenerativeModel):
    """
    GAN for generating synthetic fraud transactions.

    Learns the distribution of fraud patterns from local data
    and generates new realistic fraud samples.
    """

    def __init__(
        self,
        feature_dim: int = 45,
        latent_dim: int = 100,
        hidden_dim: int = 256,
        learning_rate: float = 0.0002,
    ) -> None:
        """
        Initialize FraudGAN.

        Args:
            feature_dim: Dimension of transaction features.
            latent_dim: Dimension of latent space.
            hidden_dim: Hidden layer dimension.
            learning_rate: Learning rate for training.
        """
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate

        self.generator = Generator(
            latent_dim=latent_dim,
            condition_dim=0,
            output_dim=feature_dim,
            hidden_dim=hidden_dim,
        )
        self.discriminator = Discriminator(
            input_dim=feature_dim,
            condition_dim=0,
            hidden_dim=hidden_dim,
        )

        self.g_optimizer = torch.optim.Adam(
            self.generator.parameters(),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )
        self.d_optimizer = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator.to(self.device)
        self.discriminator.to(self.device)

        # Feature statistics for denormalization
        self._feature_mean: torch.Tensor | None = None
        self._feature_std: torch.Tensor | None = None

        logger.info(
            "fraud_gan_initialized",
            feature_dim=feature_dim,
            latent_dim=latent_dim,
        )

    def _generate_noise(self, batch_size: int) -> torch.Tensor:
        """Generate random noise for generator input."""
        return torch.randn(batch_size, self.latent_dim, device=self.device)

    def train_step(
        self,
        real_samples: list[Transaction],
    ) -> dict[str, float]:
        """
        Perform one training step.

        Args:
            real_samples: Real fraud transactions for training.

        Returns:
            Training metrics.
        """
        from paycrypt.models.encoder import TransactionFeatureEncoder

        encoder = TransactionFeatureEncoder()
        real_features = encoder.encode_batch(real_samples).to(self.device)
        batch_size = real_features.size(0)

        # Update feature statistics
        if self._feature_mean is None:
            self._feature_mean = real_features.mean(dim=0)
            self._feature_std = real_features.std(dim=0) + 1e-8

        # Normalize features
        real_normalized = (real_features - self._feature_mean) / self._feature_std

        # Train Discriminator
        self.d_optimizer.zero_grad()

        # Real samples
        real_labels = torch.ones(batch_size, 1, device=self.device)
        real_output = self.discriminator(real_normalized)
        d_loss_real = F.binary_cross_entropy_with_logits(real_output, real_labels)

        # Fake samples
        noise = self._generate_noise(batch_size)
        fake_samples = self.generator(noise)
        fake_labels = torch.zeros(batch_size, 1, device=self.device)
        fake_output = self.discriminator(fake_samples.detach())
        d_loss_fake = F.binary_cross_entropy_with_logits(fake_output, fake_labels)

        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        self.d_optimizer.step()

        # Train Generator
        self.g_optimizer.zero_grad()

        noise = self._generate_noise(batch_size)
        fake_samples = self.generator(noise)
        fake_output = self.discriminator(fake_samples)
        g_loss = F.binary_cross_entropy_with_logits(fake_output, real_labels)

        g_loss.backward()
        self.g_optimizer.step()

        return {
            "d_loss": d_loss.item(),
            "g_loss": g_loss.item(),
            "d_real_acc": (torch.sigmoid(real_output) > 0.5).float().mean().item(),
            "d_fake_acc": (torch.sigmoid(fake_output) < 0.5).float().mean().item(),
        }

    def generate(
        self,
        num_samples: int,
        condition: dict[str, Any] | None = None,
    ) -> list[Transaction]:
        """
        Generate synthetic fraud transactions.

        Args:
            num_samples: Number of samples to generate.
            condition: Optional conditioning parameters.

        Returns:
            List of synthetic transactions.
        """
        self.generator.eval()

        with torch.no_grad():
            noise = self._generate_noise(num_samples)
            fake_features = self.generator(noise)

            # Denormalize if statistics available
            if self._feature_mean is not None:
                fake_features = fake_features * self._feature_std + self._feature_mean

        # Convert features to transactions
        transactions = self._features_to_transactions(
            fake_features.cpu().numpy(),
            condition,
        )

        logger.info("synthetic_samples_generated", num_samples=num_samples)

        return transactions

    def _features_to_transactions(
        self,
        features: np.ndarray,
        condition: dict[str, Any] | None = None,
    ) -> list[Transaction]:
        """Convert generated features to Transaction objects."""
        import hashlib
        from datetime import datetime
        from decimal import Decimal
        from uuid import uuid4

        transactions = []

        for i, feat in enumerate(features):
            # Extract and denormalize key features
            amount = max(0.01, float(feat[0]) * 500 + 100)
            hour = int(abs(feat[2] * 12 + 12)) % 24
            day = int(abs(feat[4] * 3.5 + 3.5)) % 7

            # Create synthetic identifiers
            seed = str(uuid4())
            merchant_hash = hashlib.sha256(f"merchant_{seed}".encode()).hexdigest()[:32]
            customer_hash = hashlib.sha256(f"customer_{seed}".encode()).hexdigest()[:32]
            card_hash = hashlib.sha256(f"card_{seed}".encode()).hexdigest()[:32]

            # Determine transaction type and channel based on features
            tx_type = list(TransactionType)[int(abs(feat[10])) % len(TransactionType)]
            channel = list(TransactionChannel)[int(abs(feat[11])) % len(TransactionChannel)]

            # Apply condition if provided
            fraud_type = condition.get("fraud_type", "general") if condition else "general"
            difficulty = condition.get("difficulty", "medium") if condition else "medium"

            # Adjust based on fraud type
            if fraud_type == "card_not_present":
                channel = TransactionChannel.ONLINE
            elif fraud_type == "atm_fraud":
                channel = TransactionChannel.ATM
                tx_type = TransactionType.WITHDRAWAL

            # Adjust amount based on difficulty
            if difficulty == "hard":
                amount = amount * 0.5  # Smaller amounts are harder to detect
            elif difficulty == "easy":
                amount = amount * 3  # Large amounts are easier flags

            transaction = Transaction(
                transaction_id=uuid4(),
                timestamp=datetime.utcnow(),
                amount=Decimal(str(round(amount, 2))),
                currency="USD",
                transaction_type=tx_type,
                channel=channel,
                merchant_id_hash=merchant_hash,
                customer_id_hash=customer_hash,
                card_id_hash=card_hash,
                merchant_country="US",
                merchant_mcc="5411",  # Grocery stores
                hour_of_day=hour,
                day_of_week=day,
                is_weekend=day >= 5,
                is_international=bool(int(abs(feat[7])) % 2),
                fraud_label=FraudLabel.FRAUD,
                institution_id="synthetic",
            )

            transactions.append(transaction)

        return transactions

    def get_latent_embeddings(
        self,
        transactions: list[Transaction],
    ) -> torch.Tensor:
        """
        Extract latent fraud pattern embeddings.

        Args:
            transactions: Transactions to embed.

        Returns:
            Latent embeddings tensor.
        """
        from paycrypt.models.encoder import TransactionFeatureEncoder

        encoder = TransactionFeatureEncoder()
        features = encoder.encode_batch(transactions).to(self.device)

        # Use discriminator intermediate features as embeddings
        self.discriminator.eval()
        with torch.no_grad():
            # Get features from intermediate layer
            x = features
            for layer in list(self.discriminator.network.children())[:-1]:
                x = layer(x)
            embeddings = x

        return embeddings

    def get_state_dict(self) -> dict[str, Any]:
        """Get model state for serialization."""
        return {
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "feature_mean": self._feature_mean,
            "feature_std": self._feature_std,
            "config": {
                "feature_dim": self.feature_dim,
                "latent_dim": self.latent_dim,
                "hidden_dim": self.hidden_dim,
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load model state from serialization."""
        self.generator.load_state_dict(state_dict["generator"])
        self.discriminator.load_state_dict(state_dict["discriminator"])
        self._feature_mean = state_dict.get("feature_mean")
        self._feature_std = state_dict.get("feature_std")


class ConditionalFraudGAN(FraudGAN):
    """
    Conditional GAN for controlled fraud generation.

    Allows conditioning on specific fraud types, difficulty levels,
    and other attributes for targeted sample generation.
    """

    def __init__(
        self,
        feature_dim: int = 45,
        latent_dim: int = 100,
        condition_dim: int = 10,
        hidden_dim: int = 256,
        learning_rate: float = 0.0002,
    ) -> None:
        """
        Initialize Conditional FraudGAN.

        Args:
            feature_dim: Dimension of transaction features.
            latent_dim: Dimension of latent space.
            condition_dim: Dimension of condition embedding.
            hidden_dim: Hidden layer dimension.
            learning_rate: Learning rate for training.
        """
        self.condition_dim = condition_dim

        # Initialize parent (will be overwritten)
        super().__init__(
            feature_dim=feature_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
        )

        # Replace with conditional versions
        self.generator = Generator(
            latent_dim=latent_dim,
            condition_dim=condition_dim,
            output_dim=feature_dim,
            hidden_dim=hidden_dim,
        )
        self.discriminator = Discriminator(
            input_dim=feature_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
        )

        # Condition encoder
        self.condition_encoder = nn.Sequential(
            nn.Linear(5, condition_dim),  # fraud_type, difficulty, etc.
            nn.ReLU(),
        )

        self.generator.to(self.device)
        self.discriminator.to(self.device)
        self.condition_encoder.to(self.device)

        # Reinitialize optimizers
        self.g_optimizer = torch.optim.Adam(
            list(self.generator.parameters()) + list(self.condition_encoder.parameters()),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )
        self.d_optimizer = torch.optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate,
            betas=(0.5, 0.999),
        )

        logger.info(
            "conditional_fraud_gan_initialized",
            condition_dim=condition_dim,
        )

    def _encode_condition(self, condition: dict[str, Any]) -> torch.Tensor:
        """Encode condition dictionary to tensor."""
        # Map condition to numeric values
        fraud_type_map = {
            "card_not_present": 0,
            "account_takeover": 1,
            "synthetic_identity": 2,
            "transaction_laundering": 3,
            "general": 4,
        }

        difficulty_map = {
            "easy": 0,
            "medium": 1,
            "hard": 2,
        }

        fraud_type = fraud_type_map.get(
            condition.get("fraud_type", "general"), 4
        )
        difficulty = difficulty_map.get(
            condition.get("difficulty", "medium"), 1
        )

        # Create one-hot-ish encoding
        cond_vector = torch.zeros(5, device=self.device)
        cond_vector[fraud_type % 5] = 1.0
        cond_vector[2] = difficulty / 2.0

        return cond_vector

    def generate(
        self,
        num_samples: int,
        condition: dict[str, Any] | None = None,
    ) -> list[Transaction]:
        """
        Generate conditioned synthetic fraud transactions.

        Args:
            num_samples: Number of samples to generate.
            condition: Conditioning parameters (fraud_type, difficulty).

        Returns:
            List of synthetic transactions.
        """
        self.generator.eval()
        self.condition_encoder.eval()

        with torch.no_grad():
            noise = self._generate_noise(num_samples)

            if condition:
                cond_vector = self._encode_condition(condition)
                cond_batch = cond_vector.unsqueeze(0).expand(num_samples, -1)
                cond_embedding = self.condition_encoder(cond_batch)
            else:
                cond_embedding = torch.zeros(
                    num_samples, self.condition_dim, device=self.device
                )

            fake_features = self.generator(noise, cond_embedding)

            if self._feature_mean is not None:
                fake_features = fake_features * self._feature_std + self._feature_mean

        transactions = self._features_to_transactions(
            fake_features.cpu().numpy(),
            condition,
        )

        return transactions
