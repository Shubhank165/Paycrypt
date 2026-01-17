"""
Transaction Feature Encoder.

Encodes transaction data into feature tensors for model input.
Handles categorical encoding, numerical normalization, and feature engineering.
"""

from typing import Any

import numpy as np
import torch
from torch import nn

from paycrypt.core.interfaces import IFeatureEncoder
from paycrypt.core.logging import get_logger
from paycrypt.core.models import Transaction, TransactionChannel, TransactionType

logger = get_logger(__name__)


class TransactionFeatureEncoder(IFeatureEncoder):
    """
    Encodes transactions into feature tensors.

    Features include:
    - Numerical: amount, velocity, aggregates
    - Categorical: transaction type, channel, country, MCC
    - Temporal: hour, day of week, weekend flag
    - Behavioral: deviation from patterns
    """

    # Categorical mappings
    TRANSACTION_TYPES = list(TransactionType)
    CHANNELS = list(TransactionChannel)

    # Feature dimensions
    NUM_NUMERICAL_FEATURES = 10
    NUM_CATEGORICAL_FEATURES = 4
    EMBEDDING_DIM = 8

    def __init__(
        self,
        amount_mean: float = 100.0,
        amount_std: float = 500.0,
        country_vocab_size: int = 250,
        mcc_vocab_size: int = 1000,
    ) -> None:
        """
        Initialize the feature encoder.

        Args:
            amount_mean: Mean transaction amount for normalization.
            amount_std: Std of transaction amount for normalization.
            country_vocab_size: Number of unique countries.
            mcc_vocab_size: Number of unique MCC codes.
        """
        self.amount_mean = amount_mean
        self.amount_std = amount_std
        self.country_vocab_size = country_vocab_size
        self.mcc_vocab_size = mcc_vocab_size

        # Country and MCC hash mappings
        self._country_hash: dict[str, int] = {}
        self._mcc_hash: dict[str, int] = {}

        # Embedding layers for categorical features
        self.type_embedding = nn.Embedding(len(self.TRANSACTION_TYPES), self.EMBEDDING_DIM)
        self.channel_embedding = nn.Embedding(len(self.CHANNELS), self.EMBEDDING_DIM)
        self.country_embedding = nn.Embedding(country_vocab_size, self.EMBEDDING_DIM)
        self.mcc_embedding = nn.Embedding(mcc_vocab_size, self.EMBEDDING_DIM)

        self._feature_names = self._build_feature_names()

        logger.info(
            "encoder_initialized",
            num_features=self.get_output_dim(),
        )

    def _build_feature_names(self) -> list[str]:
        """Build ordered list of feature names."""
        names = [
            # Numerical features
            "amount_normalized",
            "amount_log",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
            "is_weekend",
            "is_international",
            "velocity_last_hour",
            "transaction_count_24h",
            # Categorical embeddings (each has EMBEDDING_DIM dimensions)
            *[f"type_emb_{i}" for i in range(self.EMBEDDING_DIM)],
            *[f"channel_emb_{i}" for i in range(self.EMBEDDING_DIM)],
            *[f"country_emb_{i}" for i in range(self.EMBEDDING_DIM)],
            *[f"mcc_emb_{i}" for i in range(self.EMBEDDING_DIM)],
            # Aggregated features
            "avg_amount_ratio_7d",
            "unique_merchants_7d",
            "merchant_fraud_rate_30d",
        ]
        return names

    def get_feature_names(self) -> list[str]:
        """Get ordered list of feature names."""
        return self._feature_names

    def get_output_dim(self) -> int:
        """Get the output feature dimension."""
        return (
            self.NUM_NUMERICAL_FEATURES
            + self.NUM_CATEGORICAL_FEATURES * self.EMBEDDING_DIM
            + 3  # Additional aggregate features
        )

    def _hash_country(self, country: str) -> int:
        """Get consistent hash for country code."""
        if country not in self._country_hash:
            self._country_hash[country] = hash(country) % self.country_vocab_size
        return self._country_hash[country]

    def _hash_mcc(self, mcc: str) -> int:
        """Get consistent hash for MCC code."""
        if mcc not in self._mcc_hash:
            self._mcc_hash[mcc] = hash(mcc) % self.mcc_vocab_size
        return self._mcc_hash[mcc]

    def _encode_numerical(self, transaction: Transaction) -> torch.Tensor:
        """Encode numerical features."""
        amount = float(transaction.amount)

        features = [
            # Normalized amount
            (amount - self.amount_mean) / (self.amount_std + 1e-8),
            # Log amount (for scale invariance)
            np.log1p(amount),
            # Cyclical hour encoding
            np.sin(2 * np.pi * transaction.hour_of_day / 24),
            np.cos(2 * np.pi * transaction.hour_of_day / 24),
            # Cyclical day encoding
            np.sin(2 * np.pi * transaction.day_of_week / 7),
            np.cos(2 * np.pi * transaction.day_of_week / 7),
            # Binary flags
            float(transaction.is_weekend),
            float(transaction.is_international),
            # Velocity features
            float(transaction.velocity_last_hour or 0) / 10.0,
            float(transaction.customer_transaction_count_24h or 0) / 20.0,
        ]

        return torch.tensor(features, dtype=torch.float32)

    def _encode_categorical(self, transaction: Transaction) -> dict[str, torch.Tensor]:
        """Encode categorical features as indices for embedding lookup."""
        return {
            "type": torch.tensor([self.TRANSACTION_TYPES.index(transaction.transaction_type)]),
            "channel": torch.tensor([self.CHANNELS.index(transaction.channel)]),
            "country": torch.tensor([self._hash_country(transaction.merchant_country)]),
            "mcc": torch.tensor([self._hash_mcc(transaction.merchant_mcc)]),
        }

    def _encode_aggregates(self, transaction: Transaction) -> torch.Tensor:
        """Encode aggregated behavioral features."""
        # Ratio of current amount to 7-day average
        avg_7d = transaction.customer_avg_transaction_amount_7d or self.amount_mean
        amount_ratio = float(transaction.amount) / (avg_7d + 1e-8)

        features = [
            min(amount_ratio, 10.0) / 10.0,  # Clipped and normalized
            float(transaction.customer_unique_merchants_7d or 0) / 50.0,
            float(transaction.merchant_fraud_rate_30d or 0),
        ]

        return torch.tensor(features, dtype=torch.float32)

    def encode(self, transaction: Transaction) -> torch.Tensor:
        """
        Encode a single transaction into a feature tensor.

        Args:
            transaction: Transaction to encode.

        Returns:
            Feature tensor of shape (num_features,).
        """
        # Numerical features
        numerical = self._encode_numerical(transaction)

        # Categorical features (embedded)
        categorical = self._encode_categorical(transaction)
        type_emb = self.type_embedding(categorical["type"]).squeeze(0)
        channel_emb = self.channel_embedding(categorical["channel"]).squeeze(0)
        country_emb = self.country_embedding(categorical["country"]).squeeze(0)
        mcc_emb = self.mcc_embedding(categorical["mcc"]).squeeze(0)

        # Aggregate features
        aggregates = self._encode_aggregates(transaction)

        # Concatenate all features
        features = torch.cat([
            numerical,
            type_emb,
            channel_emb,
            country_emb,
            mcc_emb,
            aggregates,
        ])

        return features

    def encode_batch(self, transactions: list[Transaction]) -> torch.Tensor:
        """
        Encode multiple transactions.

        Args:
            transactions: List of transactions to encode.

        Returns:
            Batched feature tensor of shape (batch_size, num_features).
        """
        if not transactions:
            return torch.empty(0, self.get_output_dim())

        encoded = [self.encode(t) for t in transactions]
        return torch.stack(encoded)

    def get_state_dict(self) -> dict[str, Any]:
        """Get encoder state for serialization."""
        return {
            "amount_mean": self.amount_mean,
            "amount_std": self.amount_std,
            "type_embedding": self.type_embedding.state_dict(),
            "channel_embedding": self.channel_embedding.state_dict(),
            "country_embedding": self.country_embedding.state_dict(),
            "mcc_embedding": self.mcc_embedding.state_dict(),
            "country_hash": self._country_hash,
            "mcc_hash": self._mcc_hash,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load encoder state from serialization."""
        self.amount_mean = state_dict["amount_mean"]
        self.amount_std = state_dict["amount_std"]
        self.type_embedding.load_state_dict(state_dict["type_embedding"])
        self.channel_embedding.load_state_dict(state_dict["channel_embedding"])
        self.country_embedding.load_state_dict(state_dict["country_embedding"])
        self.mcc_embedding.load_state_dict(state_dict["mcc_embedding"])
        self._country_hash = state_dict.get("country_hash", {})
        self._mcc_hash = state_dict.get("mcc_hash", {})


class SequenceFeatureEncoder(TransactionFeatureEncoder):
    """
    Encodes sequences of transactions for sequence models.

    Useful for RNN/Transformer-based fraud detection that
    considers transaction history.
    """

    def __init__(
        self,
        sequence_length: int = 10,
        **kwargs: Any,
    ) -> None:
        """
        Initialize sequence encoder.

        Args:
            sequence_length: Number of historical transactions to encode.
            **kwargs: Arguments for base encoder.
        """
        super().__init__(**kwargs)
        self.sequence_length = sequence_length

    def encode_sequence(
        self,
        transactions: list[Transaction],
        pad: bool = True,
    ) -> torch.Tensor:
        """
        Encode a sequence of transactions.

        Args:
            transactions: List of transactions (newest last).
            pad: Whether to pad to sequence_length.

        Returns:
            Tensor of shape (sequence_length, num_features).
        """
        # Encode each transaction
        encoded = self.encode_batch(transactions[-self.sequence_length:])

        if pad and len(transactions) < self.sequence_length:
            # Pad with zeros at the beginning
            padding_size = self.sequence_length - len(transactions)
            padding = torch.zeros(padding_size, self.get_output_dim())
            encoded = torch.cat([padding, encoded])

        return encoded

    def encode_sequences_batch(
        self,
        sequences: list[list[Transaction]],
    ) -> torch.Tensor:
        """
        Encode multiple transaction sequences.

        Args:
            sequences: List of transaction sequences.

        Returns:
            Tensor of shape (batch_size, sequence_length, num_features).
        """
        encoded = [self.encode_sequence(seq) for seq in sequences]
        return torch.stack(encoded)
