"""
Transaction Synthesizer Module.

High-level interface for generating synthetic fraud transactions
using multiple generative models (GAN, Diffusion).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

import numpy as np
import torch

from paycrypt.core.logging import get_logger
from paycrypt.core.models import Transaction
from paycrypt.generative.fraud_diffusion import FraudDiffusionModel
from paycrypt.generative.fraud_gan import ConditionalFraudGAN, FraudGAN

logger = get_logger(__name__)


class GenerativeModelType(str, Enum):
    """Available generative model types."""

    GAN = "gan"
    CONDITIONAL_GAN = "conditional_gan"
    DIFFUSION = "diffusion"
    ENSEMBLE = "ensemble"


class FraudDifficulty(str, Enum):
    """Fraud detection difficulty levels."""

    EASY = "easy"  # Obvious fraud patterns
    MEDIUM = "medium"  # Standard evasion tactics
    HARD = "hard"  # Sophisticated, subtle patterns


class FraudType(str, Enum):
    """Types of fraud to simulate."""

    CARD_NOT_PRESENT = "card_not_present"
    ACCOUNT_TAKEOVER = "account_takeover"
    SYNTHETIC_IDENTITY = "synthetic_identity"
    TRANSACTION_LAUNDERING = "transaction_laundering"
    FIRST_PARTY_FRAUD = "first_party_fraud"
    FRIENDLY_FRAUD = "friendly_fraud"


@dataclass
class SynthesisConfig:
    """Configuration for transaction synthesis."""

    model_type: GenerativeModelType = GenerativeModelType.CONDITIONAL_GAN
    num_samples: int = 100
    fraud_type: FraudType | None = None
    difficulty: FraudDifficulty = FraudDifficulty.MEDIUM
    
    # Diversity settings
    temperature: float = 1.0
    noise_scale: float = 1.0
    
    # Constraints
    min_amount: float = 0.0
    max_amount: float = 100000.0
    time_range_hours: int = 24
    
    # Quality settings
    use_quality_filter: bool = True
    quality_threshold: float = 0.7
    
    # Interpolation
    interpolate: bool = False
    interpolation_steps: int = 10
    
    # Additional parameters
    extra_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SynthesisResult:
    """Result of transaction synthesis."""

    transactions: list[Transaction]
    generation_time_ms: float
    model_used: GenerativeModelType
    quality_scores: list[float]
    metadata: dict[str, Any]


class QualityScorer:
    """Score synthetic transaction quality and realism."""

    def __init__(self) -> None:
        """Initialize quality scorer."""
        self._valid_merchants = {
            "amazon.com",
            "walmart.com",
            "suspicious-merchant.net",
            "online-store.biz",
        }
        self._valid_countries = {"US", "GB", "DE", "FR", "JP", "CA", "AU"}
        self._valid_currencies = {"USD", "EUR", "GBP", "JPY", "CAD", "AUD"}

    def score_transaction(self, tx: Transaction) -> float:
        """
        Score a single transaction for quality.

        Args:
            tx: Transaction to score.

        Returns:
            Quality score between 0 and 1.
        """
        scores: list[float] = []

        # Amount validity
        if 0 < tx.amount < 1000000:
            scores.append(1.0)
        else:
            scores.append(0.3)

        # Currency validity
        if tx.currency in self._valid_currencies:
            scores.append(1.0)
        else:
            scores.append(0.5)

        # Country validity
        if tx.country_code in self._valid_countries:
            scores.append(1.0)
        else:
            scores.append(0.5)

        # Timestamp validity
        now = datetime.now(timezone.utc)
        if tx.timestamp <= now:
            scores.append(1.0)
        else:
            scores.append(0.2)

        # Device fingerprint presence
        if tx.device_fingerprint:
            scores.append(1.0)
        else:
            scores.append(0.6)

        return np.mean(scores).item()

    def score_batch(self, transactions: list[Transaction]) -> list[float]:
        """Score multiple transactions."""
        return [self.score_transaction(tx) for tx in transactions]


class TransactionSynthesizer:
    """
    High-level synthesizer for generating fraud transactions.

    Orchestrates multiple generative models and provides quality
    filtering, interpolation, and diversity controls.
    """

    def __init__(
        self,
        feature_dim: int = 45,
        latent_dim: int = 64,
        hidden_dim: int = 256,
    ) -> None:
        """
        Initialize synthesizer with generative models.

        Args:
            feature_dim: Transaction feature dimension.
            latent_dim: Latent space dimension.
            hidden_dim: Hidden layer dimension.
        """
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim

        # Initialize models
        self._gan: FraudGAN | None = None
        self._conditional_gan: ConditionalFraudGAN | None = None
        self._diffusion: FraudDiffusionModel | None = None

        self._quality_scorer = QualityScorer()

        # Model configs
        self._gan_config = {
            "feature_dim": feature_dim,
            "latent_dim": latent_dim,
            "hidden_dim": hidden_dim,
        }
        self._diffusion_config = {
            "feature_dim": feature_dim,
            "hidden_dim": hidden_dim,
        }

        logger.info("transaction_synthesizer_initialized")

    def _get_gan(self) -> FraudGAN:
        """Lazy load GAN model."""
        if self._gan is None:
            self._gan = FraudGAN(**self._gan_config)
        return self._gan

    def _get_conditional_gan(self) -> ConditionalFraudGAN:
        """Lazy load conditional GAN model."""
        if self._conditional_gan is None:
            self._conditional_gan = ConditionalFraudGAN(**self._gan_config)
        return self._conditional_gan

    def _get_diffusion(self) -> FraudDiffusionModel:
        """Lazy load diffusion model."""
        if self._diffusion is None:
            self._diffusion = FraudDiffusionModel(**self._diffusion_config)
        return self._diffusion

    def synthesize(self, config: SynthesisConfig) -> SynthesisResult:
        """
        Generate synthetic fraud transactions.

        Args:
            config: Synthesis configuration.

        Returns:
            Synthesis result with transactions and metadata.
        """
        start_time = datetime.now(timezone.utc)

        # Build condition dict
        condition = self._build_condition(config)

        # Generate based on model type
        if config.model_type == GenerativeModelType.GAN:
            transactions = self._generate_with_gan(config, condition)
        elif config.model_type == GenerativeModelType.CONDITIONAL_GAN:
            transactions = self._generate_with_conditional_gan(config, condition)
        elif config.model_type == GenerativeModelType.DIFFUSION:
            transactions = self._generate_with_diffusion(config, condition)
        elif config.model_type == GenerativeModelType.ENSEMBLE:
            transactions = self._generate_with_ensemble(config, condition)
        else:
            raise ValueError(f"Unknown model type: {config.model_type}")

        # Apply constraints
        transactions = self._apply_constraints(transactions, config)

        # Score quality
        quality_scores = self._quality_scorer.score_batch(transactions)

        # Filter by quality if enabled
        if config.use_quality_filter:
            filtered = [
                (tx, score)
                for tx, score in zip(transactions, quality_scores)
                if score >= config.quality_threshold
            ]
            if filtered:
                transactions, quality_scores = zip(*filtered)  # type: ignore
                transactions = list(transactions)
                quality_scores = list(quality_scores)

        end_time = datetime.now(timezone.utc)
        generation_time_ms = (end_time - start_time).total_seconds() * 1000

        result = SynthesisResult(
            transactions=transactions,
            generation_time_ms=generation_time_ms,
            model_used=config.model_type,
            quality_scores=quality_scores,
            metadata={
                "config": {
                    "num_samples": config.num_samples,
                    "difficulty": config.difficulty.value,
                    "fraud_type": config.fraud_type.value if config.fraud_type else None,
                },
                "filtered_count": len(transactions),
                "avg_quality": np.mean(quality_scores) if quality_scores else 0.0,
            },
        )

        logger.info(
            "synthesis_completed",
            model=config.model_type.value,
            num_generated=len(transactions),
            generation_time_ms=generation_time_ms,
        )

        return result

    def _build_condition(self, config: SynthesisConfig) -> dict[str, Any]:
        """Build condition dictionary from config."""
        condition: dict[str, Any] = {
            "difficulty": config.difficulty.value,
        }

        if config.fraud_type:
            condition["fraud_type"] = config.fraud_type.value

        condition.update(config.extra_params)

        return condition

    def _generate_with_gan(
        self,
        config: SynthesisConfig,
        condition: dict[str, Any],
    ) -> list[Transaction]:
        """Generate using basic GAN."""
        gan = self._get_gan()

        # Adjust latent noise
        z = torch.randn(config.num_samples, self.latent_dim) * config.noise_scale

        return gan.generate(
            num_samples=config.num_samples,
            condition=condition,
        )

    def _generate_with_conditional_gan(
        self,
        config: SynthesisConfig,
        condition: dict[str, Any],
    ) -> list[Transaction]:
        """Generate using conditional GAN."""
        cgan = self._get_conditional_gan()

        return cgan.generate(
            num_samples=config.num_samples,
            condition=condition,
        )

    def _generate_with_diffusion(
        self,
        config: SynthesisConfig,
        condition: dict[str, Any],
    ) -> list[Transaction]:
        """Generate using diffusion model."""
        diffusion = self._get_diffusion()

        return diffusion.generate(
            num_samples=config.num_samples,
            condition=condition,
        )

    def _generate_with_ensemble(
        self,
        config: SynthesisConfig,
        condition: dict[str, Any],
    ) -> list[Transaction]:
        """Generate using ensemble of models."""
        # Split samples across models
        n_gan = config.num_samples // 3
        n_diffusion = config.num_samples // 3
        n_cgan = config.num_samples - n_gan - n_diffusion

        transactions: list[Transaction] = []

        # GAN samples
        if n_gan > 0:
            gan = self._get_gan()
            transactions.extend(gan.generate(n_gan, condition))

        # Diffusion samples
        if n_diffusion > 0:
            diffusion = self._get_diffusion()
            transactions.extend(diffusion.generate(n_diffusion, condition))

        # Conditional GAN samples
        if n_cgan > 0:
            cgan = self._get_conditional_gan()
            transactions.extend(cgan.generate(n_cgan, condition))

        return transactions

    def _apply_constraints(
        self,
        transactions: list[Transaction],
        config: SynthesisConfig,
    ) -> list[Transaction]:
        """Apply constraints to generated transactions."""
        constrained: list[Transaction] = []

        for tx in transactions:
            # Clamp amount
            clamped_amount = np.clip(tx.amount, config.min_amount, config.max_amount)

            # Ensure valid timestamp
            now = datetime.now(timezone.utc)
            valid_timestamp = min(tx.timestamp, now)

            # Create new transaction with constraints applied
            constrained_tx = Transaction(
                transaction_id=tx.transaction_id,
                timestamp=valid_timestamp,
                amount=float(clamped_amount),
                currency=tx.currency,
                merchant_id=tx.merchant_id,
                merchant_category_code=tx.merchant_category_code,
                customer_id=tx.customer_id,
                card_id=tx.card_id,
                country_code=tx.country_code,
                is_online=tx.is_online,
                device_fingerprint=tx.device_fingerprint,
                ip_address=tx.ip_address,
                features=tx.features,
                is_fraud=tx.is_fraud,
            )
            constrained.append(constrained_tx)

        return constrained

    def interpolate_fraud_patterns(
        self,
        start_type: FraudType,
        end_type: FraudType,
        steps: int = 10,
    ) -> list[Transaction]:
        """
        Generate interpolated transactions between fraud types.

        Useful for understanding fraud pattern transitions.

        Args:
            start_type: Starting fraud type.
            end_type: Ending fraud type.
            steps: Number of interpolation steps.

        Returns:
            Interpolated transactions.
        """
        cgan = self._get_conditional_gan()

        # Get latent representations
        z = torch.randn(1, self.latent_dim, device=cgan.device)

        # Create condition interpolations
        start_cond = cgan._encode_condition({"fraud_type": start_type.value}, 1)
        end_cond = cgan._encode_condition({"fraud_type": end_type.value}, 1)

        transactions: list[Transaction] = []

        for i in range(steps):
            alpha = i / (steps - 1)
            interpolated_cond = (1 - alpha) * start_cond + alpha * end_cond

            # Generate with interpolated condition
            with torch.no_grad():
                features = cgan.generator(z, interpolated_cond)

            # Convert to transaction
            tx_features = features.cpu().numpy()
            tx = cgan._features_to_transactions(tx_features, {"step": i})[0]
            transactions.append(tx)

        logger.info(
            "interpolation_completed",
            start_type=start_type.value,
            end_type=end_type.value,
            steps=steps,
        )

        return transactions

    def train(
        self,
        fraud_samples: list[Transaction],
        epochs: int = 100,
        batch_size: int = 32,
        model_types: list[GenerativeModelType] | None = None,
    ) -> dict[str, list[dict[str, float]]]:
        """
        Train generative models on real fraud samples.

        Args:
            fraud_samples: Real fraud transactions for training.
            epochs: Number of training epochs.
            batch_size: Training batch size.
            model_types: Which models to train.

        Returns:
            Training history for each model.
        """
        if model_types is None:
            model_types = [
                GenerativeModelType.GAN,
                GenerativeModelType.CONDITIONAL_GAN,
                GenerativeModelType.DIFFUSION,
            ]

        history: dict[str, list[dict[str, float]]] = {}

        for model_type in model_types:
            model_history: list[dict[str, float]] = []

            for epoch in range(epochs):
                # Sample batch
                indices = np.random.choice(
                    len(fraud_samples),
                    min(batch_size, len(fraud_samples)),
                    replace=False,
                )
                batch = [fraud_samples[i] for i in indices]

                if model_type == GenerativeModelType.GAN:
                    metrics = self._get_gan().train_step(batch)
                elif model_type == GenerativeModelType.CONDITIONAL_GAN:
                    metrics = self._get_conditional_gan().train_step(batch)
                elif model_type == GenerativeModelType.DIFFUSION:
                    metrics = self._get_diffusion().train_step(batch)
                else:
                    continue

                model_history.append(metrics)

                if (epoch + 1) % 10 == 0:
                    logger.info(
                        "training_progress",
                        model=model_type.value,
                        epoch=epoch + 1,
                        metrics=metrics,
                    )

            history[model_type.value] = model_history

        return history

    def get_model_states(self) -> dict[str, dict[str, Any]]:
        """Get state dictionaries for all models."""
        states: dict[str, dict[str, Any]] = {}

        if self._gan is not None:
            states["gan"] = self._gan.get_state_dict()

        if self._conditional_gan is not None:
            states["conditional_gan"] = self._conditional_gan.get_state_dict()

        if self._diffusion is not None:
            states["diffusion"] = self._diffusion.get_state_dict()

        return states

    def load_model_states(self, states: dict[str, dict[str, Any]]) -> None:
        """Load state dictionaries for models."""
        if "gan" in states:
            self._get_gan().load_state_dict(states["gan"])

        if "conditional_gan" in states:
            self._get_conditional_gan().load_state_dict(states["conditional_gan"])

        if "diffusion" in states:
            self._get_diffusion().load_state_dict(states["diffusion"])


class AttackSimulator:
    """
    Simulate coordinated fraud attacks using synthetic transactions.

    Generates realistic attack scenarios for stress testing.
    """

    def __init__(self, synthesizer: TransactionSynthesizer) -> None:
        """
        Initialize attack simulator.

        Args:
            synthesizer: Transaction synthesizer to use.
        """
        self.synthesizer = synthesizer
        logger.info("attack_simulator_initialized")

    def simulate_burst_attack(
        self,
        transactions_per_minute: int = 100,
        duration_minutes: int = 5,
        fraud_type: FraudType = FraudType.CARD_NOT_PRESENT,
    ) -> list[Transaction]:
        """
        Simulate a burst fraud attack.

        Args:
            transactions_per_minute: Attack intensity.
            duration_minutes: Attack duration.
            fraud_type: Type of fraud to simulate.

        Returns:
            Attack transactions.
        """
        total_transactions = transactions_per_minute * duration_minutes

        config = SynthesisConfig(
            model_type=GenerativeModelType.CONDITIONAL_GAN,
            num_samples=total_transactions,
            fraud_type=fraud_type,
            difficulty=FraudDifficulty.MEDIUM,
        )

        result = self.synthesizer.synthesize(config)

        # Distribute timestamps across attack window
        now = datetime.now(timezone.utc)
        distributed: list[Transaction] = []

        for i, tx in enumerate(result.transactions):
            # Calculate offset in seconds
            offset_seconds = (i / transactions_per_minute) * 60

            distributed_tx = Transaction(
                transaction_id=tx.transaction_id,
                timestamp=now.replace(
                    second=int(offset_seconds % 60),
                    minute=now.minute + int(offset_seconds // 60),
                ),
                amount=tx.amount,
                currency=tx.currency,
                merchant_id=tx.merchant_id,
                merchant_category_code=tx.merchant_category_code,
                customer_id=tx.customer_id,
                card_id=tx.card_id,
                country_code=tx.country_code,
                is_online=tx.is_online,
                device_fingerprint=tx.device_fingerprint,
                ip_address=tx.ip_address,
                features=tx.features,
                is_fraud=tx.is_fraud,
            )
            distributed.append(distributed_tx)

        logger.info(
            "burst_attack_simulated",
            total_transactions=len(distributed),
            duration_minutes=duration_minutes,
        )

        return distributed

    def simulate_low_and_slow_attack(
        self,
        total_transactions: int = 50,
        spread_hours: int = 24,
        fraud_type: FraudType = FraudType.ACCOUNT_TAKEOVER,
    ) -> list[Transaction]:
        """
        Simulate a low-and-slow fraud attack.

        Generates sparse, hard-to-detect fraud transactions.

        Args:
            total_transactions: Number of fraud transactions.
            spread_hours: Time window to spread across.
            fraud_type: Type of fraud.

        Returns:
            Attack transactions.
        """
        config = SynthesisConfig(
            model_type=GenerativeModelType.CONDITIONAL_GAN,
            num_samples=total_transactions,
            fraud_type=fraud_type,
            difficulty=FraudDifficulty.HARD,
        )

        result = self.synthesizer.synthesize(config)

        # Randomly distribute across time window
        now = datetime.now(timezone.utc)
        distributed: list[Transaction] = []

        for tx in result.transactions:
            offset_seconds = np.random.randint(0, spread_hours * 3600)
            offset_hours = offset_seconds // 3600
            offset_minutes = (offset_seconds % 3600) // 60

            distributed_tx = Transaction(
                transaction_id=str(uuid4()),
                timestamp=now.replace(
                    hour=(now.hour + offset_hours) % 24,
                    minute=offset_minutes,
                ),
                amount=tx.amount,
                currency=tx.currency,
                merchant_id=tx.merchant_id,
                merchant_category_code=tx.merchant_category_code,
                customer_id=tx.customer_id,
                card_id=tx.card_id,
                country_code=tx.country_code,
                is_online=tx.is_online,
                device_fingerprint=tx.device_fingerprint,
                ip_address=tx.ip_address,
                features=tx.features,
                is_fraud=tx.is_fraud,
            )
            distributed.append(distributed_tx)

        logger.info(
            "low_and_slow_attack_simulated",
            total_transactions=len(distributed),
            spread_hours=spread_hours,
        )

        return distributed

    def simulate_coordinated_ring(
        self,
        ring_size: int = 10,
        transactions_per_member: int = 5,
        fraud_type: FraudType = FraudType.TRANSACTION_LAUNDERING,
    ) -> list[Transaction]:
        """
        Simulate a coordinated fraud ring.

        Generates linked transactions across multiple accounts.

        Args:
            ring_size: Number of participants in the ring.
            transactions_per_member: Transactions per participant.
            fraud_type: Type of fraud.

        Returns:
            Ring transactions.
        """
        all_transactions: list[Transaction] = []

        # Generate customer IDs for the ring
        ring_customers = [str(uuid4()) for _ in range(ring_size)]

        for i, customer_id in enumerate(ring_customers):
            config = SynthesisConfig(
                model_type=GenerativeModelType.CONDITIONAL_GAN,
                num_samples=transactions_per_member,
                fraud_type=fraud_type,
                difficulty=FraudDifficulty.HARD,
                extra_params={"ring_member": i},
            )

            result = self.synthesizer.synthesize(config)

            # Assign to ring customer
            for tx in result.transactions:
                ring_tx = Transaction(
                    transaction_id=str(uuid4()),
                    timestamp=tx.timestamp,
                    amount=tx.amount,
                    currency=tx.currency,
                    merchant_id=tx.merchant_id,
                    merchant_category_code=tx.merchant_category_code,
                    customer_id=customer_id,
                    card_id=f"ring_card_{i}_{uuid4().hex[:8]}",
                    country_code=tx.country_code,
                    is_online=tx.is_online,
                    device_fingerprint=tx.device_fingerprint,
                    ip_address=tx.ip_address,
                    features={**(tx.features or {}), "ring_id": ring_customers},
                    is_fraud=True,
                )
                all_transactions.append(ring_tx)

        logger.info(
            "coordinated_ring_simulated",
            ring_size=ring_size,
            total_transactions=len(all_transactions),
        )

        return all_transactions
