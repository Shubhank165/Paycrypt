"""
Generative AI Module for Fraud Simulation.

Provides generative models for synthesizing realistic
fraud transactions for training and testing.
"""

from paycrypt.generative.fraud_diffusion import (
    DenoisingNetwork,
    FraudDiffusionModel,
    SinusoidalPositionEmbeddings,
)
from paycrypt.generative.fraud_gan import (
    ConditionalFraudGAN,
    Discriminator,
    FraudGAN,
    Generator,
)
from paycrypt.generative.synthesizer import (
    AttackSimulator,
    FraudDifficulty,
    FraudType,
    GenerativeModelType,
    QualityScorer,
    SynthesisConfig,
    SynthesisResult,
    TransactionSynthesizer,
)

__all__ = [
    # GAN components
    "Generator",
    "Discriminator",
    "FraudGAN",
    "ConditionalFraudGAN",
    # Diffusion components
    "SinusoidalPositionEmbeddings",
    "DenoisingNetwork",
    "FraudDiffusionModel",
    # Synthesizer
    "GenerativeModelType",
    "FraudDifficulty",
    "FraudType",
    "SynthesisConfig",
    "SynthesisResult",
    "QualityScorer",
    "TransactionSynthesizer",
    "AttackSimulator",
]
