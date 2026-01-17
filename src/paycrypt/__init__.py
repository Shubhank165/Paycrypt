"""
PayCrypt: Privacy-Preserving AI Platform for Payment Fraud Detection.

This platform combines federated learning, generative AI for fraud simulation,
and agentic AI for autonomous monitoring, adaptation, and explainability.

Features:
- Federated Learning across multiple financial institutions
- Generative AI for fraud simulation (GAN, Diffusion)
- Agentic AI for autonomous monitoring and adaptation
- Real-time transaction risk scoring (<150ms)
- GDPR/PCI-DSS compliant explanations and data handling
"""

__version__ = "1.0.0"
__author__ = "PayCrypt Team"

from paycrypt.core.config import settings
from paycrypt.core.models import Transaction, RiskAssessment, FraudExplanation

__all__ = [
    "settings",
    "__version__",
    "Transaction",
    "RiskAssessment",
    "FraudExplanation",
]

