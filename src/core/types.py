"""
Core Type Definitions

This module defines all core data types used throughout the PayCrypt platform.
These types ensure consistency and type safety across all components.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID, uuid4


class RiskLevel(str, Enum):
    """Transaction risk classification levels."""
    
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DecisionAction(str, Enum):
    """Actions taken based on risk assessment."""
    
    ALLOW = "allow"
    STEP_UP = "step_up"  # Require additional verification
    BLOCK = "block"
    MANUAL_REVIEW = "manual_review"


class DecisionType(str, Enum):
    """Fraud decision types for inference."""
    
    ALLOW = "allow"
    REVIEW = "review"
    CHALLENGE = "challenge"
    BLOCK = "block"


class ModelStatus(str, Enum):
    """Federated model lifecycle status."""
    
    TRAINING = "training"
    VALIDATING = "validating"
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    ARCHIVED = "archived"


class EventType(str, Enum):
    """Event types for the event bus."""
    
    TRANSACTION_RECEIVED = "transaction.received"
    TRANSACTION_SCORED = "transaction.scored"
    FRAUD_DETECTED = "fraud.detected"
    MODEL_UPDATED = "model.updated"
    DRIFT_DETECTED = "drift.detected"
    TRAINING_REQUESTED = "training.requested"
    EXPLANATION_GENERATED = "explanation.generated"
    AGENT_ACTION = "agent.action"


@dataclass
class Transaction:
    """
    Represents a financial transaction for fraud detection.
    
    Note: PII fields are masked/pseudonymized. Raw identifiers
    are never stored or transmitted.
    """
    
    transaction_id: str
    masked_account_id: str  # Pseudonymized account identifier
    masked_merchant_id: str  # Pseudonymized merchant identifier
    amount: float
    currency: str
    merchant_category_code: str
    timestamp: datetime
    channel: str  # online, pos, atm, etc.
    country_code: str
    
    # Derived features (computed locally, privacy-safe)
    velocity_1h: float = 0.0  # Transaction count in last hour
    velocity_24h: float = 0.0  # Transaction count in last 24 hours
    amount_zscore: float = 0.0  # Amount z-score for account
    distance_from_last: Optional[float] = None  # Geo distance
    time_since_last: Optional[float] = None  # Seconds since last txn
    
    # Additional feature vector (model-ready)
    feature_vector: Optional[list[float]] = None
    
    # Metadata
    institution_id: str = ""
    ingestion_timestamp: datetime = field(default_factory=datetime.utcnow)
    
    def __post_init__(self) -> None:
        """Validate transaction data."""
        if self.amount < 0:
            raise ValueError("Transaction amount cannot be negative")


@dataclass
class RiskScore:
    """
    Risk assessment result for a transaction.
    """
    
    transaction_id: str
    score: float  # 0.0 to 1.0, higher = more suspicious
    risk_level: RiskLevel
    decision: DecisionAction
    confidence: float  # Model confidence in the prediction
    
    # Contributing factors (feature importance)
    top_factors: list[dict[str, Any]] = field(default_factory=list)
    
    # Timing
    inference_latency_ms: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    # Model version used
    model_version: str = ""
    
    @classmethod
    def from_prediction(
        cls,
        transaction_id: str,
        fraud_probability: float,
        confidence: float,
        model_version: str,
        latency_ms: float,
    ) -> RiskScore:
        """Create RiskScore from model prediction."""
        # Determine risk level based on probability thresholds
        if fraud_probability < 0.3:
            risk_level = RiskLevel.LOW
            decision = DecisionAction.ALLOW
        elif fraud_probability < 0.6:
            risk_level = RiskLevel.MEDIUM
            decision = DecisionAction.STEP_UP
        elif fraud_probability < 0.85:
            risk_level = RiskLevel.HIGH
            decision = DecisionAction.MANUAL_REVIEW
        else:
            risk_level = RiskLevel.CRITICAL
            decision = DecisionAction.BLOCK
        
        return cls(
            transaction_id=transaction_id,
            score=fraud_probability,
            risk_level=risk_level,
            decision=decision,
            confidence=confidence,
            inference_latency_ms=latency_ms,
            model_version=model_version,
        )


@dataclass
class ModelUpdate:
    """
    Represents model weight updates for federated learning.
    """
    
    update_id: str = field(default_factory=lambda: str(uuid4()))
    institution_id: str = ""
    round_number: int = 0
    
    # Model weights (may be encrypted)
    weights: Optional[list[Any]] = None
    encrypted_weights: Optional[bytes] = None
    is_encrypted: bool = False
    
    # Training metrics
    local_samples: int = 0
    local_loss: float = 0.0
    local_accuracy: float = 0.0
    
    # Metadata
    model_architecture: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Explanation:
    """
    SHAP-based explanation for a fraud prediction.
    Compliant with GDPR right to explanation requirements.
    """
    
    explanation_id: str = field(default_factory=lambda: str(uuid4()))
    transaction_id: str = ""
    
    # SHAP values per feature
    feature_contributions: dict[str, float] = field(default_factory=dict)
    base_value: float = 0.0  # Expected model output
    
    # Human-readable explanation
    narrative: str = ""
    
    # Regulatory compliance
    gdpr_compliant: bool = True
    pci_dss_compliant: bool = True
    
    # Audit trail
    generated_at: datetime = field(default_factory=datetime.utcnow)
    model_version: str = ""
    explanation_version: str = "1.0"


@dataclass
class AuditLog:
    """
    Immutable audit log entry for compliance and traceability.
    """
    
    log_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    # Event details
    event_type: str = ""
    action: str = ""
    entity_type: str = ""  # transaction, model, agent, etc.
    entity_id: str = ""
    
    # Actor (system or masked user ID)
    actor_type: str = ""  # system, agent, user
    actor_id: str = ""
    
    # Details (must not contain PII)
    details: dict[str, Any] = field(default_factory=dict)
    
    # Hash for integrity verification
    integrity_hash: Optional[str] = None


@dataclass
class FederatedRound:
    """
    Represents a single federated learning round.
    """
    
    round_id: str = field(default_factory=lambda: str(uuid4()))
    round_number: int = 0
    
    # Participating institutions
    participants: list[str] = field(default_factory=list)
    
    # Aggregation results
    aggregated_weights: Optional[list[Any]] = None
    
    # Metrics
    avg_loss: float = 0.0
    avg_accuracy: float = 0.0
    total_samples: int = 0
    
    # Timing
    started_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    
    # Status
    status: str = "pending"  # pending, in_progress, completed, failed


@dataclass
class DriftReport:
    """
    Report on model or data drift detection.
    """
    
    report_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    # Drift indicators
    feature_drift_scores: dict[str, float] = field(default_factory=dict)
    prediction_drift_score: float = 0.0
    
    # Thresholds
    drift_detected: bool = False
    severity: str = "low"  # low, medium, high
    
    # Recommendations
    recommended_action: str = ""  # retrain, investigate, none
    
    # Context
    window_start: Optional[datetime] = None
    window_end: Optional[datetime] = None
    sample_size: int = 0


@dataclass
class SyntheticTransaction:
    """
    Synthetic transaction generated by the Fraud GAN.
    Used for stress testing and model validation.
    """
    
    synthetic_id: str = field(default_factory=lambda: str(uuid4()))
    
    # Generated features
    feature_vector: list[float] = field(default_factory=list)
    
    # Generation context
    fraud_type: str = ""  # card_not_present, account_takeover, etc.
    generation_method: str = "conditional_gan"
    
    # Quality metrics
    discriminator_score: float = 0.0  # How realistic
    novelty_score: float = 0.0  # How different from training data
    
    # Metadata
    generated_at: datetime = field(default_factory=datetime.utcnow)
    generator_version: str = ""
