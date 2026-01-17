"""
Core domain models for PayCrypt.

These models represent the fundamental entities in the fraud detection system.
"""

from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


class TransactionType(str, Enum):
    """Types of financial transactions."""

    PURCHASE = "purchase"
    WITHDRAWAL = "withdrawal"
    TRANSFER = "transfer"
    REFUND = "refund"
    PAYMENT = "payment"
    DEPOSIT = "deposit"


class TransactionChannel(str, Enum):
    """Channels through which transactions occur."""

    ONLINE = "online"
    POS = "pos"
    ATM = "atm"
    MOBILE = "mobile"
    BRANCH = "branch"


class RiskDecision(str, Enum):
    """Risk-based decisions for transactions."""

    ALLOW = "allow"
    STEP_UP = "step_up"  # Requires additional authentication
    BLOCK = "block"
    REVIEW = "review"  # Manual review required


class FraudLabel(str, Enum):
    """Ground truth fraud labels."""

    LEGITIMATE = "legitimate"
    FRAUD = "fraud"
    UNKNOWN = "unknown"


class Transaction(BaseModel):
    """
    Core transaction model.

    Contains all fields needed for fraud detection while
    supporting PII masking for compliance.
    """

    transaction_id: UUID = Field(default_factory=uuid4)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    amount: Decimal = Field(..., ge=0)
    currency: str = Field(default="USD", max_length=3)
    transaction_type: TransactionType
    channel: TransactionChannel

    # Masked identifiers (never store raw PII)
    merchant_id_hash: str = Field(..., description="Hashed merchant identifier")
    customer_id_hash: str = Field(..., description="Hashed customer identifier")
    card_id_hash: str = Field(..., description="Hashed card/account identifier")

    # Location (anonymized)
    merchant_country: str = Field(..., max_length=2)
    merchant_mcc: str = Field(..., max_length=4, description="Merchant Category Code")

    # Device fingerprint (hashed)
    device_fingerprint_hash: Optional[str] = None

    # Behavioral features (computed, no PII)
    hour_of_day: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    is_weekend: bool = False
    is_international: bool = False

    # Aggregated features (computed from historical data)
    customer_avg_transaction_amount_7d: Optional[float] = None
    customer_transaction_count_24h: Optional[int] = None
    customer_unique_merchants_7d: Optional[int] = None
    merchant_fraud_rate_30d: Optional[float] = None
    velocity_last_hour: Optional[int] = None

    # Labels and feedback
    fraud_label: FraudLabel = FraudLabel.UNKNOWN
    risk_decision: Optional[RiskDecision] = None
    risk_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    # Metadata
    institution_id: str
    received_at: datetime = Field(default_factory=datetime.utcnow)

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, v: str) -> str:
        """Ensure currency is uppercase."""
        return v.upper()

    class Config:
        """Pydantic configuration."""

        json_encoders = {
            Decimal: lambda v: float(v),
            datetime: lambda v: v.isoformat(),
            UUID: lambda v: str(v),
        }


class RiskAssessment(BaseModel):
    """
    Risk assessment result for a transaction.

    Contains the risk score, decision, and contributing factors.
    """

    transaction_id: UUID
    risk_score: float = Field(..., ge=0.0, le=1.0)
    decision: RiskDecision
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_version: str
    inference_latency_ms: float

    # Top contributing features
    top_risk_factors: list[dict[str, float]] = Field(default_factory=list)

    # Timestamps
    assessed_at: datetime = Field(default_factory=datetime.utcnow)

    # Audit trail
    explanation_id: Optional[UUID] = None


class FraudExplanation(BaseModel):
    """
    SHAP-based explanation for a fraud prediction.

    Designed to be regulator-friendly (GDPR/PCI-DSS compliant).
    """

    explanation_id: UUID = Field(default_factory=uuid4)
    transaction_id: UUID
    risk_assessment_id: Optional[UUID] = None

    # SHAP values per feature
    feature_contributions: dict[str, float] = Field(default_factory=dict)
    base_value: float = 0.0
    output_value: float = 0.0

    # Human-readable narrative
    narrative: str = ""
    regulatory_summary: str = ""

    # Model information
    model_version: str
    explanation_method: str = "shap"

    # Timestamps
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Retention
    expires_at: Optional[datetime] = None


class ModelMetadata(BaseModel):
    """
    Metadata for a trained model version.

    Used in the federated learning model registry.
    """

    model_id: UUID = Field(default_factory=uuid4)
    version: str
    model_type: str  # e.g., "fraud_classifier", "fraud_generator"
    architecture: str  # e.g., "transformer", "gbdt", "gan"

    # Training metadata
    federated_round: Optional[int] = None
    participating_institutions: list[str] = Field(default_factory=list)
    training_samples: int = 0
    training_started_at: Optional[datetime] = None
    training_completed_at: Optional[datetime] = None

    # Performance metrics
    metrics: dict[str, float] = Field(default_factory=dict)

    # Storage
    artifact_path: str = ""
    checksum: str = ""

    # Status
    is_active: bool = False
    created_at: datetime = Field(default_factory=datetime.utcnow)


class DriftMetrics(BaseModel):
    """
    Model drift detection metrics.

    Tracks concept drift and data drift over time.
    """

    metric_id: UUID = Field(default_factory=uuid4)
    model_version: str

    # Drift scores
    feature_drift_score: float = 0.0
    prediction_drift_score: float = 0.0
    concept_drift_score: float = 0.0

    # Performance degradation
    false_positive_rate_change: float = 0.0
    false_negative_rate_change: float = 0.0

    # Window information
    window_start: datetime
    window_end: datetime
    sample_count: int = 0

    # Alerts
    drift_detected: bool = False
    requires_retraining: bool = False

    # Timestamps
    computed_at: datetime = Field(default_factory=datetime.utcnow)


class AuditLogEntry(BaseModel):
    """
    Audit log entry for compliance.

    Tracks all model decisions and explanations.
    """

    log_id: UUID = Field(default_factory=uuid4)
    event_type: str
    transaction_id: Optional[UUID] = None
    institution_id: str

    # Actor information (system or user)
    actor_type: str  # "system", "agent", "user"
    actor_id: str

    # Event details (no PII)
    action: str
    resource_type: str
    resource_id: Optional[str] = None

    # Decision trail
    decision: Optional[str] = None
    risk_score: Optional[float] = None
    model_version: Optional[str] = None

    # Additional context
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Timestamps
    occurred_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
