"""
Event models for inter-agent communication.

These events flow through the event bus to coordinate agent activities.
"""

from datetime import datetime
from typing import Any, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from paycrypt.core.models import RiskDecision


class BaseEvent(BaseModel):
    """Base class for all events."""

    event_id: UUID = Field(default_factory=uuid4)
    event_type: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    source: str  # Agent or service that produced the event
    correlation_id: Optional[UUID] = None  # For tracing related events


class TransactionReceivedEvent(BaseEvent):
    """Event when a new transaction is received for scoring."""

    event_type: str = "transaction.received"
    transaction_id: UUID
    institution_id: str
    amount: float
    currency: str
    channel: str


class RiskAssessmentCompletedEvent(BaseEvent):
    """Event when risk assessment is completed."""

    event_type: str = "risk.assessment.completed"
    transaction_id: UUID
    risk_score: float
    decision: RiskDecision
    confidence: float
    model_version: str
    latency_ms: float


class FraudAlertEvent(BaseEvent):
    """Event when a high-risk transaction is detected."""

    event_type: str = "fraud.alert"
    transaction_id: UUID
    risk_score: float
    decision: RiskDecision
    alert_level: str  # "warning", "critical"
    requires_review: bool = False


class ExplanationGeneratedEvent(BaseEvent):
    """Event when an explanation is generated."""

    event_type: str = "explanation.generated"
    transaction_id: UUID
    explanation_id: UUID
    narrative_summary: str


class DriftDetectedEvent(BaseEvent):
    """Event when model drift is detected."""

    event_type: str = "drift.detected"
    model_version: str
    drift_type: str  # "concept", "feature", "prediction"
    drift_score: float
    severity: str  # "low", "medium", "high"
    recommended_action: str


class RetrainingRequestedEvent(BaseEvent):
    """Event requesting model retraining."""

    event_type: str = "retraining.requested"
    model_type: str
    reason: str
    priority: str  # "low", "normal", "high"
    requested_by: str  # Agent that requested retraining


class RetrainingCompletedEvent(BaseEvent):
    """Event when model retraining is completed."""

    event_type: str = "retraining.completed"
    model_type: str
    old_version: str
    new_version: str
    metrics: dict[str, float]
    federated_round: Optional[int] = None


class FederatedRoundStartedEvent(BaseEvent):
    """Event when a federated learning round starts."""

    event_type: str = "federated.round.started"
    round_number: int
    participating_clients: list[str]


class FederatedRoundCompletedEvent(BaseEvent):
    """Event when a federated learning round completes."""

    event_type: str = "federated.round.completed"
    round_number: int
    participating_clients: list[str]
    aggregated_metrics: dict[str, float]
    new_model_version: str


class SyntheticFraudGeneratedEvent(BaseEvent):
    """Event when synthetic fraud samples are generated."""

    event_type: str = "synthetic.fraud.generated"
    num_samples: int
    generator_version: str
    purpose: str  # "stress_test", "training_augmentation"


class ModelStressTestEvent(BaseEvent):
    """Event for model stress test results."""

    event_type: str = "model.stress_test"
    model_version: str
    test_type: str
    num_samples_tested: int
    detection_rate: float
    false_positive_rate: float
    vulnerabilities_found: list[str]


class AnalystQueryEvent(BaseEvent):
    """Event for analyst chat queries."""

    event_type: str = "analyst.query"
    query_id: UUID = Field(default_factory=uuid4)
    query_text: str
    transaction_id: Optional[UUID] = None
    context: dict[str, Any] = Field(default_factory=dict)


class AnalystResponseEvent(BaseEvent):
    """Event for analyst chat responses."""

    event_type: str = "analyst.response"
    query_id: UUID
    response_text: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = 1.0


class FeedbackReceivedEvent(BaseEvent):
    """Event when human feedback is received on a decision."""

    event_type: str = "feedback.received"
    transaction_id: UUID
    original_decision: RiskDecision
    correct_label: str  # "fraud", "legitimate"
    feedback_source: str  # "analyst", "customer", "chargeback"


# Event type registry for deserialization
EVENT_TYPE_REGISTRY: dict[str, type[BaseEvent]] = {
    "transaction.received": TransactionReceivedEvent,
    "risk.assessment.completed": RiskAssessmentCompletedEvent,
    "fraud.alert": FraudAlertEvent,
    "explanation.generated": ExplanationGeneratedEvent,
    "drift.detected": DriftDetectedEvent,
    "retraining.requested": RetrainingRequestedEvent,
    "retraining.completed": RetrainingCompletedEvent,
    "federated.round.started": FederatedRoundStartedEvent,
    "federated.round.completed": FederatedRoundCompletedEvent,
    "synthetic.fraud.generated": SyntheticFraudGeneratedEvent,
    "model.stress_test": ModelStressTestEvent,
    "analyst.query": AnalystQueryEvent,
    "analyst.response": AnalystResponseEvent,
    "feedback.received": FeedbackReceivedEvent,
}


def deserialize_event(data: dict[str, Any]) -> BaseEvent:
    """
    Deserialize an event from dictionary.

    Args:
        data: Event data dictionary.

    Returns:
        Typed event instance.

    Raises:
        ValueError: If event type is unknown.
    """
    event_type = data.get("event_type")
    if event_type not in EVENT_TYPE_REGISTRY:
        raise ValueError(f"Unknown event type: {event_type}")

    event_class = EVENT_TYPE_REGISTRY[event_type]
    return event_class(**data)
