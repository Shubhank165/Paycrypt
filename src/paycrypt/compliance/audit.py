"""
Audit Logging for Compliance.

Immutable audit trail for GDPR/PCI-DSS compliance.
"""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from paycrypt.core.interfaces import IAuditLogger
from paycrypt.core.logging import get_logger
from paycrypt.core.models import AuditLogEntry

logger = get_logger(__name__)


class AuditEventType(str, Enum):
    """Types of auditable events."""

    # Data access
    DATA_ACCESS = "data_access"
    DATA_EXPORT = "data_export"
    DATA_DELETE = "data_delete"

    # Model operations
    MODEL_INFERENCE = "model_inference"
    MODEL_TRAIN = "model_train"
    MODEL_DEPLOY = "model_deploy"

    # Risk decisions
    RISK_DECISION = "risk_decision"
    DECISION_OVERRIDE = "decision_override"

    # User actions
    USER_LOGIN = "user_login"
    USER_LOGOUT = "user_logout"
    USER_ACTION = "user_action"

    # System events
    SYSTEM_ERROR = "system_error"
    CONFIG_CHANGE = "config_change"
    SECURITY_ALERT = "security_alert"


class AuditSeverity(str, Enum):
    """Audit event severity levels."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class AuditEvent:
    """Structured audit event."""

    event_id: str
    event_type: AuditEventType
    timestamp: datetime
    actor_id: str
    actor_type: str  # user, system, agent
    resource_type: str
    resource_id: str
    action: str
    outcome: str  # success, failure, pending
    severity: AuditSeverity
    metadata: dict[str, Any]
    ip_address: str | None = None
    user_agent: str | None = None
    session_id: str | None = None
    previous_hash: str | None = None
    event_hash: str | None = None


class AuditLogger(IAuditLogger):
    """
    Immutable audit logger for compliance.

    Creates tamper-evident log chain using hash linking.
    """

    def __init__(
        self,
        storage_backend: str = "memory",
        enable_hash_chain: bool = True,
    ) -> None:
        """
        Initialize audit logger.

        Args:
            storage_backend: Storage backend type.
            enable_hash_chain: Enable hash chain for tamper detection.
        """
        self._storage_backend = storage_backend
        self._enable_hash_chain = enable_hash_chain

        # In-memory storage (use database in production)
        self._events: list[AuditEvent] = []
        self._last_hash: str | None = None

        logger.info(
            "audit_logger_initialized",
            storage=storage_backend,
            hash_chain=enable_hash_chain,
        )

    async def log(
        self,
        event_type: str,
        actor: str,
        action: str,
        resource: str,
        outcome: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Log an auditable event.

        Args:
            event_type: Type of event.
            actor: Actor performing the action.
            action: Action performed.
            resource: Resource affected.
            outcome: Outcome of action.
            metadata: Additional metadata.
        """
        event = AuditEvent(
            event_id=str(uuid4()),
            event_type=AuditEventType(event_type) if event_type in AuditEventType.__members__.values() else AuditEventType.USER_ACTION,
            timestamp=datetime.now(timezone.utc),
            actor_id=actor,
            actor_type="system",
            resource_type=resource.split(":")[0] if ":" in resource else "unknown",
            resource_id=resource,
            action=action,
            outcome=outcome,
            severity=AuditSeverity.INFO,
            metadata=metadata or {},
            previous_hash=self._last_hash,
        )

        if self._enable_hash_chain:
            event.event_hash = self._compute_hash(event)
            self._last_hash = event.event_hash

        self._events.append(event)

        logger.debug(
            "audit_event_logged",
            event_id=event.event_id,
            event_type=event.event_type.value,
            actor=actor,
        )

    def log_model_inference(
        self,
        transaction_id: str,
        model_version: str,
        risk_score: float,
        decision: str,
        latency_ms: float,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Log a model inference event.

        Args:
            transaction_id: Transaction identifier.
            model_version: Model version used.
            risk_score: Predicted risk score.
            decision: Decision made.
            latency_ms: Inference latency.
            metadata: Additional metadata.

        Returns:
            Audit event ID.
        """
        event = AuditEvent(
            event_id=str(uuid4()),
            event_type=AuditEventType.MODEL_INFERENCE,
            timestamp=datetime.now(timezone.utc),
            actor_id="fraud_detection_model",
            actor_type="system",
            resource_type="transaction",
            resource_id=transaction_id,
            action="score",
            outcome=decision,
            severity=AuditSeverity.INFO,
            metadata={
                "model_version": model_version,
                "risk_score": risk_score,
                "latency_ms": latency_ms,
                **(metadata or {}),
            },
            previous_hash=self._last_hash,
        )

        if self._enable_hash_chain:
            event.event_hash = self._compute_hash(event)
            self._last_hash = event.event_hash

        self._events.append(event)

        return event.event_id

    def log_risk_decision(
        self,
        transaction_id: str,
        decision: str,
        risk_score: float,
        reasons: list[str],
        reviewer_id: str | None = None,
    ) -> str:
        """
        Log a risk decision event.

        Args:
            transaction_id: Transaction identifier.
            decision: Decision (approve/decline/review).
            risk_score: Risk score.
            reasons: Decision reasons.
            reviewer_id: Manual reviewer ID if applicable.

        Returns:
            Audit event ID.
        """
        event = AuditEvent(
            event_id=str(uuid4()),
            event_type=AuditEventType.RISK_DECISION,
            timestamp=datetime.now(timezone.utc),
            actor_id=reviewer_id or "automated_system",
            actor_type="user" if reviewer_id else "system",
            resource_type="transaction",
            resource_id=transaction_id,
            action="decide",
            outcome=decision,
            severity=(
                AuditSeverity.WARNING
                if decision == "decline"
                else AuditSeverity.INFO
            ),
            metadata={
                "risk_score": risk_score,
                "reasons": reasons,
                "is_manual_review": reviewer_id is not None,
            },
            previous_hash=self._last_hash,
        )

        if self._enable_hash_chain:
            event.event_hash = self._compute_hash(event)
            self._last_hash = event.event_hash

        self._events.append(event)

        return event.event_id

    def log_data_access(
        self,
        user_id: str,
        data_type: str,
        data_id: str,
        purpose: str,
        fields_accessed: list[str] | None = None,
    ) -> str:
        """
        Log a data access event (GDPR requirement).

        Args:
            user_id: User accessing data.
            data_type: Type of data accessed.
            data_id: Data identifier.
            purpose: Purpose of access.
            fields_accessed: Specific fields accessed.

        Returns:
            Audit event ID.
        """
        event = AuditEvent(
            event_id=str(uuid4()),
            event_type=AuditEventType.DATA_ACCESS,
            timestamp=datetime.now(timezone.utc),
            actor_id=user_id,
            actor_type="user",
            resource_type=data_type,
            resource_id=data_id,
            action="read",
            outcome="success",
            severity=AuditSeverity.INFO,
            metadata={
                "purpose": purpose,
                "fields_accessed": fields_accessed or [],
            },
            previous_hash=self._last_hash,
        )

        if self._enable_hash_chain:
            event.event_hash = self._compute_hash(event)
            self._last_hash = event.event_hash

        self._events.append(event)

        return event.event_id

    def log_security_alert(
        self,
        alert_type: str,
        description: str,
        severity: AuditSeverity,
        affected_resources: list[str] | None = None,
    ) -> str:
        """
        Log a security alert.

        Args:
            alert_type: Type of security alert.
            description: Alert description.
            severity: Alert severity.
            affected_resources: Resources affected.

        Returns:
            Audit event ID.
        """
        event = AuditEvent(
            event_id=str(uuid4()),
            event_type=AuditEventType.SECURITY_ALERT,
            timestamp=datetime.now(timezone.utc),
            actor_id="security_system",
            actor_type="system",
            resource_type="security",
            resource_id=alert_type,
            action="alert",
            outcome="detected",
            severity=severity,
            metadata={
                "description": description,
                "affected_resources": affected_resources or [],
            },
            previous_hash=self._last_hash,
        )

        if self._enable_hash_chain:
            event.event_hash = self._compute_hash(event)
            self._last_hash = event.event_hash

        self._events.append(event)

        logger.warning(
            "security_alert",
            alert_type=alert_type,
            severity=severity.value,
        )

        return event.event_id

    def _compute_hash(self, event: AuditEvent) -> str:
        """Compute hash for event including previous hash."""
        data = {
            "event_id": event.event_id,
            "event_type": event.event_type.value,
            "timestamp": event.timestamp.isoformat(),
            "actor_id": event.actor_id,
            "resource_id": event.resource_id,
            "action": event.action,
            "outcome": event.outcome,
            "previous_hash": event.previous_hash,
        }

        serialized = json.dumps(data, sort_keys=True)
        return hashlib.sha256(serialized.encode()).hexdigest()

    def verify_chain_integrity(self) -> tuple[bool, list[str]]:
        """
        Verify the integrity of the audit chain.

        Returns:
            Tuple of (is_valid, list of error messages).
        """
        errors: list[str] = []

        if not self._events:
            return True, []

        # Check first event has no previous hash
        if self._events[0].previous_hash is not None:
            errors.append("First event should not have previous hash")

        # Verify chain
        for i in range(1, len(self._events)):
            current = self._events[i]
            previous = self._events[i - 1]

            # Check hash linking
            if current.previous_hash != previous.event_hash:
                errors.append(
                    f"Hash chain broken at event {i}: "
                    f"expected {previous.event_hash}, got {current.previous_hash}"
                )

            # Verify event hash
            computed_hash = self._compute_hash(current)
            if computed_hash != current.event_hash:
                errors.append(
                    f"Event {i} hash mismatch: "
                    f"expected {computed_hash}, got {current.event_hash}"
                )

        is_valid = len(errors) == 0

        logger.info(
            "chain_integrity_check",
            is_valid=is_valid,
            events_checked=len(self._events),
            errors_found=len(errors),
        )

        return is_valid, errors

    def get_events(
        self,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        event_type: AuditEventType | None = None,
        actor_id: str | None = None,
        resource_id: str | None = None,
    ) -> list[AuditEvent]:
        """
        Query audit events with filters.

        Args:
            start_time: Filter by start time.
            end_time: Filter by end time.
            event_type: Filter by event type.
            actor_id: Filter by actor.
            resource_id: Filter by resource.

        Returns:
            Matching audit events.
        """
        results = self._events.copy()

        if start_time:
            results = [e for e in results if e.timestamp >= start_time]

        if end_time:
            results = [e for e in results if e.timestamp <= end_time]

        if event_type:
            results = [e for e in results if e.event_type == event_type]

        if actor_id:
            results = [e for e in results if e.actor_id == actor_id]

        if resource_id:
            results = [e for e in results if e.resource_id == resource_id]

        return results

    def export_for_compliance(
        self,
        start_time: datetime,
        end_time: datetime,
        format: str = "json",
    ) -> str:
        """
        Export audit log for compliance reporting.

        Args:
            start_time: Start of export period.
            end_time: End of export period.
            format: Export format (json, csv).

        Returns:
            Exported data as string.
        """
        events = self.get_events(start_time=start_time, end_time=end_time)

        if format == "json":
            data = [
                {
                    "event_id": e.event_id,
                    "event_type": e.event_type.value,
                    "timestamp": e.timestamp.isoformat(),
                    "actor_id": e.actor_id,
                    "actor_type": e.actor_type,
                    "resource_type": e.resource_type,
                    "resource_id": e.resource_id,
                    "action": e.action,
                    "outcome": e.outcome,
                    "severity": e.severity.value,
                    "metadata": e.metadata,
                    "event_hash": e.event_hash,
                }
                for e in events
            ]
            return json.dumps(data, indent=2)

        elif format == "csv":
            lines = [
                "event_id,event_type,timestamp,actor_id,resource_id,action,outcome"
            ]
            for e in events:
                lines.append(
                    f"{e.event_id},{e.event_type.value},{e.timestamp.isoformat()},"
                    f"{e.actor_id},{e.resource_id},{e.action},{e.outcome}"
                )
            return "\n".join(lines)

        raise ValueError(f"Unsupported format: {format}")


class AuditTrail:
    """
    Complete audit trail for a specific resource.

    Provides full history tracking for compliance.
    """

    def __init__(
        self,
        resource_type: str,
        resource_id: str,
        audit_logger: AuditLogger,
    ) -> None:
        """
        Initialize audit trail.

        Args:
            resource_type: Type of resource.
            resource_id: Resource identifier.
            audit_logger: Audit logger instance.
        """
        self.resource_type = resource_type
        self.resource_id = resource_id
        self._logger = audit_logger

    def get_history(self) -> list[AuditEvent]:
        """Get complete history for this resource."""
        return self._logger.get_events(resource_id=self.resource_id)

    def get_access_history(self) -> list[AuditEvent]:
        """Get data access history for this resource."""
        events = self._logger.get_events(resource_id=self.resource_id)
        return [e for e in events if e.event_type == AuditEventType.DATA_ACCESS]

    def get_decision_history(self) -> list[AuditEvent]:
        """Get decision history for this resource."""
        events = self._logger.get_events(resource_id=self.resource_id)
        return [
            e
            for e in events
            if e.event_type
            in (AuditEventType.RISK_DECISION, AuditEventType.DECISION_OVERRIDE)
        ]

    def generate_compliance_report(self) -> dict[str, Any]:
        """Generate compliance report for this resource."""
        events = self.get_history()

        return {
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "total_events": len(events),
            "event_types": list(set(e.event_type.value for e in events)),
            "first_event": events[0].timestamp.isoformat() if events else None,
            "last_event": events[-1].timestamp.isoformat() if events else None,
            "actors": list(set(e.actor_id for e in events)),
            "access_count": len(self.get_access_history()),
            "decision_count": len(self.get_decision_history()),
        }
