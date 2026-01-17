"""
Audit Logging

Immutable audit trail for all fraud decisions and
data access events. Supports compliance reporting.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from src.core.config import get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)


class AuditEventType(Enum):
    """Types of audit events."""
    
    # Transaction events
    TRANSACTION_RECEIVED = "transaction.received"
    TRANSACTION_SCORED = "transaction.scored"
    TRANSACTION_DECISION = "transaction.decision"
    TRANSACTION_BLOCKED = "transaction.blocked"
    
    # Model events
    MODEL_TRAINED = "model.trained"
    MODEL_DEPLOYED = "model.deployed"
    MODEL_ROLLBACK = "model.rollback"
    
    # Data access events
    DATA_ACCESSED = "data.accessed"
    DATA_EXPORTED = "data.exported"
    DATA_DELETED = "data.deleted"
    
    # User events
    USER_LOGIN = "user.login"
    USER_ACTION = "user.action"
    USER_QUERY = "user.query"
    
    # System events
    SYSTEM_START = "system.start"
    SYSTEM_STOP = "system.stop"
    SYSTEM_ERROR = "system.error"
    CONFIG_CHANGE = "config.change"
    
    # Compliance events
    GDPR_REQUEST = "gdpr.request"
    PCI_VALIDATION = "pci.validation"
    AUDIT_EXPORT = "audit.export"


class AuditSeverity(Enum):
    """Audit event severity levels."""
    
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class AuditEvent:
    """Represents an audit event."""
    
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: AuditEventType = AuditEventType.USER_ACTION
    timestamp: datetime = field(default_factory=datetime.utcnow)
    severity: AuditSeverity = AuditSeverity.INFO
    
    # Context
    actor: str = ""  # User or system that triggered the event
    resource: str = ""  # Resource affected
    action: str = ""  # Action performed
    
    # Details
    details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    # Integrity
    previous_hash: str = ""
    hash: str = ""
    
    def compute_hash(self) -> str:
        """Compute hash for integrity verification."""
        content = json.dumps({
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "severity": self.severity.value,
            "actor": self.actor,
            "resource": self.resource,
            "action": self.action,
            "details": self.details,
            "previous_hash": self.previous_hash,
        }, sort_keys=True)
        
        return hashlib.sha256(content.encode()).hexdigest()
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "severity": self.severity.value,
            "actor": self.actor,
            "resource": self.resource,
            "action": self.action,
            "details": self.details,
            "metadata": self.metadata,
            "previous_hash": self.previous_hash,
            "hash": self.hash,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AuditEvent":
        """Create from dictionary."""
        return cls(
            event_id=data["event_id"],
            event_type=AuditEventType(data["event_type"]),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            severity=AuditSeverity(data["severity"]),
            actor=data.get("actor", ""),
            resource=data.get("resource", ""),
            action=data.get("action", ""),
            details=data.get("details", {}),
            metadata=data.get("metadata", {}),
            previous_hash=data.get("previous_hash", ""),
            hash=data.get("hash", ""),
        )


class AuditStorage:
    """Abstract base for audit storage."""
    
    async def append(self, event: AuditEvent) -> None:
        """Append an event to the audit log."""
        raise NotImplementedError
    
    async def get_events(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        event_type: Optional[AuditEventType] = None,
        actor: Optional[str] = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        """Query audit events."""
        raise NotImplementedError
    
    async def get_event(self, event_id: str) -> Optional[AuditEvent]:
        """Get a specific event by ID."""
        raise NotImplementedError
    
    async def verify_chain(self) -> bool:
        """Verify integrity of the audit chain."""
        raise NotImplementedError


class InMemoryAuditStorage(AuditStorage):
    """In-memory audit storage for development/testing."""
    
    def __init__(self) -> None:
        """Initialize storage."""
        self._events: list[AuditEvent] = []
    
    async def append(self, event: AuditEvent) -> None:
        """Append an event."""
        self._events.append(event)
    
    async def get_events(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        event_type: Optional[AuditEventType] = None,
        actor: Optional[str] = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        """Query events."""
        results = []
        
        for event in reversed(self._events):
            if len(results) >= limit:
                break
            
            if start_time and event.timestamp < start_time:
                continue
            if end_time and event.timestamp > end_time:
                continue
            if event_type and event.event_type != event_type:
                continue
            if actor and event.actor != actor:
                continue
            
            results.append(event)
        
        return results
    
    async def get_event(self, event_id: str) -> Optional[AuditEvent]:
        """Get event by ID."""
        for event in self._events:
            if event.event_id == event_id:
                return event
        return None
    
    async def verify_chain(self) -> bool:
        """Verify chain integrity."""
        for i, event in enumerate(self._events):
            # Verify hash
            if event.hash != event.compute_hash():
                return False
            
            # Verify chain link
            if i > 0:
                if event.previous_hash != self._events[i - 1].hash:
                    return False
        
        return True


class AuditLogger:
    """
    Immutable audit logger with blockchain-like integrity.
    
    Provides tamper-evident logging for all system events
    to support regulatory compliance and forensics.
    """
    
    def __init__(
        self,
        storage: Optional[AuditStorage] = None,
    ) -> None:
        """
        Initialize the audit logger.
        
        Args:
            storage: Storage backend. Defaults to in-memory.
        """
        self.storage = storage or InMemoryAuditStorage()
        self._last_hash = ""
        
        logger.info("Audit logger initialized")
    
    async def log(
        self,
        event_type: AuditEventType,
        actor: str,
        resource: str = "",
        action: str = "",
        details: Optional[dict[str, Any]] = None,
        severity: AuditSeverity = AuditSeverity.INFO,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AuditEvent:
        """
        Log an audit event.
        
        Args:
            event_type: Type of event.
            actor: User or system triggering the event.
            resource: Resource affected.
            action: Action performed.
            details: Event details.
            severity: Event severity.
            metadata: Additional metadata.
            
        Returns:
            The created audit event.
        """
        event = AuditEvent(
            event_type=event_type,
            severity=severity,
            actor=actor,
            resource=resource,
            action=action,
            details=details or {},
            metadata=metadata or {},
            previous_hash=self._last_hash,
        )
        
        # Compute hash for integrity
        event.hash = event.compute_hash()
        self._last_hash = event.hash
        
        # Store event
        await self.storage.append(event)
        
        # Log to standard logger as well
        logger.info(
            "Audit event",
            event_id=event.event_id,
            event_type=event_type.value,
            actor=actor,
            resource=resource,
        )
        
        return event
    
    async def log_transaction_decision(
        self,
        transaction_id: str,
        decision: str,
        risk_score: float,
        risk_level: str,
        model_version: str,
        actor: str = "system",
    ) -> AuditEvent:
        """Log a transaction decision."""
        return await self.log(
            event_type=AuditEventType.TRANSACTION_DECISION,
            actor=actor,
            resource=f"transaction:{transaction_id}",
            action=decision,
            details={
                "transaction_id": transaction_id,
                "decision": decision,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "model_version": model_version,
            },
        )
    
    async def log_data_access(
        self,
        actor: str,
        resource: str,
        action: str,
        purpose: str,
        data_types: list[str],
    ) -> AuditEvent:
        """Log data access for GDPR compliance."""
        return await self.log(
            event_type=AuditEventType.DATA_ACCESSED,
            actor=actor,
            resource=resource,
            action=action,
            details={
                "purpose": purpose,
                "data_types": data_types,
            },
        )
    
    async def log_model_event(
        self,
        event_type: AuditEventType,
        model_id: str,
        version: str,
        actor: str,
        metrics: Optional[dict[str, float]] = None,
    ) -> AuditEvent:
        """Log model lifecycle events."""
        return await self.log(
            event_type=event_type,
            actor=actor,
            resource=f"model:{model_id}",
            action=event_type.value.split(".")[-1],
            details={
                "model_id": model_id,
                "version": version,
                "metrics": metrics or {},
            },
        )
    
    async def get_events(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        event_type: Optional[AuditEventType] = None,
        actor: Optional[str] = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        """Query audit events."""
        return await self.storage.get_events(
            start_time=start_time,
            end_time=end_time,
            event_type=event_type,
            actor=actor,
            limit=limit,
        )
    
    async def verify_integrity(self) -> bool:
        """Verify integrity of the audit log."""
        return await self.storage.verify_chain()
    
    async def export_for_compliance(
        self,
        start_time: datetime,
        end_time: datetime,
        event_types: Optional[list[AuditEventType]] = None,
    ) -> list[dict[str, Any]]:
        """
        Export audit events for compliance reporting.
        
        Args:
            start_time: Start of period.
            end_time: End of period.
            event_types: Optional filter by event types.
            
        Returns:
            List of serialized events.
        """
        all_events = []
        
        if event_types:
            for event_type in event_types:
                events = await self.get_events(
                    start_time=start_time,
                    end_time=end_time,
                    event_type=event_type,
                    limit=10000,
                )
                all_events.extend(events)
        else:
            all_events = await self.get_events(
                start_time=start_time,
                end_time=end_time,
                limit=10000,
            )
        
        # Log the export
        await self.log(
            event_type=AuditEventType.AUDIT_EXPORT,
            actor="system",
            action="export",
            details={
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "event_count": len(all_events),
            },
        )
        
        return [event.to_dict() for event in all_events]


# Global audit logger instance
_audit_logger: Optional[AuditLogger] = None


def get_audit_logger() -> AuditLogger:
    """Get or create the global audit logger."""
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger
