"""
Data Retention Policy Management.

GDPR-compliant data retention and deletion policies.
"""
from __future__ import annotations
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable

from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


class RetentionPeriod(Enum):
    """Standard retention periods."""

    IMMEDIATE = timedelta(days=0)
    ONE_DAY = timedelta(days=1)
    SEVEN_DAYS = timedelta(days=7)
    THIRTY_DAYS = timedelta(days=30)
    NINETY_DAYS = timedelta(days=90)
    ONE_YEAR = timedelta(days=365)
    THREE_YEARS = timedelta(days=365 * 3)
    SEVEN_YEARS = timedelta(days=365 * 7)  # Financial records


@dataclass
class DataRetentionPolicy:
    """Policy for data retention."""

    name: str
    description: str
    data_type: str
    retention_period: RetentionPeriod | timedelta
    legal_basis: str
    deletion_method: str  # hard_delete, soft_delete, anonymize
    requires_audit: bool = True
    can_extend: bool = False
    max_extension: timedelta | None = None

    def get_expiry_date(self, created_at: datetime) -> datetime:
        """Calculate expiry date for data."""
        period = (
            self.retention_period.value
            if isinstance(self.retention_period, RetentionPeriod)
            else self.retention_period
        )
        return created_at + period


# Standard policies
STANDARD_POLICIES = {
    "transaction_data": DataRetentionPolicy(
        name="Transaction Data",
        description="Payment transaction records",
        data_type="transaction",
        retention_period=RetentionPeriod.SEVEN_YEARS,
        legal_basis="Legal obligation (financial records)",
        deletion_method="anonymize",
        requires_audit=True,
    ),
    "fraud_alerts": DataRetentionPolicy(
        name="Fraud Alerts",
        description="Fraud detection alerts and decisions",
        data_type="fraud_alert",
        retention_period=RetentionPeriod.THREE_YEARS,
        legal_basis="Legitimate interest (fraud prevention)",
        deletion_method="soft_delete",
        requires_audit=True,
    ),
    "model_predictions": DataRetentionPolicy(
        name="Model Predictions",
        description="ML model predictions and scores",
        data_type="prediction",
        retention_period=RetentionPeriod.ONE_YEAR,
        legal_basis="Legitimate interest (model improvement)",
        deletion_method="hard_delete",
        requires_audit=False,
    ),
    "audit_logs": DataRetentionPolicy(
        name="Audit Logs",
        description="System audit trail",
        data_type="audit_log",
        retention_period=RetentionPeriod.SEVEN_YEARS,
        legal_basis="Legal obligation (compliance)",
        deletion_method="hard_delete",
        requires_audit=True,
    ),
    "user_sessions": DataRetentionPolicy(
        name="User Sessions",
        description="User session data",
        data_type="session",
        retention_period=RetentionPeriod.THIRTY_DAYS,
        legal_basis="Contract performance",
        deletion_method="hard_delete",
        requires_audit=False,
    ),
    "device_fingerprints": DataRetentionPolicy(
        name="Device Fingerprints",
        description="Device identification data",
        data_type="device",
        retention_period=RetentionPeriod.NINETY_DAYS,
        legal_basis="Legitimate interest (fraud prevention)",
        deletion_method="anonymize",
        requires_audit=True,
        can_extend=True,
        max_extension=timedelta(days=180),
    ),
    "training_data": DataRetentionPolicy(
        name="Training Data",
        description="ML model training datasets",
        data_type="training_data",
        retention_period=RetentionPeriod.THREE_YEARS,
        legal_basis="Legitimate interest (model development)",
        deletion_method="anonymize",
        requires_audit=True,
    ),
}


@dataclass
class RetentionRecord:
    """Record of data with retention metadata."""

    record_id: str
    data_type: str
    created_at: datetime
    expires_at: datetime
    policy_name: str
    is_deleted: bool = False
    deleted_at: datetime | None = None
    deletion_reason: str | None = None
    extended_until: datetime | None = None
    extension_reason: str | None = None


class RetentionManager:
    """
    Manage data retention and deletion.

    Enforces GDPR-compliant retention policies.
    """

    def __init__(
        self,
        policies: dict[str, DataRetentionPolicy] | None = None,
    ) -> None:
        """
        Initialize retention manager.

        Args:
            policies: Custom retention policies.
        """
        self._policies = policies or STANDARD_POLICIES.copy()
        self._records: dict[str, RetentionRecord] = {}
        self._deletion_handlers: dict[str, Callable] = {}

        logger.info(
            "retention_manager_initialized",
            policies_count=len(self._policies),
        )

    def register_policy(self, policy: DataRetentionPolicy) -> None:
        """Register a retention policy."""
        self._policies[policy.data_type] = policy
        logger.info(
            "policy_registered",
            name=policy.name,
            data_type=policy.data_type,
        )

    def register_deletion_handler(
        self,
        data_type: str,
        handler: Callable[[str], bool],
    ) -> None:
        """Register a deletion handler for a data type."""
        self._deletion_handlers[data_type] = handler
        logger.info(
            "deletion_handler_registered",
            data_type=data_type,
        )

    def track_record(
        self,
        record_id: str,
        data_type: str,
        created_at: datetime | None = None,
    ) -> RetentionRecord:
        """
        Track a new data record.

        Args:
            record_id: Record identifier.
            data_type: Type of data.
            created_at: Creation timestamp.

        Returns:
            Retention record.
        """
        created = created_at or datetime.now(timezone.utc)
        policy = self._policies.get(data_type)

        if not policy:
            logger.warning(
                "no_policy_for_type",
                data_type=data_type,
            )
            # Default to 1 year retention
            expires_at = created + timedelta(days=365)
            policy_name = "default"
        else:
            expires_at = policy.get_expiry_date(created)
            policy_name = policy.name

        record = RetentionRecord(
            record_id=record_id,
            data_type=data_type,
            created_at=created,
            expires_at=expires_at,
            policy_name=policy_name,
        )

        self._records[record_id] = record

        return record

    def get_expired_records(
        self,
        data_type: str | None = None,
    ) -> list[RetentionRecord]:
        """Get all expired records."""
        now = datetime.now(timezone.utc)

        expired = [
            r
            for r in self._records.values()
            if r.expires_at <= now
            and not r.is_deleted
            and (data_type is None or r.data_type == data_type)
        ]

        return expired

    def extend_retention(
        self,
        record_id: str,
        extension: timedelta,
        reason: str,
    ) -> bool:
        """
        Extend retention period for a record.

        Args:
            record_id: Record to extend.
            extension: Extension period.
            reason: Reason for extension.

        Returns:
            True if extended.
        """
        record = self._records.get(record_id)
        if not record:
            return False

        policy = self._policies.get(record.data_type)
        if policy and not policy.can_extend:
            logger.warning(
                "extension_not_allowed",
                record_id=record_id,
                data_type=record.data_type,
            )
            return False

        # Check max extension
        if policy and policy.max_extension:
            if extension > policy.max_extension:
                extension = policy.max_extension

        record.extended_until = record.expires_at + extension
        record.extension_reason = reason

        logger.info(
            "retention_extended",
            record_id=record_id,
            extended_until=record.extended_until.isoformat(),
            reason=reason,
        )

        return True

    async def process_expired(
        self,
        dry_run: bool = False,
    ) -> dict[str, int]:
        """
        Process all expired records.

        Args:
            dry_run: If True, don't actually delete.

        Returns:
            Statistics of processed records.
        """
        expired = self.get_expired_records()

        stats = {
            "total_expired": len(expired),
            "deleted": 0,
            "anonymized": 0,
            "failed": 0,
        }

        for record in expired:
            policy = self._policies.get(record.data_type)

            try:
                if dry_run:
                    logger.info(
                        "dry_run_deletion",
                        record_id=record.record_id,
                        method=policy.deletion_method if policy else "unknown",
                    )
                    continue

                success = await self._delete_record(record, policy)

                if success:
                    if policy and policy.deletion_method == "anonymize":
                        stats["anonymized"] += 1
                    else:
                        stats["deleted"] += 1
                else:
                    stats["failed"] += 1

            except Exception as e:
                logger.error(
                    "deletion_error",
                    record_id=record.record_id,
                    error=str(e),
                )
                stats["failed"] += 1

        logger.info(
            "expired_records_processed",
            **stats,
        )

        return stats

    async def _delete_record(
        self,
        record: RetentionRecord,
        policy: DataRetentionPolicy | None,
    ) -> bool:
        """Delete or anonymize a record."""
        method = policy.deletion_method if policy else "hard_delete"

        # Check for custom handler
        handler = self._deletion_handlers.get(record.data_type)

        if handler:
            success = handler(record.record_id)
        else:
            # Default deletion (mark as deleted)
            success = True

        if success:
            record.is_deleted = True
            record.deleted_at = datetime.now(timezone.utc)
            record.deletion_reason = f"Retention expired ({method})"

            logger.info(
                "record_deleted",
                record_id=record.record_id,
                method=method,
            )

        return success

    def request_deletion(
        self,
        record_id: str,
        requester_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """
        Handle GDPR deletion request.

        Args:
            record_id: Record to delete.
            requester_id: Who requested deletion.
            reason: Reason for deletion.

        Returns:
            Deletion request status.
        """
        record = self._records.get(record_id)

        if not record:
            return {
                "status": "not_found",
                "record_id": record_id,
            }

        if record.is_deleted:
            return {
                "status": "already_deleted",
                "record_id": record_id,
                "deleted_at": record.deleted_at.isoformat() if record.deleted_at else None,
            }

        policy = self._policies.get(record.data_type)

        # Check if immediate deletion is allowed
        if policy and policy.legal_basis.startswith("Legal obligation"):
            return {
                "status": "cannot_delete",
                "record_id": record_id,
                "reason": f"Legal retention required: {policy.legal_basis}",
                "expires_at": record.expires_at.isoformat(),
            }

        # Schedule for deletion
        record.expires_at = datetime.now(timezone.utc)
        record.deletion_reason = f"User request: {reason}"

        logger.info(
            "deletion_requested",
            record_id=record_id,
            requester=requester_id,
            reason=reason,
        )

        return {
            "status": "scheduled",
            "record_id": record_id,
            "will_delete_at": record.expires_at.isoformat(),
        }

    def get_retention_report(self) -> dict[str, Any]:
        """Generate retention status report."""
        now = datetime.now(timezone.utc)

        by_type: dict[str, dict[str, int]] = {}

        for record in self._records.values():
            if record.data_type not in by_type:
                by_type[record.data_type] = {
                    "total": 0,
                    "active": 0,
                    "expired": 0,
                    "deleted": 0,
                }

            by_type[record.data_type]["total"] += 1

            if record.is_deleted:
                by_type[record.data_type]["deleted"] += 1
            elif record.expires_at <= now:
                by_type[record.data_type]["expired"] += 1
            else:
                by_type[record.data_type]["active"] += 1

        return {
            "generated_at": now.isoformat(),
            "total_records": len(self._records),
            "by_data_type": by_type,
            "policies": {
                name: {
                    "description": p.description,
                    "retention_period": str(p.retention_period),
                    "deletion_method": p.deletion_method,
                    "legal_basis": p.legal_basis,
                }
                for name, p in self._policies.items()
            },
        }


class AutomaticRetentionJob:
    """Automatic job for processing expired data."""

    def __init__(
        self,
        retention_manager: RetentionManager,
        check_interval_hours: int = 24,
    ) -> None:
        """
        Initialize automatic retention job.

        Args:
            retention_manager: Retention manager.
            check_interval_hours: How often to check.
        """
        self._manager = retention_manager
        self._interval = check_interval_hours * 3600
        self._running = False
        self._task: asyncio.Task | None = None

        logger.info(
            "retention_job_initialized",
            interval_hours=check_interval_hours,
        )

    async def start(self) -> None:
        """Start the automatic job."""
        self._running = True
        self._task = asyncio.create_task(self._run_loop())
        logger.info("retention_job_started")

    async def stop(self) -> None:
        """Stop the automatic job."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("retention_job_stopped")

    async def _run_loop(self) -> None:
        """Main job loop."""
        while self._running:
            try:
                stats = await self._manager.process_expired()

                logger.info(
                    "retention_job_completed",
                    **stats,
                )

            except Exception as e:
                logger.error(
                    "retention_job_error",
                    error=str(e),
                )

            await asyncio.sleep(self._interval)
