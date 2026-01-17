"""
GDPR Compliance

Handler for GDPR data subject rights including
access, rectification, erasure, and portability.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional

from src.compliance.audit import AuditEventType, AuditLogger, get_audit_logger
from src.compliance.pii import PIIMasker, get_pii_masker
from src.core.logging import get_logger

logger = get_logger(__name__)


class DataSubjectRightType(Enum):
    """GDPR data subject rights."""
    
    ACCESS = "right_of_access"  # Article 15
    RECTIFICATION = "right_to_rectification"  # Article 16
    ERASURE = "right_to_erasure"  # Article 17 (Right to be forgotten)
    RESTRICTION = "right_to_restriction"  # Article 18
    PORTABILITY = "right_to_data_portability"  # Article 20
    OBJECTION = "right_to_object"  # Article 21


class RequestStatus(Enum):
    """Status of a data subject request."""
    
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    REJECTED = "rejected"
    EXPIRED = "expired"


@dataclass
class DataSubjectRequest:
    """A GDPR data subject request."""
    
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    subject_id: str = ""  # Customer/user ID
    right_type: DataSubjectRightType = DataSubjectRightType.ACCESS
    status: RequestStatus = RequestStatus.PENDING
    
    # Request details
    request_date: datetime = field(default_factory=datetime.utcnow)
    due_date: datetime = field(default_factory=lambda: datetime.utcnow() + timedelta(days=30))
    completed_date: Optional[datetime] = None
    
    # Verification
    verified: bool = False
    verification_method: str = ""
    verified_date: Optional[datetime] = None
    
    # Request context
    details: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    
    # Results
    result_summary: str = ""
    result_data: Optional[dict[str, Any]] = None
    
    def is_overdue(self) -> bool:
        """Check if request is overdue."""
        if self.status == RequestStatus.COMPLETED:
            return False
        return datetime.utcnow() > self.due_date
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "request_id": self.request_id,
            "subject_id": self.subject_id,
            "right_type": self.right_type.value,
            "status": self.status.value,
            "request_date": self.request_date.isoformat(),
            "due_date": self.due_date.isoformat(),
            "completed_date": self.completed_date.isoformat() if self.completed_date else None,
            "verified": self.verified,
            "verification_method": self.verification_method,
            "details": self.details,
            "notes": self.notes,
            "result_summary": self.result_summary,
        }


class GDPRHandler:
    """
    GDPR compliance handler.
    
    Manages data subject rights requests and ensures
    compliance with GDPR regulations.
    """
    
    # Response deadline in days (GDPR requires 30 days)
    RESPONSE_DEADLINE_DAYS = 30
    
    # Lawful bases for processing
    LAWFUL_BASES = [
        "consent",
        "contract",
        "legal_obligation",
        "vital_interests",
        "public_task",
        "legitimate_interests",
    ]
    
    def __init__(
        self,
        audit_logger: Optional[AuditLogger] = None,
        pii_masker: Optional[PIIMasker] = None,
    ) -> None:
        """
        Initialize the GDPR handler.
        
        Args:
            audit_logger: Audit logger instance.
            pii_masker: PII masker instance.
        """
        self.audit_logger = audit_logger or get_audit_logger()
        self.pii_masker = pii_masker or get_pii_masker()
        
        # In-memory request storage (use database in production)
        self._requests: dict[str, DataSubjectRequest] = {}
        
        logger.info("GDPR handler initialized")
    
    async def create_request(
        self,
        subject_id: str,
        right_type: DataSubjectRightType,
        details: Optional[dict[str, Any]] = None,
    ) -> DataSubjectRequest:
        """
        Create a new data subject request.
        
        Args:
            subject_id: ID of the data subject.
            right_type: Type of right being exercised.
            details: Additional request details.
            
        Returns:
            Created request.
        """
        request = DataSubjectRequest(
            subject_id=subject_id,
            right_type=right_type,
            details=details or {},
        )
        
        self._requests[request.request_id] = request
        
        # Log the request
        await self.audit_logger.log(
            event_type=AuditEventType.GDPR_REQUEST,
            actor=f"subject:{subject_id}",
            resource=f"gdpr_request:{request.request_id}",
            action="created",
            details={
                "right_type": right_type.value,
                "due_date": request.due_date.isoformat(),
            },
        )
        
        logger.info(
            "GDPR request created",
            request_id=request.request_id,
            subject_id=subject_id,
            right_type=right_type.value,
        )
        
        return request
    
    async def verify_identity(
        self,
        request_id: str,
        verification_method: str,
        verification_data: dict[str, Any],
    ) -> bool:
        """
        Verify the identity of a data subject.
        
        Args:
            request_id: Request ID.
            verification_method: Method used (e.g., "email", "id_document").
            verification_data: Verification evidence.
            
        Returns:
            Whether verification succeeded.
        """
        request = self._requests.get(request_id)
        if not request:
            raise ValueError(f"Request {request_id} not found")
        
        # In production, implement actual verification
        verified = True  # Placeholder
        
        request.verified = verified
        request.verification_method = verification_method
        request.verified_date = datetime.utcnow()
        
        if verified:
            request.status = RequestStatus.IN_PROGRESS
        
        await self.audit_logger.log(
            event_type=AuditEventType.GDPR_REQUEST,
            actor="system",
            resource=f"gdpr_request:{request_id}",
            action="identity_verified" if verified else "identity_verification_failed",
            details={
                "method": verification_method,
                "verified": verified,
            },
        )
        
        return verified
    
    async def handle_access_request(
        self,
        request_id: str,
        data_sources: list[str],
    ) -> dict[str, Any]:
        """
        Handle right of access request (Article 15).
        
        Args:
            request_id: Request ID.
            data_sources: Data sources to query.
            
        Returns:
            Data subject's personal data.
        """
        request = self._requests.get(request_id)
        if not request:
            raise ValueError(f"Request {request_id} not found")
        
        if not request.verified:
            raise ValueError("Identity not verified")
        
        # Collect data from sources
        collected_data: dict[str, Any] = {
            "subject_id": request.subject_id,
            "data_collected_at": datetime.utcnow().isoformat(),
            "purposes_of_processing": [
                "fraud_detection",
                "transaction_authorization",
            ],
            "categories_of_data": [
                "transaction_data",
                "device_data",
                "location_data",
            ],
            "recipients": [
                "internal_fraud_team",
                "model_training_pipeline",
            ],
            "retention_period": "7 years for regulatory compliance",
            "rights_info": {
                "rectification": "You can request correction of inaccurate data",
                "erasure": "You can request deletion under certain conditions",
                "restriction": "You can request restriction of processing",
                "portability": "You can request your data in machine-readable format",
                "objection": "You can object to processing based on legitimate interests",
            },
            "data_sources": data_sources,
            "personal_data": {},  # Would contain actual data
        }
        
        request.result_data = collected_data
        request.result_summary = f"Access request completed. Data from {len(data_sources)} sources."
        request.status = RequestStatus.COMPLETED
        request.completed_date = datetime.utcnow()
        
        await self.audit_logger.log(
            event_type=AuditEventType.GDPR_REQUEST,
            actor="system",
            resource=f"gdpr_request:{request_id}",
            action="access_completed",
            details={
                "data_sources": data_sources,
            },
        )
        
        return collected_data
    
    async def handle_erasure_request(
        self,
        request_id: str,
        data_sources: list[str],
    ) -> dict[str, Any]:
        """
        Handle right to erasure request (Article 17).
        
        Args:
            request_id: Request ID.
            data_sources: Data sources to erase from.
            
        Returns:
            Erasure results.
        """
        request = self._requests.get(request_id)
        if not request:
            raise ValueError(f"Request {request_id} not found")
        
        if not request.verified:
            raise ValueError("Identity not verified")
        
        # Check for legal obligations that prevent erasure
        legal_holds = self._check_legal_holds(request.subject_id)
        
        results = {
            "subject_id": request.subject_id,
            "erasure_completed_at": datetime.utcnow().isoformat(),
            "sources_processed": [],
            "sources_retained": [],
            "retention_reasons": [],
        }
        
        for source in data_sources:
            if source in legal_holds:
                results["sources_retained"].append(source)
                results["retention_reasons"].append({
                    "source": source,
                    "reason": legal_holds[source],
                })
            else:
                # Would actually delete data here
                results["sources_processed"].append(source)
        
        request.result_data = results
        request.result_summary = (
            f"Erasure completed. {len(results['sources_processed'])} sources erased, "
            f"{len(results['sources_retained'])} retained due to legal obligations."
        )
        request.status = RequestStatus.COMPLETED
        request.completed_date = datetime.utcnow()
        
        await self.audit_logger.log(
            event_type=AuditEventType.DATA_DELETED,
            actor="system",
            resource=f"subject:{request.subject_id}",
            action="gdpr_erasure",
            details=results,
        )
        
        return results
    
    async def handle_portability_request(
        self,
        request_id: str,
        output_format: str = "json",
    ) -> dict[str, Any]:
        """
        Handle right to data portability request (Article 20).
        
        Args:
            request_id: Request ID.
            output_format: Desired format (json, csv, xml).
            
        Returns:
            Portable data package.
        """
        request = self._requests.get(request_id)
        if not request:
            raise ValueError(f"Request {request_id} not found")
        
        if not request.verified:
            raise ValueError("Identity not verified")
        
        # Collect and format data
        portable_data = {
            "format": output_format,
            "version": "1.0",
            "exported_at": datetime.utcnow().isoformat(),
            "subject_id": request.subject_id,
            "data": {
                "transactions": [],  # Would contain actual data
                "preferences": {},
                "consent_records": [],
            },
        }
        
        request.result_data = portable_data
        request.result_summary = f"Data exported in {output_format} format"
        request.status = RequestStatus.COMPLETED
        request.completed_date = datetime.utcnow()
        
        await self.audit_logger.log(
            event_type=AuditEventType.DATA_EXPORTED,
            actor="system",
            resource=f"subject:{request.subject_id}",
            action="gdpr_portability",
            details={
                "format": output_format,
            },
        )
        
        return portable_data
    
    def _check_legal_holds(self, subject_id: str) -> dict[str, str]:
        """
        Check for legal holds preventing data erasure.
        
        Args:
            subject_id: Subject to check.
            
        Returns:
            Dict of sources with retention reasons.
        """
        # In production, query legal hold database
        # Example: regulatory requirements for transaction records
        return {
            "transaction_archive": "Regulatory requirement: 7 year retention for financial records",
            "fraud_investigation": "Active fraud investigation hold",
        }
    
    async def get_request(self, request_id: str) -> Optional[DataSubjectRequest]:
        """Get a request by ID."""
        return self._requests.get(request_id)
    
    async def get_requests_for_subject(
        self,
        subject_id: str,
    ) -> list[DataSubjectRequest]:
        """Get all requests for a subject."""
        return [
            req for req in self._requests.values()
            if req.subject_id == subject_id
        ]
    
    async def get_overdue_requests(self) -> list[DataSubjectRequest]:
        """Get all overdue requests."""
        return [
            req for req in self._requests.values()
            if req.is_overdue()
        ]
    
    async def generate_compliance_report(
        self,
        start_date: datetime,
        end_date: datetime,
    ) -> dict[str, Any]:
        """
        Generate GDPR compliance report.
        
        Args:
            start_date: Report start date.
            end_date: Report end date.
            
        Returns:
            Compliance report.
        """
        requests_in_period = [
            req for req in self._requests.values()
            if start_date <= req.request_date <= end_date
        ]
        
        report = {
            "period": {
                "start": start_date.isoformat(),
                "end": end_date.isoformat(),
            },
            "generated_at": datetime.utcnow().isoformat(),
            "summary": {
                "total_requests": len(requests_in_period),
                "by_type": {},
                "by_status": {},
                "average_completion_days": 0,
                "overdue_count": 0,
            },
            "requests": [req.to_dict() for req in requests_in_period],
        }
        
        # Calculate statistics
        for req in requests_in_period:
            # By type
            type_key = req.right_type.value
            report["summary"]["by_type"][type_key] = (
                report["summary"]["by_type"].get(type_key, 0) + 1
            )
            
            # By status
            status_key = req.status.value
            report["summary"]["by_status"][status_key] = (
                report["summary"]["by_status"].get(status_key, 0) + 1
            )
            
            # Overdue
            if req.is_overdue():
                report["summary"]["overdue_count"] += 1
        
        return report


# Global GDPR handler instance
_gdpr_handler: Optional[GDPRHandler] = None


def get_gdpr_handler() -> GDPRHandler:
    """Get or create the global GDPR handler."""
    global _gdpr_handler
    if _gdpr_handler is None:
        _gdpr_handler = GDPRHandler()
    return _gdpr_handler
