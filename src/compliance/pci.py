"""
PCI-DSS Compliance

Validator for PCI-DSS (Payment Card Industry Data Security Standard)
compliance in payment data handling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from src.core.logging import get_logger

logger = get_logger(__name__)


class PCIDSSRequirement(Enum):
    """PCI-DSS requirements."""
    
    # Build and Maintain a Secure Network
    REQ_1 = "1: Install and maintain a firewall"
    REQ_2 = "2: Do not use vendor-supplied defaults"
    
    # Protect Cardholder Data
    REQ_3 = "3: Protect stored cardholder data"
    REQ_4 = "4: Encrypt transmission of cardholder data"
    
    # Maintain a Vulnerability Management Program
    REQ_5 = "5: Protect against malware"
    REQ_6 = "6: Develop secure systems"
    
    # Implement Strong Access Control
    REQ_7 = "7: Restrict access to cardholder data"
    REQ_8 = "8: Identify and authenticate access"
    REQ_9 = "9: Restrict physical access"
    
    # Regularly Monitor and Test Networks
    REQ_10 = "10: Track and monitor access"
    REQ_11 = "11: Regularly test security systems"
    
    # Maintain an Information Security Policy
    REQ_12 = "12: Maintain an information security policy"


class ValidationSeverity(Enum):
    """Severity of validation findings."""
    
    CRITICAL = "critical"  # Must fix immediately
    HIGH = "high"  # Must fix before production
    MEDIUM = "medium"  # Should fix
    LOW = "low"  # Nice to fix
    INFO = "info"  # Informational only


@dataclass
class ValidationFinding:
    """A PCI-DSS validation finding."""
    
    requirement: PCIDSSRequirement
    severity: ValidationSeverity
    title: str
    description: str
    field_path: str = ""
    recommendation: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "requirement": self.requirement.value,
            "severity": self.severity.value,
            "title": self.title,
            "description": self.description,
            "field_path": self.field_path,
            "recommendation": self.recommendation,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class ValidationResult:
    """Result of PCI-DSS validation."""
    
    is_compliant: bool
    findings: list[ValidationFinding] = field(default_factory=list)
    validated_at: datetime = field(default_factory=datetime.utcnow)
    context: dict[str, Any] = field(default_factory=dict)
    
    @property
    def critical_count(self) -> int:
        """Count critical findings."""
        return sum(1 for f in self.findings if f.severity == ValidationSeverity.CRITICAL)
    
    @property
    def high_count(self) -> int:
        """Count high severity findings."""
        return sum(1 for f in self.findings if f.severity == ValidationSeverity.HIGH)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "is_compliant": self.is_compliant,
            "validated_at": self.validated_at.isoformat(),
            "findings_count": len(self.findings),
            "critical_count": self.critical_count,
            "high_count": self.high_count,
            "findings": [f.to_dict() for f in self.findings],
            "context": self.context,
        }


class PCIDSSValidator:
    """
    PCI-DSS compliance validator.
    
    Validates payment data handling for compliance
    with PCI-DSS requirements.
    """
    
    # Patterns for detecting card data
    PAN_PATTERN = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
    CVV_PATTERN = re.compile(r"\b\d{3,4}\b")
    EXPIRY_PATTERN = re.compile(r"\b(0[1-9]|1[0-2])/?([0-9]{2}|[0-9]{4})\b")
    
    # Fields that should never contain clear PAN
    PROHIBITED_CLEAR_PAN_FIELDS = {
        "log", "logs", "debug", "trace", "audit",
        "error", "exception", "message", "response",
        "request_body", "response_body",
    }
    
    def __init__(self) -> None:
        """Initialize the validator."""
        logger.info("PCI-DSS validator initialized")
    
    def validate_data(
        self,
        data: dict[str, Any],
        context: str = "general",
    ) -> ValidationResult:
        """
        Validate data for PCI-DSS compliance.
        
        Args:
            data: Data to validate.
            context: Validation context (e.g., "log", "api_response").
            
        Returns:
            Validation result.
        """
        findings: list[ValidationFinding] = []
        
        # Check for stored card data
        pan_findings = self._check_pan_storage(data, context)
        findings.extend(pan_findings)
        
        # Check for CVV storage (never allowed)
        cvv_findings = self._check_cvv_storage(data)
        findings.extend(cvv_findings)
        
        # Check for proper masking
        masking_findings = self._check_masking(data)
        findings.extend(masking_findings)
        
        is_compliant = not any(
            f.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.HIGH]
            for f in findings
        )
        
        return ValidationResult(
            is_compliant=is_compliant,
            findings=findings,
            context={"validation_context": context},
        )
    
    def validate_log_entry(
        self,
        log_entry: dict[str, Any],
    ) -> ValidationResult:
        """
        Validate a log entry for PCI-DSS compliance.
        
        Logs must never contain full PAN or CVV.
        
        Args:
            log_entry: Log entry to validate.
            
        Returns:
            Validation result.
        """
        return self.validate_data(log_entry, context="log")
    
    def validate_api_response(
        self,
        response: dict[str, Any],
    ) -> ValidationResult:
        """
        Validate an API response for PCI-DSS compliance.
        
        Args:
            response: API response to validate.
            
        Returns:
            Validation result.
        """
        return self.validate_data(response, context="api_response")
    
    def validate_transmission_security(
        self,
        url: str,
        headers: dict[str, str],
    ) -> ValidationResult:
        """
        Validate transmission security (Requirement 4).
        
        Args:
            url: URL being accessed.
            headers: Request headers.
            
        Returns:
            Validation result.
        """
        findings: list[ValidationFinding] = []
        
        # Check for HTTPS
        if not url.startswith("https://"):
            findings.append(ValidationFinding(
                requirement=PCIDSSRequirement.REQ_4,
                severity=ValidationSeverity.CRITICAL,
                title="Insecure transmission",
                description=f"Cardholder data transmitted over non-HTTPS: {url}",
                recommendation="Use HTTPS for all transmission of cardholder data",
            ))
        
        # Check for weak TLS headers
        if "strict-transport-security" not in {h.lower() for h in headers}:
            findings.append(ValidationFinding(
                requirement=PCIDSSRequirement.REQ_4,
                severity=ValidationSeverity.MEDIUM,
                title="Missing HSTS header",
                description="Strict-Transport-Security header not present",
                recommendation="Add HSTS header to enforce HTTPS",
            ))
        
        is_compliant = not any(
            f.severity == ValidationSeverity.CRITICAL
            for f in findings
        )
        
        return ValidationResult(
            is_compliant=is_compliant,
            findings=findings,
            context={"url": url},
        )
    
    def validate_access_control(
        self,
        user_role: str,
        resource: str,
        action: str,
        has_mfa: bool = False,
    ) -> ValidationResult:
        """
        Validate access control (Requirements 7, 8).
        
        Args:
            user_role: User's role.
            resource: Resource being accessed.
            action: Action being performed.
            has_mfa: Whether MFA was used.
            
        Returns:
            Validation result.
        """
        findings: list[ValidationFinding] = []
        
        # Check for MFA on sensitive resources
        sensitive_resources = ["pan", "cardholder_data", "encryption_keys", "admin"]
        
        if any(s in resource.lower() for s in sensitive_resources):
            if not has_mfa:
                findings.append(ValidationFinding(
                    requirement=PCIDSSRequirement.REQ_8,
                    severity=ValidationSeverity.HIGH,
                    title="Missing MFA",
                    description=f"Access to sensitive resource '{resource}' without MFA",
                    recommendation="Require MFA for all access to sensitive resources",
                ))
        
        # Check for least privilege
        admin_actions = ["delete", "modify_security", "export_all", "decrypt"]
        if action in admin_actions and user_role not in ["admin", "security_admin"]:
            findings.append(ValidationFinding(
                requirement=PCIDSSRequirement.REQ_7,
                severity=ValidationSeverity.HIGH,
                title="Privilege escalation",
                description=f"User with role '{user_role}' attempting '{action}' on '{resource}'",
                recommendation="Implement least privilege access control",
            ))
        
        is_compliant = not any(
            f.severity in [ValidationSeverity.CRITICAL, ValidationSeverity.HIGH]
            for f in findings
        )
        
        return ValidationResult(
            is_compliant=is_compliant,
            findings=findings,
            context={
                "user_role": user_role,
                "resource": resource,
                "action": action,
            },
        )
    
    def _check_pan_storage(
        self,
        data: dict[str, Any],
        context: str,
        path: str = "",
    ) -> list[ValidationFinding]:
        """Check for improper PAN storage."""
        findings: list[ValidationFinding] = []
        
        for key, value in data.items():
            current_path = f"{path}.{key}" if path else key
            
            if isinstance(value, dict):
                findings.extend(self._check_pan_storage(value, context, current_path))
            elif isinstance(value, str):
                # Check for PAN pattern
                if self.PAN_PATTERN.search(value):
                    # Check if it's masked (last 4 digits only)
                    if not self._is_properly_masked(value):
                        severity = ValidationSeverity.CRITICAL
                        
                        # Extra critical if in prohibited fields
                        field_name = key.lower()
                        if any(p in field_name for p in self.PROHIBITED_CLEAR_PAN_FIELDS):
                            severity = ValidationSeverity.CRITICAL
                        
                        findings.append(ValidationFinding(
                            requirement=PCIDSSRequirement.REQ_3,
                            severity=severity,
                            title="Unmasked PAN detected",
                            description=f"Full PAN found in field: {current_path}",
                            field_path=current_path,
                            recommendation="Mask PAN to show only last 4 digits",
                        ))
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, dict):
                        findings.extend(self._check_pan_storage(
                            item, context, f"{current_path}[{i}]"
                        ))
        
        return findings
    
    def _check_cvv_storage(
        self,
        data: dict[str, Any],
        path: str = "",
    ) -> list[ValidationFinding]:
        """Check for CVV storage (never allowed)."""
        findings: list[ValidationFinding] = []
        
        cvv_field_names = {"cvv", "cvc", "cv2", "cvv2", "security_code", "card_security_code"}
        
        for key, value in data.items():
            current_path = f"{path}.{key}" if path else key
            
            if isinstance(value, dict):
                findings.extend(self._check_cvv_storage(value, current_path))
            elif key.lower() in cvv_field_names:
                # CVV should never be stored
                if value and str(value).strip():
                    findings.append(ValidationFinding(
                        requirement=PCIDSSRequirement.REQ_3,
                        severity=ValidationSeverity.CRITICAL,
                        title="CVV storage detected",
                        description=f"CVV/CVC found in field: {current_path}",
                        field_path=current_path,
                        recommendation="Never store CVV/CVC after authorization",
                    ))
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, dict):
                        findings.extend(self._check_cvv_storage(
                            item, f"{current_path}[{i}]"
                        ))
        
        return findings
    
    def _check_masking(
        self,
        data: dict[str, Any],
        path: str = "",
    ) -> list[ValidationFinding]:
        """Check for proper masking of card data."""
        findings: list[ValidationFinding] = []
        
        pan_field_names = {"pan", "card_number", "account_number", "primary_account_number"}
        
        for key, value in data.items():
            current_path = f"{path}.{key}" if path else key
            
            if isinstance(value, dict):
                findings.extend(self._check_masking(value, current_path))
            elif key.lower() in pan_field_names and isinstance(value, str):
                if value and not self._is_properly_masked(value):
                    findings.append(ValidationFinding(
                        requirement=PCIDSSRequirement.REQ_3,
                        severity=ValidationSeverity.HIGH,
                        title="Improper masking",
                        description=f"PAN field not properly masked: {current_path}",
                        field_path=current_path,
                        recommendation="Mask PAN to show only last 4 digits (e.g., ****1234)",
                    ))
        
        return findings
    
    def _is_properly_masked(self, value: str) -> bool:
        """Check if a value is properly masked."""
        # Remove spaces and dashes
        clean = re.sub(r"[-\s]", "", value)
        
        # Check if it contains too many consecutive digits
        digit_sequences = re.findall(r"\d{5,}", clean)
        
        if digit_sequences:
            return False
        
        # Check for masking characters
        if "*" in value or "X" in value.upper():
            # Should have masking with only last 4 visible
            visible_digits = re.findall(r"\d", clean)
            return len(visible_digits) <= 4
        
        return len(re.findall(r"\d", clean)) <= 4
    
    def mask_pan(self, pan: str) -> str:
        """
        Properly mask a PAN.
        
        Args:
            pan: Full PAN.
            
        Returns:
            Masked PAN showing only last 4 digits.
        """
        clean = re.sub(r"[^0-9]", "", pan)
        if len(clean) < 13:
            return "*" * len(pan)
        
        last_4 = clean[-4:]
        return "*" * (len(clean) - 4) + last_4
    
    def generate_compliance_report(
        self,
        validation_results: list[ValidationResult],
    ) -> dict[str, Any]:
        """
        Generate a PCI-DSS compliance summary report.
        
        Args:
            validation_results: List of validation results.
            
        Returns:
            Compliance report.
        """
        all_findings: list[ValidationFinding] = []
        for result in validation_results:
            all_findings.extend(result.findings)
        
        # Group by requirement
        by_requirement: dict[str, list[ValidationFinding]] = {}
        for finding in all_findings:
            req = finding.requirement.value
            if req not in by_requirement:
                by_requirement[req] = []
            by_requirement[req].append(finding)
        
        # Calculate compliance score
        total_checks = len(validation_results)
        compliant_checks = sum(1 for r in validation_results if r.is_compliant)
        
        return {
            "generated_at": datetime.utcnow().isoformat(),
            "summary": {
                "total_validations": total_checks,
                "compliant_count": compliant_checks,
                "compliance_rate": compliant_checks / max(1, total_checks),
                "total_findings": len(all_findings),
                "critical_findings": sum(
                    1 for f in all_findings
                    if f.severity == ValidationSeverity.CRITICAL
                ),
                "high_findings": sum(
                    1 for f in all_findings
                    if f.severity == ValidationSeverity.HIGH
                ),
            },
            "by_requirement": {
                req: {
                    "finding_count": len(findings),
                    "findings": [f.to_dict() for f in findings],
                }
                for req, findings in by_requirement.items()
            },
            "recommendations": list(set(
                f.recommendation
                for f in all_findings
                if f.recommendation
            )),
        }


# Global PCI-DSS validator instance
_pci_validator: Optional[PCIDSSValidator] = None


def get_pci_validator() -> PCIDSSValidator:
    """Get or create the global PCI-DSS validator."""
    global _pci_validator
    if _pci_validator is None:
        _pci_validator = PCIDSSValidator()
    return _pci_validator
