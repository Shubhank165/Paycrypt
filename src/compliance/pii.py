"""
PII Masking

Personal Identifiable Information detection and masking
for GDPR and privacy compliance.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, Pattern

from src.core.logging import get_logger

logger = get_logger(__name__)


class PIIType(Enum):
    """Types of PII data."""
    
    # Personal identifiers
    NAME = "name"
    EMAIL = "email"
    PHONE = "phone"
    SSN = "ssn"
    PASSPORT = "passport"
    DRIVER_LICENSE = "driver_license"
    
    # Financial data
    CREDIT_CARD = "credit_card"
    BANK_ACCOUNT = "bank_account"
    CVV = "cvv"
    
    # Location data
    ADDRESS = "address"
    IP_ADDRESS = "ip_address"
    GEOLOCATION = "geolocation"
    
    # Device identifiers
    DEVICE_ID = "device_id"
    MAC_ADDRESS = "mac_address"
    IMEI = "imei"
    
    # Other
    DATE_OF_BIRTH = "date_of_birth"
    BIOMETRIC = "biometric"
    HEALTH_DATA = "health_data"


@dataclass
class PIIPattern:
    """Pattern for detecting PII."""
    
    pii_type: PIIType
    pattern: Pattern[str]
    description: str
    mask_format: str = "***"  # How to mask


@dataclass
class PIIDetection:
    """Result of PII detection."""
    
    pii_type: PIIType
    original_value: str
    masked_value: str
    field_path: str
    start_pos: int
    end_pos: int


class PIIMasker:
    """
    PII detection and masking service.
    
    Detects and masks sensitive data in transactions
    and logs for privacy compliance.
    """
    
    # Common PII patterns
    PATTERNS: list[PIIPattern] = [
        PIIPattern(
            pii_type=PIIType.EMAIL,
            pattern=re.compile(
                r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
            ),
            description="Email address",
            mask_format="***@***.***",
        ),
        PIIPattern(
            pii_type=PIIType.CREDIT_CARD,
            pattern=re.compile(
                r"\b(?:\d{4}[-\s]?){3}\d{4}\b"
            ),
            description="Credit card number",
            mask_format="****-****-****-{last4}",
        ),
        PIIPattern(
            pii_type=PIIType.SSN,
            pattern=re.compile(
                r"\b\d{3}-\d{2}-\d{4}\b"
            ),
            description="Social Security Number",
            mask_format="***-**-{last4}",
        ),
        PIIPattern(
            pii_type=PIIType.PHONE,
            pattern=re.compile(
                r"\b(?:\+\d{1,3}[-\s]?)?\(?\d{3}\)?[-\s]?\d{3}[-\s]?\d{4}\b"
            ),
            description="Phone number",
            mask_format="(***) ***-{last4}",
        ),
        PIIPattern(
            pii_type=PIIType.IP_ADDRESS,
            pattern=re.compile(
                r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
            ),
            description="IP address",
            mask_format="{first}.***.***.***",
        ),
        PIIPattern(
            pii_type=PIIType.CVV,
            pattern=re.compile(
                r"\bcvv[\s:]*\d{3,4}\b",
                re.IGNORECASE,
            ),
            description="Card verification value",
            mask_format="CVV: ***",
        ),
    ]
    
    # Field names that typically contain PII
    SENSITIVE_FIELDS = {
        "name", "full_name", "first_name", "last_name",
        "email", "email_address",
        "phone", "phone_number", "mobile",
        "address", "street_address", "city", "zip", "postal_code",
        "ssn", "social_security",
        "card_number", "credit_card", "pan",
        "cvv", "cvc", "security_code",
        "account_number", "bank_account",
        "ip", "ip_address",
        "device_id", "device_fingerprint",
        "dob", "date_of_birth", "birth_date",
    }
    
    def __init__(
        self,
        salt: Optional[str] = None,
        preserve_format: bool = True,
    ) -> None:
        """
        Initialize the PII masker.
        
        Args:
            salt: Salt for hashing PII.
            preserve_format: Whether to preserve format when masking.
        """
        self.salt = salt or "paycrypt-default-salt"
        self.preserve_format = preserve_format
        
        logger.info("PII masker initialized")
    
    def detect_pii(self, text: str) -> list[PIIDetection]:
        """
        Detect PII in text.
        
        Args:
            text: Text to scan.
            
        Returns:
            List of PII detections.
        """
        detections = []
        
        for pii_pattern in self.PATTERNS:
            for match in pii_pattern.pattern.finditer(text):
                original = match.group()
                masked = self._mask_value(original, pii_pattern)
                
                detections.append(PIIDetection(
                    pii_type=pii_pattern.pii_type,
                    original_value=original,
                    masked_value=masked,
                    field_path="",
                    start_pos=match.start(),
                    end_pos=match.end(),
                ))
        
        return detections
    
    def mask_text(self, text: str) -> str:
        """
        Mask all PII in text.
        
        Args:
            text: Text containing potential PII.
            
        Returns:
            Text with PII masked.
        """
        result = text
        
        # Get all detections
        detections = self.detect_pii(text)
        
        # Sort by position descending to avoid offset issues
        detections.sort(key=lambda d: d.start_pos, reverse=True)
        
        # Apply masks
        for detection in detections:
            result = (
                result[:detection.start_pos] +
                detection.masked_value +
                result[detection.end_pos:]
            )
        
        return result
    
    def mask_dict(
        self,
        data: dict[str, Any],
        path: str = "",
    ) -> dict[str, Any]:
        """
        Mask PII in a dictionary.
        
        Args:
            data: Dictionary to mask.
            path: Current path for nested fields.
            
        Returns:
            Dictionary with PII masked.
        """
        result = {}
        
        for key, value in data.items():
            current_path = f"{path}.{key}" if path else key
            
            if isinstance(value, dict):
                result[key] = self.mask_dict(value, current_path)
            elif isinstance(value, list):
                result[key] = [
                    self.mask_dict(item, f"{current_path}[{i}]")
                    if isinstance(item, dict) else
                    self._mask_field_value(key, item)
                    for i, item in enumerate(value)
                ]
            elif isinstance(value, str):
                result[key] = self._mask_field_value(key, value)
            else:
                result[key] = value
        
        return result
    
    def _mask_field_value(self, field_name: str, value: str) -> str:
        """Mask a field value based on field name and content."""
        # Check if field is known sensitive
        if field_name.lower() in self.SENSITIVE_FIELDS:
            return self._generate_masked_value(value)
        
        # Check content for PII patterns
        return self.mask_text(value)
    
    def _mask_value(self, value: str, pattern: PIIPattern) -> str:
        """Mask a value according to pattern format."""
        if not self.preserve_format:
            return "***MASKED***"
        
        mask_format = pattern.mask_format
        
        # Handle special placeholders
        if "{last4}" in mask_format and len(value) >= 4:
            last4 = re.sub(r"[^0-9]", "", value)[-4:]
            mask_format = mask_format.replace("{last4}", last4)
        
        if "{first}" in mask_format:
            parts = value.split(".")
            if parts:
                mask_format = mask_format.replace("{first}", parts[0])
        
        return mask_format
    
    def _generate_masked_value(self, value: str) -> str:
        """Generate a masked version of a value."""
        if not value:
            return value
        
        # Preserve some structure
        if len(value) <= 4:
            return "*" * len(value)
        
        # Show first and last characters
        return value[0] + "*" * (len(value) - 2) + value[-1]
    
    def hash_pii(self, value: str) -> str:
        """
        Generate a consistent hash for PII.
        
        Useful for joining data without exposing PII.
        
        Args:
            value: PII value to hash.
            
        Returns:
            SHA-256 hash of the salted value.
        """
        salted = f"{self.salt}:{value}".encode("utf-8")
        return hashlib.sha256(salted).hexdigest()
    
    def tokenize_pii(
        self,
        value: str,
        pii_type: PIIType,
    ) -> str:
        """
        Generate a reversible token for PII.
        
        Note: Actual implementation would use a secure token vault.
        
        Args:
            value: PII value to tokenize.
            pii_type: Type of PII.
            
        Returns:
            Token representing the PII.
        """
        # Generate deterministic token
        token_input = f"{pii_type.value}:{value}"
        token_hash = hashlib.sha256(
            f"{self.salt}:{token_input}".encode()
        ).hexdigest()[:16]
        
        return f"tok_{pii_type.value}_{token_hash}"
    
    def is_sensitive_field(self, field_name: str) -> bool:
        """Check if a field name is sensitive."""
        return field_name.lower() in self.SENSITIVE_FIELDS
    
    def get_pii_types_in_data(
        self,
        data: dict[str, Any],
    ) -> set[PIIType]:
        """
        Get all PII types present in data.
        
        Args:
            data: Data to analyze.
            
        Returns:
            Set of detected PII types.
        """
        pii_types = set()
        
        def scan_value(value: Any) -> None:
            if isinstance(value, str):
                detections = self.detect_pii(value)
                for detection in detections:
                    pii_types.add(detection.pii_type)
            elif isinstance(value, dict):
                for v in value.values():
                    scan_value(v)
            elif isinstance(value, list):
                for item in value:
                    scan_value(item)
        
        scan_value(data)
        
        return pii_types


# Global PII masker instance
_pii_masker: Optional[PIIMasker] = None


def get_pii_masker() -> PIIMasker:
    """Get or create the global PII masker."""
    global _pii_masker
    if _pii_masker is None:
        _pii_masker = PIIMasker()
    return _pii_masker
