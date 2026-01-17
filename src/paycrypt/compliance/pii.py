"""
PII (Personally Identifiable Information) Handling.

GDPR and PCI-DSS compliant data masking and handling.
"""
from __future__ import annotations
import hashlib
import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


class PIIType(Enum):
    """Types of personally identifiable information."""

    EMAIL = auto()
    PHONE = auto()
    CREDIT_CARD = auto()
    SSN = auto()
    IP_ADDRESS = auto()
    NAME = auto()
    ADDRESS = auto()
    DATE_OF_BIRTH = auto()
    ACCOUNT_NUMBER = auto()
    DEVICE_ID = auto()
    CUSTOMER_ID = auto()


@dataclass
class PIIPattern:
    """Pattern for detecting PII."""

    pii_type: PIIType
    pattern: re.Pattern
    mask_format: str
    description: str


class PIIMasker:
    """
    Mask PII data for GDPR compliance.

    Provides reversible and irreversible masking options.
    """

    # PII detection patterns
    PATTERNS = [
        PIIPattern(
            pii_type=PIIType.EMAIL,
            pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
            mask_format="***@***.***",
            description="Email address",
        ),
        PIIPattern(
            pii_type=PIIType.CREDIT_CARD,
            pattern=re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
            mask_format="****-****-****-{last4}",
            description="Credit card number",
        ),
        PIIPattern(
            pii_type=PIIType.PHONE,
            pattern=re.compile(r"\b(?:\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"),
            mask_format="***-***-{last4}",
            description="Phone number",
        ),
        PIIPattern(
            pii_type=PIIType.SSN,
            pattern=re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),
            mask_format="***-**-{last4}",
            description="Social Security Number",
        ),
        PIIPattern(
            pii_type=PIIType.IP_ADDRESS,
            pattern=re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
            mask_format="{first}.{second}.***.***",
            description="IP address",
        ),
    ]

    def __init__(
        self,
        salt: str = "paycrypt-pii-salt",
        hash_algorithm: str = "sha256",
    ) -> None:
        """
        Initialize PII masker.

        Args:
            salt: Salt for hashing.
            hash_algorithm: Hash algorithm to use.
        """
        self._salt = salt
        self._hash_algorithm = hash_algorithm
        self._patterns = {p.pii_type: p for p in self.PATTERNS}

        logger.info("pii_masker_initialized")

    def mask(
        self,
        value: str,
        pii_type: PIIType | None = None,
        reversible: bool = False,
    ) -> str:
        """
        Mask a PII value.

        Args:
            value: Value to mask.
            pii_type: Type of PII (auto-detected if not provided).
            reversible: Whether masking should be reversible.

        Returns:
            Masked value.
        """
        if not value:
            return value

        # Auto-detect PII type if not provided
        if pii_type is None:
            pii_type = self._detect_pii_type(value)

        if reversible:
            return self._mask_reversible(value, pii_type)
        else:
            return self._mask_irreversible(value, pii_type)

    def _detect_pii_type(self, value: str) -> PIIType | None:
        """Detect PII type from value."""
        for pattern in self.PATTERNS:
            if pattern.pattern.fullmatch(value):
                return pattern.pii_type
        return None

    def _mask_irreversible(
        self,
        value: str,
        pii_type: PIIType | None,
    ) -> str:
        """Apply irreversible masking."""
        if pii_type == PIIType.CREDIT_CARD:
            # Keep last 4 digits for PCI-DSS compliance
            digits = re.sub(r"\D", "", value)
            return f"****-****-****-{digits[-4:]}"

        elif pii_type == PIIType.EMAIL:
            parts = value.split("@")
            if len(parts) == 2:
                local = parts[0]
                domain = parts[1]
                masked_local = local[0] + "*" * (len(local) - 1) if local else "***"
                return f"{masked_local}@{domain}"
            return "***@***.***"

        elif pii_type == PIIType.PHONE:
            digits = re.sub(r"\D", "", value)
            return f"***-***-{digits[-4:]}" if len(digits) >= 4 else "***-***-****"

        elif pii_type == PIIType.SSN:
            digits = re.sub(r"\D", "", value)
            return f"***-**-{digits[-4:]}" if len(digits) >= 4 else "***-**-****"

        elif pii_type == PIIType.IP_ADDRESS:
            parts = value.split(".")
            if len(parts) == 4:
                return f"{parts[0]}.{parts[1]}.***.***"
            return "***.***.***.***"

        # Default: mask all but first and last character
        if len(value) > 2:
            return value[0] + "*" * (len(value) - 2) + value[-1]
        return "*" * len(value)

    def _mask_reversible(
        self,
        value: str,
        pii_type: PIIType | None,
    ) -> str:
        """Apply reversible masking (tokenization)."""
        # Create deterministic token
        token = self._tokenize(value)
        return f"TOKEN:{pii_type.name if pii_type else 'UNKNOWN'}:{token[:16]}"

    def _tokenize(self, value: str) -> str:
        """Create a deterministic token for a value."""
        salted = f"{self._salt}:{value}"
        hash_obj = hashlib.new(self._hash_algorithm, salted.encode())
        return hash_obj.hexdigest()

    def mask_dict(
        self,
        data: dict[str, Any],
        fields_to_mask: list[str] | None = None,
        reversible: bool = False,
    ) -> dict[str, Any]:
        """
        Mask PII fields in a dictionary.

        Args:
            data: Dictionary containing PII.
            fields_to_mask: Specific fields to mask.
            reversible: Whether masking is reversible.

        Returns:
            Dictionary with masked values.
        """
        masked = data.copy()

        # Default sensitive fields
        sensitive_fields = fields_to_mask or [
            "email",
            "phone",
            "card_number",
            "ssn",
            "ip_address",
            "customer_id",
            "device_fingerprint",
            "card_id",
        ]

        for field in sensitive_fields:
            if field in masked and masked[field]:
                masked[field] = self.mask(str(masked[field]), reversible=reversible)

        return masked

    def mask_text(self, text: str) -> str:
        """
        Mask all detected PII in free text.

        Args:
            text: Text potentially containing PII.

        Returns:
            Text with PII masked.
        """
        masked = text

        for pattern in self.PATTERNS:
            def replacer(match: re.Match) -> str:
                return self._mask_irreversible(match.group(0), pattern.pii_type)

            masked = pattern.pattern.sub(replacer, masked)

        return masked


class SensitiveDataHandler:
    """
    Handle sensitive data with encryption and access control.

    Provides secure storage and retrieval of PII.
    """

    def __init__(
        self,
        encryption_key: bytes | None = None,
        masker: PIIMasker | None = None,
    ) -> None:
        """
        Initialize sensitive data handler.

        Args:
            encryption_key: AES encryption key.
            masker: PII masker instance.
        """
        self._masker = masker or PIIMasker()
        self._encryption_key = encryption_key

        # In-memory storage for demo (use secure storage in production)
        self._secure_store: dict[str, bytes] = {}

        logger.info("sensitive_data_handler_initialized")

    def store_pii(
        self,
        key: str,
        value: str,
        pii_type: PIIType,
    ) -> str:
        """
        Store PII securely and return a token.

        Args:
            key: Storage key.
            value: PII value to store.
            pii_type: Type of PII.

        Returns:
            Token for retrieval.
        """
        # Encrypt value
        encrypted = self._encrypt(value)
        self._secure_store[key] = encrypted

        # Return masked token
        token = self._masker.mask(value, pii_type, reversible=True)

        logger.info(
            "pii_stored",
            key=key,
            pii_type=pii_type.name,
        )

        return token

    def retrieve_pii(
        self,
        key: str,
        requester_id: str,
        purpose: str,
    ) -> str | None:
        """
        Retrieve PII with access logging.

        Args:
            key: Storage key.
            requester_id: ID of requester.
            purpose: Purpose of access.

        Returns:
            Original PII value or None.
        """
        if key not in self._secure_store:
            return None

        # Log access
        logger.info(
            "pii_accessed",
            key=key,
            requester=requester_id,
            purpose=purpose,
        )

        encrypted = self._secure_store[key]
        return self._decrypt(encrypted)

    def delete_pii(
        self,
        key: str,
        reason: str,
    ) -> bool:
        """
        Delete PII (GDPR right to erasure).

        Args:
            key: Storage key.
            reason: Reason for deletion.

        Returns:
            True if deleted.
        """
        if key in self._secure_store:
            del self._secure_store[key]

            logger.info(
                "pii_deleted",
                key=key,
                reason=reason,
            )
            return True

        return False

    def _encrypt(self, value: str) -> bytes:
        """Encrypt a value."""
        # Placeholder - use proper AES encryption in production
        if self._encryption_key:
            from paycrypt.federated.encryption import AESEncryption
            encryptor = AESEncryption(self._encryption_key)
            return encryptor.encrypt(value.encode())
        return value.encode()

    def _decrypt(self, encrypted: bytes) -> str:
        """Decrypt a value."""
        # Placeholder - use proper AES decryption in production
        if self._encryption_key:
            from paycrypt.federated.encryption import AESEncryption
            encryptor = AESEncryption(self._encryption_key)
            return encryptor.decrypt(encrypted).decode()
        return encrypted.decode()

    def export_user_data(
        self,
        user_id: str,
    ) -> dict[str, Any]:
        """
        Export all user data (GDPR data portability).

        Args:
            user_id: User identifier.

        Returns:
            All stored user data.
        """
        user_data: dict[str, Any] = {}

        # Find all keys associated with user
        prefix = f"user:{user_id}:"
        for key in self._secure_store:
            if key.startswith(prefix):
                field = key.replace(prefix, "")
                value = self._decrypt(self._secure_store[key])
                user_data[field] = value

        logger.info(
            "user_data_exported",
            user_id=user_id,
            fields_count=len(user_data),
        )

        return user_data


class DataMinimizer:
    """
    Minimize data collection per GDPR principle.

    Ensures only necessary data is collected and retained.
    """

    def __init__(self) -> None:
        """Initialize data minimizer."""
        # Define minimum required fields per use case
        self._required_fields = {
            "fraud_detection": {
                "transaction_id",
                "timestamp",
                "amount",
                "currency",
                "merchant_category_code",
            },
            "risk_scoring": {
                "transaction_id",
                "amount",
                "is_online",
                "country_code",
            },
            "explanation": {
                "transaction_id",
                "risk_score",
            },
        }

        logger.info("data_minimizer_initialized")

    def minimize(
        self,
        data: dict[str, Any],
        purpose: str,
    ) -> dict[str, Any]:
        """
        Remove unnecessary fields based on purpose.

        Args:
            data: Input data.
            purpose: Processing purpose.

        Returns:
            Minimized data.
        """
        required = self._required_fields.get(purpose, set())

        if not required:
            logger.warning(
                "unknown_purpose",
                purpose=purpose,
            )
            return data

        minimized = {k: v for k, v in data.items() if k in required}

        removed_count = len(data) - len(minimized)
        if removed_count > 0:
            logger.debug(
                "data_minimized",
                purpose=purpose,
                removed_fields=removed_count,
            )

        return minimized

    def add_purpose_fields(
        self,
        purpose: str,
        fields: set[str],
    ) -> None:
        """Add required fields for a purpose."""
        if purpose in self._required_fields:
            self._required_fields[purpose].update(fields)
        else:
            self._required_fields[purpose] = fields
