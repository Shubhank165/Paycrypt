"""
Utility Functions

Common utility functions used throughout the PayCrypt platform.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import UUID, uuid4

from src.core.config import get_settings


def generate_id(prefix: str = "") -> str:
    """
    Generate a unique identifier with optional prefix.
    
    Args:
        prefix: Optional prefix for the ID (e.g., "txn", "mdl").
        
    Returns:
        A unique identifier string.
    """
    unique_id = str(uuid4())
    if prefix:
        return f"{prefix}_{unique_id}"
    return unique_id


def mask_identifier(
    identifier: str,
    visible_chars: int = 4,
    mask_char: str = "*",
) -> str:
    """
    Mask an identifier for privacy-safe logging.
    
    Args:
        identifier: The identifier to mask.
        visible_chars: Number of characters to leave visible at the end.
        mask_char: Character to use for masking.
        
    Returns:
        Masked identifier.
    """
    if len(identifier) <= visible_chars:
        return mask_char * len(identifier)
    
    masked_length = len(identifier) - visible_chars
    return mask_char * masked_length + identifier[-visible_chars:]


def pseudonymize(
    value: str,
    salt: Optional[str] = None,
) -> str:
    """
    Create a consistent pseudonym for a value.
    
    Uses HMAC-SHA256 for deterministic pseudonymization,
    allowing joins without exposing raw identifiers.
    
    Args:
        value: The value to pseudonymize.
        salt: Optional salt (uses config default if not provided).
        
    Returns:
        Pseudonymized value (hex string).
    """
    if salt is None:
        settings = get_settings()
        salt = settings.compliance.pseudonymization_salt
    
    return hmac.new(
        salt.encode(),
        value.encode(),
        hashlib.sha256,
    ).hexdigest()[:32]


def compute_hash(data: bytes) -> str:
    """
    Compute SHA-256 hash of data.
    
    Args:
        data: Bytes to hash.
        
    Returns:
        Hex-encoded hash string.
    """
    return hashlib.sha256(data).hexdigest()


def utc_now() -> datetime:
    """Get current UTC datetime with timezone info."""
    return datetime.now(timezone.utc)


def timestamp_ms() -> int:
    """Get current Unix timestamp in milliseconds."""
    return int(utc_now().timestamp() * 1000)


def parse_iso_timestamp(ts_string: str) -> datetime:
    """
    Parse an ISO format timestamp string.
    
    Args:
        ts_string: ISO format timestamp.
        
    Returns:
        Parsed datetime with UTC timezone.
    """
    dt = datetime.fromisoformat(ts_string.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def safe_dict_get(
    data: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    """
    Safely get a nested value from a dictionary.
    
    Args:
        data: The dictionary to traverse.
        *keys: Sequence of keys to follow.
        default: Default value if key not found.
        
    Returns:
        The value at the nested path or default.
    """
    current = data
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def chunk_list(lst: list[Any], chunk_size: int) -> list[list[Any]]:
    """
    Split a list into chunks of specified size.
    
    Args:
        lst: The list to chunk.
        chunk_size: Maximum size of each chunk.
        
    Returns:
        List of chunks.
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def generate_secure_token(length: int = 32) -> str:
    """
    Generate a cryptographically secure random token.
    
    Args:
        length: Length of the token in bytes.
        
    Returns:
        Hex-encoded token string.
    """
    return secrets.token_hex(length)


class Timer:
    """
    Simple context manager for timing operations.
    
    Example:
        with Timer() as t:
            do_something()
        print(f"Operation took {t.elapsed_ms}ms")
    """
    
    def __init__(self) -> None:
        """Initialize timer."""
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
    
    def __enter__(self) -> "Timer":
        """Start timing."""
        import time
        self.start_time = time.perf_counter()
        return self
    
    def __exit__(self, *args: Any) -> None:
        """Stop timing."""
        import time
        self.end_time = time.perf_counter()
    
    @property
    def elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        if self.start_time is None or self.end_time is None:
            return 0.0
        return (self.end_time - self.start_time) * 1000
    
    @property
    def elapsed_seconds(self) -> float:
        """Get elapsed time in seconds."""
        return self.elapsed_ms / 1000
