"""
Logging Configuration

Structured logging setup for the PayCrypt platform using structlog.
Ensures consistent, parseable logs across all components.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.types import Processor

from src.core.config import get_settings


def add_institution_id(
    logger: logging.Logger,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Add institution ID to all log entries."""
    settings = get_settings()
    event_dict["institution_id"] = settings.institution_id
    return event_dict


def mask_pii(
    logger: logging.Logger,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """
    Mask any potential PII in log entries.
    
    Scans for common PII field names and masks their values.
    """
    pii_fields = {
        "account_id",
        "card_number",
        "email",
        "phone",
        "name",
        "address",
        "ssn",
        "ip_address",
        "user_id",
    }
    
    for key, value in list(event_dict.items()):
        if any(pii in key.lower() for pii in pii_fields):
            if isinstance(value, str) and len(value) > 4:
                event_dict[key] = f"***{value[-4:]}"
            else:
                event_dict[key] = "***"
    
    return event_dict


def configure_logging(
    log_level: str = "INFO",
    json_format: bool = False,
    enable_pii_masking: bool = True,
) -> None:
    """
    Configure structured logging for the application.
    
    Args:
        log_level: The minimum log level to output.
        json_format: If True, output logs as JSON (for production).
        enable_pii_masking: If True, mask PII in log entries.
    """
    settings = get_settings()
    
    # Determine log level
    level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Build processor chain
    processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        add_institution_id,
    ]
    
    # Add PII masking if enabled
    if enable_pii_masking:
        processors.append(mask_pii)
    
    # Add final processors based on format
    if json_format or settings.is_production:
        processors.extend([
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ])
    else:
        processors.extend([
            structlog.processors.ExceptionPrettyPrinter(),
            structlog.dev.ConsoleRenderer(colors=True),
        ])
    
    # Configure structlog
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    
    # Configure standard library logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )
    
    # Set levels for noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a configured logger for a module.
    
    Args:
        name: The logger name (typically __name__).
        
    Returns:
        A configured structlog logger.
    """
    return structlog.get_logger(name)


class LogContext:
    """
    Context manager for adding temporary context to logs.
    
    Example:
        with LogContext(transaction_id="txn_123"):
            logger.info("Processing transaction")
    """
    
    def __init__(self, **kwargs: Any) -> None:
        """Initialize with context key-value pairs."""
        self.context = kwargs
        self._token = None
    
    def __enter__(self) -> "LogContext":
        """Bind context variables."""
        self._token = structlog.contextvars.bind_contextvars(**self.context)
        return self
    
    def __exit__(self, *args: Any) -> None:
        """Unbind context variables."""
        structlog.contextvars.unbind_contextvars(*self.context.keys())
