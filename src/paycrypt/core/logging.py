"""
Structured logging configuration for PayCrypt.

Uses structlog for structured, JSON-formatted logging in production
and human-readable console output in development.
"""

import logging
import sys
from typing import Any

import structlog
from structlog.types import Processor

from paycrypt.core.config import settings


def _add_institution_id(
    logger: logging.Logger, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Add institution ID to all log events."""
    event_dict["institution_id"] = settings.institution_id
    return event_dict


def _add_environment(
    logger: logging.Logger, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Add environment to all log events."""
    event_dict["environment"] = settings.environment
    return event_dict


def _mask_pii(
    logger: logging.Logger, method_name: str, event_dict: dict[str, Any]
) -> dict[str, Any]:
    """Mask PII fields in log events."""
    if not settings.compliance.pii_masking_enabled:
        return event_dict

    pii_fields = {
        "card_number",
        "account_number",
        "ssn",
        "email",
        "phone",
        "ip_address",
        "customer_id",
        "name",
        "address",
    }

    def mask_value(value: str) -> str:
        if len(value) <= 4:
            return "****"
        return f"****{value[-4:]}"

    for key in list(event_dict.keys()):
        if key.lower() in pii_fields:
            if isinstance(event_dict[key], str):
                event_dict[key] = mask_value(event_dict[key])

    return event_dict


def setup_logging() -> None:
    """Configure structured logging for the application."""
    log_level = getattr(logging, settings.observability.log_level.upper(), logging.INFO)

    # Common processors
    common_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
        _add_institution_id,
        _add_environment,
        _mask_pii,
    ]

    if settings.observability.log_format == "json":
        # JSON formatting for production
        processors: list[Processor] = [
            *common_processors,
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]
    else:
        # Console formatting for development
        processors = [
            *common_processors,
            structlog.dev.ConsoleRenderer(colors=True),
        ]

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
        level=log_level,
    )

    # Reduce noise from external libraries
    for logger_name in ["httpx", "httpcore", "urllib3", "asyncio"]:
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """
    Get a structured logger instance.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        Configured structlog BoundLogger instance.
    """
    return structlog.get_logger(name)


# Context managers for adding context to logs
class LogContext:
    """Context manager for adding temporary context to logs."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize with context key-value pairs."""
        self.context = kwargs

    def __enter__(self) -> "LogContext":
        """Bind context variables."""
        structlog.contextvars.bind_contextvars(**self.context)
        return self

    def __exit__(self, *args: Any) -> None:
        """Unbind context variables."""
        for key in self.context:
            structlog.contextvars.unbind_contextvars(key)


def bind_context(**kwargs: Any) -> None:
    """Bind context variables for structured logging."""
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_context() -> None:
    """Clear all context variables."""
    structlog.contextvars.clear_contextvars()
