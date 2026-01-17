"""
API Dependencies

Shared state and dependencies for FastAPI routes.
This module breaks circular imports between main.py and routes.py.
"""

from __future__ import annotations

from typing import Any

# Global application state
app_state: dict[str, Any] = {}


def get_app_state() -> dict[str, Any]:
    """Get application state."""
    return app_state


def set_app_state(key: str, value: Any) -> None:
    """Set application state."""
    app_state[key] = value


def clear_app_state() -> None:
    """Clear application state."""
    app_state.clear()
