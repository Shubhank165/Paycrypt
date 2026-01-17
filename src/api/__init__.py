"""
API Package

FastAPI REST endpoints for transaction ingestion,
fraud inference, and system health monitoring.
"""

from src.api.main import create_app, app
from src.api.routes import (
    health_router,
    transactions_router,
    inference_router,
    models_router,
    agents_router,
)

__all__ = [
    "create_app",
    "app",
    "health_router",
    "transactions_router",
    "inference_router",
    "models_router",
    "agents_router",
]
