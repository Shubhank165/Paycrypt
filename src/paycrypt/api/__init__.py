"""Real-time API package for fraud detection."""

from paycrypt.api.endpoints import create_app
from paycrypt.api.models import (
    BatchRiskRequest,
    BatchRiskResponse,
    ExplanationResponse,
    HealthResponse,
    RiskResponse,
    TransactionRequest,
)
from paycrypt.api.pipeline import (
    InferencePipeline,
    PipelineConfig,
    PipelineMetrics,
)

__all__ = [
    # FastAPI app
    "create_app",
    # Request/Response models
    "TransactionRequest",
    "RiskResponse",
    "BatchRiskRequest",
    "BatchRiskResponse",
    "ExplanationResponse",
    "HealthResponse",
    # Pipeline
    "PipelineConfig",
    "PipelineMetrics",
    "InferencePipeline",
]
