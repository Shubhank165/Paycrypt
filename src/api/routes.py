"""
API Routes

FastAPI route handlers for all endpoints.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from src.api.deps import get_app_state
from src.core.logging import get_logger
from src.core.types import (
    DecisionType,
    RiskLevel,
    Transaction,
)

logger = get_logger(__name__)


# =============================================================================
# Health Routes
# =============================================================================

health_router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response."""
    
    status: str = "healthy"
    version: str = "1.0.0"
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    components: dict[str, str] = Field(default_factory=dict)


class ReadinessResponse(BaseModel):
    """Readiness check response."""
    
    ready: bool = True
    checks: dict[str, bool] = Field(default_factory=dict)


@health_router.get("/", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Basic health check."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
    )


@health_router.get("/live")
async def liveness() -> dict[str, str]:
    """Kubernetes liveness probe."""
    return {"status": "alive"}


@health_router.get("/ready", response_model=ReadinessResponse)
async def readiness() -> ReadinessResponse:
    """Kubernetes readiness probe."""
    state = get_app_state()
    
    checks = {
        "event_bus": state.get("event_bus") is not None,
        "inference_service": state.get("inference_service") is not None,
        "agent_runner": state.get("agent_runner") is not None,
    }
    
    ready = all(checks.values())
    
    return ReadinessResponse(ready=ready, checks=checks)


@health_router.get("/metrics")
async def metrics() -> dict[str, Any]:
    """Get system metrics."""
    state = get_app_state()
    
    metrics: dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat(),
    }
    
    if "inference_service" in state:
        metrics["inference"] = state["inference_service"].get_metrics()
    
    if "agent_runner" in state:
        metrics["agents"] = state["agent_runner"].get_metrics()
    
    return metrics


# =============================================================================
# Transaction Routes
# =============================================================================

transactions_router = APIRouter()


class TransactionRequest(BaseModel):
    """Transaction submission request."""
    
    transaction_id: str = Field(..., description="Unique transaction ID")
    amount: float = Field(..., gt=0, description="Transaction amount")
    currency: str = Field(default="USD", description="Currency code")
    merchant_id: str = Field(..., description="Merchant identifier")
    customer_id: str = Field(..., description="Customer identifier")
    payment_method: str = Field(default="card", description="Payment method")
    card_present: bool = Field(default=True, description="Card present flag")
    country: Optional[str] = Field(None, description="Transaction country")
    ip_address: Optional[str] = Field(None, description="Customer IP address")
    device_id: Optional[str] = Field(None, description="Device identifier")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


class TransactionResponse(BaseModel):
    """Transaction submission response."""
    
    transaction_id: str
    message_id: str
    status: str = "accepted"
    timestamp: datetime = Field(default_factory=datetime.utcnow)


@transactions_router.post("/", response_model=TransactionResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_transaction(request: TransactionRequest) -> TransactionResponse:
    """
    Submit a transaction for processing.
    
    The transaction will be queued for fraud analysis.
    """
    state = get_app_state()
    stream = state.get("transaction_stream")
    
    if not stream:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Transaction stream not available",
        )
    
    transaction = Transaction(
        transaction_id=request.transaction_id,
        amount=request.amount,
        currency=request.currency,
        timestamp=datetime.utcnow(),
        merchant_id=request.merchant_id,
        customer_id=request.customer_id,
        payment_method=request.payment_method,
        card_present=request.card_present,
        country=request.country,
        ip_address=request.ip_address,
        device_id=request.device_id,
        metadata=request.metadata,
    )
    
    message_id = await stream.produce(transaction)
    
    logger.info(
        "Transaction submitted",
        transaction_id=request.transaction_id,
        message_id=message_id,
    )
    
    return TransactionResponse(
        transaction_id=request.transaction_id,
        message_id=message_id,
    )


@transactions_router.post("/batch", status_code=status.HTTP_202_ACCEPTED)
async def submit_batch(requests: list[TransactionRequest]) -> dict[str, Any]:
    """Submit multiple transactions for processing."""
    state = get_app_state()
    stream = state.get("transaction_stream")
    
    if not stream:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Transaction stream not available",
        )
    
    results = []
    for request in requests:
        transaction = Transaction(
            transaction_id=request.transaction_id,
            amount=request.amount,
            currency=request.currency,
            timestamp=datetime.utcnow(),
            merchant_id=request.merchant_id,
            customer_id=request.customer_id,
            payment_method=request.payment_method,
            card_present=request.card_present,
            country=request.country,
            ip_address=request.ip_address,
            device_id=request.device_id,
            metadata=request.metadata,
        )
        
        message_id = await stream.produce(transaction)
        results.append({
            "transaction_id": request.transaction_id,
            "message_id": message_id,
        })
    
    return {
        "submitted": len(results),
        "transactions": results,
    }


# =============================================================================
# Inference Routes
# =============================================================================

inference_router = APIRouter()


class InferenceRequest(BaseModel):
    """Fraud inference request."""
    
    transaction_id: str = Field(..., description="Unique transaction ID")
    amount: float = Field(..., gt=0, description="Transaction amount")
    currency: str = Field(default="USD", description="Currency code")
    merchant_id: str = Field(..., description="Merchant identifier")
    customer_id: str = Field(..., description="Customer identifier")
    payment_method: str = Field(default="card", description="Payment method")
    card_present: bool = Field(default=True, description="Card present flag")
    country: Optional[str] = Field(None, description="Transaction country")
    ip_address: Optional[str] = Field(None, description="Customer IP address")
    device_id: Optional[str] = Field(None, description="Device identifier")


class RiskScoreResponse(BaseModel):
    """Risk score response."""
    
    transaction_id: str
    score: float = Field(..., ge=0, le=1, description="Fraud probability")
    risk_level: str = Field(..., description="Risk level category")
    decision: str = Field(..., description="Recommended action")
    confidence: float = Field(..., ge=0, le=1, description="Model confidence")
    latency_ms: float = Field(..., description="Processing latency")
    model_version: str = Field(..., description="Model version used")
    cached: bool = Field(default=False, description="Whether result was cached")


@inference_router.post("/score", response_model=RiskScoreResponse)
async def score_transaction(request: InferenceRequest) -> RiskScoreResponse:
    """
    Get fraud risk score for a transaction.
    
    Synchronous endpoint for real-time scoring.
    Target latency: <150ms
    """
    state = get_app_state()
    inference_service = state.get("inference_service")
    
    if not inference_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service not available",
        )
    
    transaction = Transaction(
        transaction_id=request.transaction_id,
        amount=request.amount,
        currency=request.currency,
        timestamp=datetime.utcnow(),
        merchant_id=request.merchant_id,
        customer_id=request.customer_id,
        payment_method=request.payment_method,
        card_present=request.card_present,
        country=request.country,
        ip_address=request.ip_address,
        device_id=request.device_id,
    )
    
    start_time = time.time()
    
    try:
        result = await inference_service.predict(transaction)
    except Exception as e:
        logger.error(
            "Inference error",
            transaction_id=request.transaction_id,
            error=str(e),
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference failed: {str(e)}",
        )
    
    return RiskScoreResponse(
        transaction_id=request.transaction_id,
        score=result.risk_score.score,
        risk_level=result.risk_score.risk_level.value,
        decision=result.risk_score.decision.value,
        confidence=result.risk_score.confidence,
        latency_ms=result.latency_ms,
        model_version=result.model_version,
        cached=result.cached,
    )


@inference_router.post("/batch", response_model=list[RiskScoreResponse])
async def score_batch(requests: list[InferenceRequest]) -> list[RiskScoreResponse]:
    """Score multiple transactions in a batch."""
    state = get_app_state()
    inference_service = state.get("inference_service")
    
    if not inference_service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service not available",
        )
    
    transactions = [
        Transaction(
            transaction_id=req.transaction_id,
            amount=req.amount,
            currency=req.currency,
            timestamp=datetime.utcnow(),
            merchant_id=req.merchant_id,
            customer_id=req.customer_id,
            payment_method=req.payment_method,
            card_present=req.card_present,
            country=req.country,
            ip_address=req.ip_address,
            device_id=req.device_id,
        )
        for req in requests
    ]
    
    results = await inference_service.predict_batch(transactions)
    
    return [
        RiskScoreResponse(
            transaction_id=result.transaction_id,
            score=result.risk_score.score,
            risk_level=result.risk_score.risk_level.value,
            decision=result.risk_score.decision.value,
            confidence=result.risk_score.confidence,
            latency_ms=result.latency_ms,
            model_version=result.model_version,
            cached=result.cached,
        )
        for result in results
    ]


# =============================================================================
# Model Routes
# =============================================================================

models_router = APIRouter()


class ModelInfo(BaseModel):
    """Model information."""
    
    model_id: str
    version: str
    architecture: str
    created_at: datetime
    metrics: dict[str, float] = Field(default_factory=dict)
    is_active: bool = False


class ModelListResponse(BaseModel):
    """List of models response."""
    
    models: list[ModelInfo] = Field(default_factory=list)
    active_version: Optional[str] = None


@models_router.get("/", response_model=ModelListResponse)
async def list_models() -> ModelListResponse:
    """List available models."""
    # TODO: Integrate with model registry
    return ModelListResponse(
        models=[],
        active_version=None,
    )


@models_router.get("/{model_id}")
async def get_model(model_id: str) -> dict[str, Any]:
    """Get model details."""
    # TODO: Integrate with model registry
    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Model {model_id} not found",
    )


@models_router.post("/{model_id}/activate")
async def activate_model(model_id: str, version: str) -> dict[str, Any]:
    """Activate a specific model version."""
    # TODO: Integrate with model registry and inference service
    return {
        "model_id": model_id,
        "version": version,
        "status": "activated",
    }


# =============================================================================
# Agent Routes
# =============================================================================

agents_router = APIRouter()


class AgentStatus(BaseModel):
    """Agent status information."""
    
    agent_id: str
    type: str
    status: str


class AgentListResponse(BaseModel):
    """List of agents response."""
    
    running: bool
    agent_count: int
    agents: list[AgentStatus] = Field(default_factory=list)


@agents_router.get("/", response_model=AgentListResponse)
async def list_agents() -> AgentListResponse:
    """List registered agents."""
    state = get_app_state()
    runner = state.get("agent_runner")
    
    if not runner:
        return AgentListResponse(running=False, agent_count=0, agents=[])
    
    status_info = runner.get_status()
    
    agents = [
        AgentStatus(
            agent_id=agent_id,
            type=info["type"],
            status=info["status"],
        )
        for agent_id, info in status_info.get("agents", {}).items()
    ]
    
    return AgentListResponse(
        running=status_info.get("running", False),
        agent_count=status_info.get("agent_count", 0),
        agents=agents,
    )


@agents_router.get("/metrics")
async def get_agent_metrics() -> dict[str, Any]:
    """Get metrics from all agents."""
    state = get_app_state()
    runner = state.get("agent_runner")
    
    if not runner:
        return {}
    
    return runner.get_metrics()


class ChatRequest(BaseModel):
    """Chat request for analyst agent."""
    
    message: str = Field(..., description="User message")
    session_id: Optional[str] = Field(None, description="Session ID for context")


class ChatResponse(BaseModel):
    """Chat response from analyst agent."""
    
    response: str
    session_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


@agents_router.post("/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest) -> ChatResponse:
    """
    Chat with the analyst agent.
    
    For fraud investigation and policy questions.
    """
    state = get_app_state()
    runner = state.get("agent_runner")
    
    if not runner:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent runner not available",
        )
    
    # Find analyst chat agent
    chat_agents = runner.get_agents_by_type("AnalystChatAgent")
    
    if not chat_agents:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analyst chat agent not found",
        )
    
    agent = chat_agents[0]
    
    # Send message
    response = await runner.send_message(
        event_type="analyst.chat",
        payload={
            "message": request.message,
            "session_id": request.session_id,
        },
        target_agent=agent.agent_id,
    )
    
    if response and hasattr(response, "payload"):
        return ChatResponse(
            response=response.payload.get("response", ""),
            session_id=response.payload.get("session_id", request.session_id or ""),
        )
    
    return ChatResponse(
        response="No response from agent",
        session_id=request.session_id or "",
    )
