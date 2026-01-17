"""
FastAPI Application

Main application factory and configuration.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.deps import app_state, get_app_state
from src.core.config import get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan manager.
    
    Handles startup and shutdown events.
    """
    # Startup
    logger.info("Starting PayCrypt API")
    
    settings = get_settings()
    
    # Initialize event bus
    from src.pipeline.event_bus import create_event_bus
    app_state["event_bus"] = await create_event_bus()
    
    # Initialize transaction stream
    from src.pipeline.transaction_stream import create_transaction_stream
    app_state["transaction_stream"] = await create_transaction_stream()
    
    # Initialize inference service
    from src.pipeline.inference_service import create_inference_service
    app_state["inference_service"] = await create_inference_service(
        event_bus=app_state["event_bus"]
    )
    
    # Initialize agent runner
    from src.agents.runner import AgentRunner
    app_state["agent_runner"] = AgentRunner(
        event_bus=app_state["event_bus"],
    )
    app_state["agent_runner"].create_default_agents()
    await app_state["agent_runner"].start()
    
    logger.info("PayCrypt API started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down PayCrypt API")
    
    if "agent_runner" in app_state:
        await app_state["agent_runner"].stop()
    
    if "inference_service" in app_state:
        await app_state["inference_service"].stop()
    
    if "transaction_stream" in app_state:
        await app_state["transaction_stream"].disconnect()
    
    if "event_bus" in app_state:
        await app_state["event_bus"].disconnect()
    
    logger.info("PayCrypt API shutdown complete")


def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI application.
    """
    settings = get_settings()
    
    app = FastAPI(
        title="PayCrypt API",
        description="Privacy-Preserving Fraud Detection Platform",
        version="1.0.0",
        docs_url="/docs" if settings.env != "production" else None,
        redoc_url="/redoc" if settings.env != "production" else None,
        lifespan=lifespan,
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins if hasattr(settings, 'allowed_origins') else ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Add request timing middleware
    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        import time
        start_time = time.time()
        response = await call_next(request)
        process_time = (time.time() - start_time) * 1000
        response.headers["X-Process-Time-Ms"] = f"{process_time:.2f}"
        return response
    
    # Register routes
    from src.api.routes import (
        health_router,
        transactions_router,
        inference_router,
        models_router,
        agents_router,
    )
    from src.api.metrics_router import router as metrics_router
    
    app.include_router(health_router, prefix="/health", tags=["Health"])
    app.include_router(transactions_router, prefix="/api/v1/transactions", tags=["Transactions"])
    app.include_router(inference_router, prefix="/api/v1/inference", tags=["Inference"])
    app.include_router(models_router, prefix="/api/v1/models", tags=["Models"])
    app.include_router(agents_router, prefix="/api/v1/agents", tags=["Agents"])
    app.include_router(metrics_router, tags=["Metrics"])
    
    # Global exception handler
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(
            "Unhandled exception",
            path=request.url.path,
            method=request.method,
            error=str(exc),
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )
    
    return app


# Create default app instance
app = create_app()
