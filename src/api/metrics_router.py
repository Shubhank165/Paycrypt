"""
Metrics Router

Exposes Prometheus metrics endpoint for the FastAPI application.
"""

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse

from src.metrics.prometheus import get_metrics_collector

router = APIRouter(tags=["metrics"])


@router.get("/metrics")
async def prometheus_metrics() -> Response:
    """
    Prometheus metrics endpoint.
    
    Returns metrics in Prometheus text format for scraping.
    
    Example Prometheus scrape config:
    ```yaml
    scrape_configs:
      - job_name: 'paycrypt'
        static_configs:
          - targets: ['localhost:8000']
        metrics_path: '/metrics'
    ```
    """
    collector = get_metrics_collector()
    content = collector.export_prometheus()
    
    return Response(
        content=content,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/metrics/json")
async def json_metrics() -> JSONResponse:
    """
    JSON metrics endpoint.
    
    Returns metrics in JSON format for custom dashboards.
    """
    collector = get_metrics_collector()
    return JSONResponse(content=collector.export_json())


@router.get("/metrics/health")
async def metrics_health() -> dict:
    """
    Metrics system health check.
    """
    collector = get_metrics_collector()
    metrics = collector.collect_all()
    
    return {
        "status": "healthy",
        "metrics_count": len(metrics),
        "collector_initialized": collector is not None,
    }
