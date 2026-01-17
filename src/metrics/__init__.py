"""
Metrics Package

Prometheus metrics for fraud detection observability.
"""

from src.metrics.prometheus import (
    MetricsCollector,
    get_metrics_collector,
    fraud_auc,
    fraud_fpr,
    fraud_recall_rare,
    inference_latency_histogram,
    federated_rounds_total,
    cross_bank_fraud_matches,
)

__all__ = [
    "MetricsCollector",
    "get_metrics_collector",
    "fraud_auc",
    "fraud_fpr",
    "fraud_recall_rare",
    "inference_latency_histogram",
    "federated_rounds_total",
    "cross_bank_fraud_matches",
]
