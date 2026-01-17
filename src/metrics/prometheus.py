"""
Prometheus Metrics

Fraud detection metrics for observability and monitoring.
Integrates with existing FastAPI application.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Generator, Optional

from src.core.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# Metric Types (Prometheus-compatible without external dependency)
# =============================================================================

@dataclass
class Counter:
    """A monotonically increasing counter."""
    
    name: str
    description: str
    labels: list[str] = field(default_factory=list)
    _values: dict[tuple, float] = field(default_factory=dict)
    
    def inc(self, value: float = 1.0, **label_values: str) -> None:
        """Increment the counter."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        self._values[key] = self._values.get(key, 0.0) + value
    
    def get(self, **label_values: str) -> float:
        """Get current value."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        return self._values.get(key, 0.0)
    
    def collect(self) -> list[dict[str, Any]]:
        """Collect all metric values."""
        result = []
        for labels, value in self._values.items():
            label_dict = dict(zip(self.labels, labels))
            result.append({
                "name": self.name,
                "type": "counter",
                "labels": label_dict,
                "value": value,
            })
        return result if result else [{"name": self.name, "type": "counter", "labels": {}, "value": 0.0}]


@dataclass
class Gauge:
    """A metric that can go up and down."""
    
    name: str
    description: str
    labels: list[str] = field(default_factory=list)
    _values: dict[tuple, float] = field(default_factory=dict)
    
    def set(self, value: float, **label_values: str) -> None:
        """Set the gauge value."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        self._values[key] = value
    
    def inc(self, value: float = 1.0, **label_values: str) -> None:
        """Increment the gauge."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        self._values[key] = self._values.get(key, 0.0) + value
    
    def dec(self, value: float = 1.0, **label_values: str) -> None:
        """Decrement the gauge."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        self._values[key] = self._values.get(key, 0.0) - value
    
    def get(self, **label_values: str) -> float:
        """Get current value."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        return self._values.get(key, 0.0)
    
    def collect(self) -> list[dict[str, Any]]:
        """Collect all metric values."""
        result = []
        for labels, value in self._values.items():
            label_dict = dict(zip(self.labels, labels))
            result.append({
                "name": self.name,
                "type": "gauge",
                "labels": label_dict,
                "value": value,
            })
        return result if result else [{"name": self.name, "type": "gauge", "labels": {}, "value": 0.0}]


@dataclass
class Histogram:
    """A histogram for measuring distributions."""
    
    name: str
    description: str
    buckets: list[float] = field(default_factory=lambda: [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0])
    labels: list[str] = field(default_factory=list)
    _counts: dict[tuple, dict[float, int]] = field(default_factory=dict)
    _sums: dict[tuple, float] = field(default_factory=dict)
    _totals: dict[tuple, int] = field(default_factory=dict)
    
    def observe(self, value: float, **label_values: str) -> None:
        """Observe a value."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        
        if key not in self._counts:
            self._counts[key] = {b: 0 for b in self.buckets}
            self._counts[key][float("inf")] = 0
            self._sums[key] = 0.0
            self._totals[key] = 0
        
        self._sums[key] += value
        self._totals[key] += 1
        
        for bucket in self.buckets:
            if value <= bucket:
                self._counts[key][bucket] += 1
        self._counts[key][float("inf")] += 1
    
    @contextmanager
    def time(self, **label_values: str) -> Generator[None, None, None]:
        """Context manager to time a block of code."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(time.perf_counter() - start, **label_values)
    
    def get_percentile(self, percentile: float, **label_values: str) -> float:
        """Get approximate percentile value."""
        key = tuple(label_values.get(l, "") for l in self.labels)
        
        if key not in self._totals or self._totals[key] == 0:
            return 0.0
        
        threshold = percentile * self._totals[key]
        cumulative = 0
        
        for bucket in sorted(self._counts.get(key, {}).keys()):
            cumulative = self._counts[key][bucket]
            if cumulative >= threshold:
                return bucket
        
        return self.buckets[-1] if self.buckets else 0.0
    
    def collect(self) -> list[dict[str, Any]]:
        """Collect all metric values."""
        result = []
        
        for labels, counts in self._counts.items():
            label_dict = dict(zip(self.labels, labels))
            
            # Bucket values
            for bucket, count in counts.items():
                bucket_labels = {**label_dict, "le": str(bucket)}
                result.append({
                    "name": f"{self.name}_bucket",
                    "type": "histogram",
                    "labels": bucket_labels,
                    "value": count,
                })
            
            # Sum
            result.append({
                "name": f"{self.name}_sum",
                "type": "histogram",
                "labels": label_dict,
                "value": self._sums.get(labels, 0.0),
            })
            
            # Count
            result.append({
                "name": f"{self.name}_count",
                "type": "histogram",
                "labels": label_dict,
                "value": self._totals.get(labels, 0),
            })
        
        return result


# =============================================================================
# Fraud Detection Metrics
# =============================================================================

# Model performance metrics
fraud_auc = Gauge(
    name="paycrypt_fraud_auc",
    description="Area under ROC curve for fraud detection model",
    labels=["model_version", "bank_id"],
)

fraud_fpr = Gauge(
    name="paycrypt_fraud_fpr",
    description="False positive rate at operational threshold",
    labels=["model_version", "bank_id", "threshold"],
)

fraud_recall_rare = Gauge(
    name="paycrypt_fraud_recall_rare",
    description="Recall on rare fraud patterns (< 0.1% of transactions)",
    labels=["model_version", "pattern_type"],
)

# Inference metrics
inference_latency_histogram = Histogram(
    name="paycrypt_inference_latency_seconds",
    description="Latency of fraud inference in seconds",
    buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0],
    labels=["endpoint", "cached"],
)

inference_requests_total = Counter(
    name="paycrypt_inference_requests_total",
    description="Total number of inference requests",
    labels=["endpoint", "status", "risk_level"],
)

# Federated learning metrics
federated_rounds_total = Counter(
    name="paycrypt_federated_rounds_total",
    description="Total number of federated learning rounds completed",
    labels=["status"],
)

federated_clients_active = Gauge(
    name="paycrypt_federated_clients_active",
    description="Number of active federated learning clients",
    labels=[],
)

federated_aggregation_time = Histogram(
    name="paycrypt_federated_aggregation_seconds",
    description="Time to complete federated aggregation",
    buckets=[1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0],
    labels=["round"],
)

# Cross-bank detection metrics
cross_bank_fraud_matches = Counter(
    name="paycrypt_cross_bank_fraud_matches_total",
    description="Total cross-bank fraud pattern matches detected",
    labels=["source_bank", "target_bank", "pattern_type"],
)

cross_bank_patterns_shared = Counter(
    name="paycrypt_cross_bank_patterns_shared_total",
    description="Total fraud patterns shared across banks (privacy-preserving)",
    labels=["pattern_type"],
)

# Concept drift metrics
concept_drift_detected = Counter(
    name="paycrypt_concept_drift_detected_total",
    description="Number of times concept drift was detected",
    labels=["drift_type"],
)

adaptation_retraining_triggered = Counter(
    name="paycrypt_adaptation_retraining_total",
    description="Number of retraining cycles triggered by adaptation agent",
    labels=["trigger_reason"],
)

# Compliance metrics
audit_events_total = Counter(
    name="paycrypt_audit_events_total",
    description="Total audit events logged",
    labels=["event_type"],
)

gdpr_requests_total = Counter(
    name="paycrypt_gdpr_requests_total",
    description="Total GDPR data subject requests",
    labels=["request_type", "status"],
)

pci_validations_total = Counter(
    name="paycrypt_pci_validations_total",
    description="Total PCI-DSS validation checks",
    labels=["result"],
)


# =============================================================================
# Metrics Collector
# =============================================================================

class MetricsCollector:
    """
    Central metrics collector for PayCrypt.
    
    Aggregates all metrics and provides Prometheus-compatible export.
    """
    
    def __init__(self) -> None:
        """Initialize the metrics collector."""
        self._metrics: list[Counter | Gauge | Histogram] = [
            # Model performance
            fraud_auc,
            fraud_fpr,
            fraud_recall_rare,
            
            # Inference
            inference_latency_histogram,
            inference_requests_total,
            
            # Federated learning
            federated_rounds_total,
            federated_clients_active,
            federated_aggregation_time,
            
            # Cross-bank
            cross_bank_fraud_matches,
            cross_bank_patterns_shared,
            
            # Concept drift
            concept_drift_detected,
            adaptation_retraining_triggered,
            
            # Compliance
            audit_events_total,
            gdpr_requests_total,
            pci_validations_total,
        ]
        
        logger.info("Metrics collector initialized", metric_count=len(self._metrics))
    
    def collect_all(self) -> list[dict[str, Any]]:
        """Collect all metrics."""
        result = []
        for metric in self._metrics:
            result.extend(metric.collect())
        return result
    
    def export_prometheus(self) -> str:
        """Export metrics in Prometheus text format."""
        lines = []
        
        for metric in self._metrics:
            # Add HELP and TYPE
            lines.append(f"# HELP {metric.name} {metric.description}")
            
            if isinstance(metric, Counter):
                lines.append(f"# TYPE {metric.name} counter")
            elif isinstance(metric, Gauge):
                lines.append(f"# TYPE {metric.name} gauge")
            elif isinstance(metric, Histogram):
                lines.append(f"# TYPE {metric.name} histogram")
            
            # Add metric values
            for item in metric.collect():
                name = item["name"]
                labels = item["labels"]
                value = item["value"]
                
                if labels:
                    label_str = ",".join(f'{k}="{v}"' for k, v in labels.items())
                    lines.append(f"{name}{{{label_str}}} {value}")
                else:
                    lines.append(f"{name} {value}")
            
            lines.append("")
        
        return "\n".join(lines)
    
    def export_json(self) -> dict[str, Any]:
        """Export metrics as JSON."""
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": self.collect_all(),
        }
    
    def record_inference(
        self,
        latency_seconds: float,
        risk_level: str,
        cached: bool = False,
        endpoint: str = "score",
    ) -> None:
        """Record an inference event."""
        inference_latency_histogram.observe(
            latency_seconds,
            endpoint=endpoint,
            cached=str(cached).lower(),
        )
        
        inference_requests_total.inc(
            endpoint=endpoint,
            status="success",
            risk_level=risk_level,
        )
    
    def record_federated_round(
        self,
        round_number: int,
        duration_seconds: float,
        success: bool = True,
    ) -> None:
        """Record a federated learning round."""
        federated_rounds_total.inc(status="success" if success else "failed")
        federated_aggregation_time.observe(duration_seconds, round=str(round_number))
    
    def record_cross_bank_match(
        self,
        source_bank: str,
        target_bank: str,
        pattern_type: str,
    ) -> None:
        """Record a cross-bank fraud match."""
        cross_bank_fraud_matches.inc(
            source_bank=source_bank,
            target_bank=target_bank,
            pattern_type=pattern_type,
        )
    
    def record_concept_drift(
        self,
        drift_type: str,
        retrain_triggered: bool = False,
    ) -> None:
        """Record a concept drift detection."""
        concept_drift_detected.inc(drift_type=drift_type)
        
        if retrain_triggered:
            adaptation_retraining_triggered.inc(trigger_reason="concept_drift")
    
    def update_model_metrics(
        self,
        model_version: str,
        bank_id: str,
        auc: float,
        fpr: float,
        threshold: float = 0.5,
    ) -> None:
        """Update model performance metrics."""
        fraud_auc.set(auc, model_version=model_version, bank_id=bank_id)
        fraud_fpr.set(fpr, model_version=model_version, bank_id=bank_id, threshold=str(threshold))
    
    def update_rare_fraud_recall(
        self,
        model_version: str,
        pattern_type: str,
        recall: float,
    ) -> None:
        """Update rare fraud recall metric."""
        fraud_recall_rare.set(recall, model_version=model_version, pattern_type=pattern_type)


# Global collector instance
_metrics_collector: Optional[MetricsCollector] = None


def get_metrics_collector() -> MetricsCollector:
    """Get or create the global metrics collector."""
    global _metrics_collector
    if _metrics_collector is None:
        _metrics_collector = MetricsCollector()
    return _metrics_collector


# =============================================================================
# Decorator for timing functions
# =============================================================================

def timed_inference(endpoint: str = "score") -> Callable:
    """Decorator to time inference functions."""
    def decorator(func: Callable) -> Callable:
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                latency = time.perf_counter() - start
                inference_latency_histogram.observe(latency, endpoint=endpoint, cached="false")
                return result
            except Exception:
                inference_requests_total.inc(endpoint=endpoint, status="error", risk_level="unknown")
                raise
        
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                latency = time.perf_counter() - start
                inference_latency_histogram.observe(latency, endpoint=endpoint, cached="false")
                return result
            except Exception:
                inference_requests_total.inc(endpoint=endpoint, status="error", risk_level="unknown")
                raise
        
        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper
    
    return decorator
