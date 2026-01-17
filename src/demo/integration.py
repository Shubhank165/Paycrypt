"""
Demo Integration Module

Provides integration hooks between demo components:
- Metrics collection during demo
- Drift detection hooks for ModelAdaptationAgent
- Fraud graph updates during inference
- Cross-bank pattern detection triggers
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from src.core.logging import get_logger
from src.core.types import Transaction, RiskScore
from src.metrics.prometheus import (
    get_metrics_collector,
    fraud_auc,
    fraud_fpr,
    inference_latency_histogram,
    federated_rounds_total,
    cross_bank_fraud_matches,
)

logger = get_logger(__name__)


@dataclass
class DemoContext:
    """Context for demo execution."""
    
    scenario_name: str
    start_time: datetime
    banks: List[str]
    
    # Tracking
    transactions_processed: int = 0
    fraud_detected: int = 0
    cross_bank_matches: int = 0
    federated_rounds: int = 0
    
    # Callbacks
    on_transaction: Optional[Callable[[Transaction, RiskScore], None]] = None
    on_cross_bank_match: Optional[Callable[[str, str, str], None]] = None
    on_drift_detected: Optional[Callable[[str, float], None]] = None


# Global demo context
_demo_context: Optional[DemoContext] = None


def get_demo_context() -> Optional[DemoContext]:
    """Get the current demo context."""
    return _demo_context


def set_demo_context(context: DemoContext) -> None:
    """Set the demo context."""
    global _demo_context
    _demo_context = context
    logger.info(
        "Demo context set",
        scenario=context.scenario_name,
        banks=context.banks,
    )


def clear_demo_context() -> None:
    """Clear the demo context."""
    global _demo_context
    _demo_context = None


# ============================================================================
# Inference Integration
# ============================================================================

def wrap_inference_with_metrics(
    inference_fn: Callable[[Transaction], RiskScore]
) -> Callable[[Transaction], RiskScore]:
    """
    Wrap an inference function to record metrics.
    
    Args:
        inference_fn: The original inference function.
    
    Returns:
        Wrapped function with metrics recording.
    """
    import time
    
    def wrapped(transaction: Transaction) -> RiskScore:
        start = time.perf_counter()
        
        try:
            result = inference_fn(transaction)
            latency = time.perf_counter() - start
            
            # Record metrics
            collector = get_metrics_collector()
            collector.record_inference(
                latency_seconds=latency,
                risk_level=result.risk_level.value if hasattr(result, 'risk_level') else 'unknown',
                cached=False,
            )
            
            # Update demo context
            ctx = get_demo_context()
            if ctx:
                ctx.transactions_processed += 1
                if result.score >= 0.7:
                    ctx.fraud_detected += 1
                
                if ctx.on_transaction:
                    ctx.on_transaction(transaction, result)
            
            return result
            
        except Exception as e:
            logger.error("Inference failed", error=str(e))
            raise
    
    return wrapped


async def wrap_async_inference_with_metrics(
    inference_fn: Callable[[Transaction], RiskScore]
) -> Callable[[Transaction], RiskScore]:
    """Async version of inference wrapper."""
    import time
    
    async def wrapped(transaction: Transaction) -> RiskScore:
        start = time.perf_counter()
        
        try:
            if asyncio.iscoroutinefunction(inference_fn):
                result = await inference_fn(transaction)
            else:
                result = inference_fn(transaction)
            
            latency = time.perf_counter() - start
            
            collector = get_metrics_collector()
            collector.record_inference(
                latency_seconds=latency,
                risk_level=result.risk_level.value if hasattr(result, 'risk_level') else 'unknown',
                cached=False,
            )
            
            return result
            
        except Exception as e:
            logger.error("Async inference failed", error=str(e))
            raise
    
    return wrapped


# ============================================================================
# Federated Learning Integration
# ============================================================================

def record_federated_round(
    round_number: int,
    duration_seconds: float,
    n_clients: int,
    aggregated_samples: int,
    success: bool = True,
) -> None:
    """
    Record a completed federated learning round.
    
    Called by the federated server after each aggregation.
    """
    collector = get_metrics_collector()
    collector.record_federated_round(
        round_number=round_number,
        duration_seconds=duration_seconds,
        success=success,
    )
    
    ctx = get_demo_context()
    if ctx:
        ctx.federated_rounds += 1
    
    logger.info(
        "Federated round recorded",
        round=round_number,
        duration_s=duration_seconds,
        n_clients=n_clients,
        samples=aggregated_samples,
    )


def update_model_performance(
    model_version: str,
    bank_id: str,
    auc: float,
    fpr: float,
    rare_fraud_recall: float,
    threshold: float = 0.5,
) -> None:
    """
    Update model performance metrics.
    
    Called after model evaluation.
    """
    collector = get_metrics_collector()
    collector.update_model_metrics(
        model_version=model_version,
        bank_id=bank_id,
        auc=auc,
        fpr=fpr,
        threshold=threshold,
    )
    
    if rare_fraud_recall > 0:
        collector.update_rare_fraud_recall(
            model_version=model_version,
            pattern_type="rare",
            recall=rare_fraud_recall,
        )
    
    logger.info(
        "Model performance updated",
        model_version=model_version,
        bank_id=bank_id,
        auc=auc,
        fpr=fpr,
    )


# ============================================================================
# Cross-Bank Pattern Integration
# ============================================================================

def record_cross_bank_match(
    source_bank: str,
    target_bank: str,
    pattern_type: str,
    shared_entity_id: str,
    risk_score: float,
) -> None:
    """
    Record a cross-bank fraud pattern match.
    
    Called when the fraud graph detects shared entities across banks.
    """
    collector = get_metrics_collector()
    collector.record_cross_bank_match(
        source_bank=source_bank,
        target_bank=target_bank,
        pattern_type=pattern_type,
    )
    
    ctx = get_demo_context()
    if ctx:
        ctx.cross_bank_matches += 1
        if ctx.on_cross_bank_match:
            ctx.on_cross_bank_match(source_bank, target_bank, pattern_type)
    
    logger.info(
        "Cross-bank fraud match detected",
        source_bank=source_bank,
        target_bank=target_bank,
        pattern_type=pattern_type,
        entity=shared_entity_id[:8] + "...",
        risk=risk_score,
    )


# ============================================================================
# Concept Drift Integration
# ============================================================================

def create_drift_callback(
    adaptation_agent: Any = None,
) -> Callable[[Any], None]:
    """
    Create a callback for drift detection that triggers adaptation.
    
    Args:
        adaptation_agent: The ModelAdaptationAgent instance.
    
    Returns:
        Callback function for drift events.
    """
    from src.metrics.prometheus import concept_drift_detected, adaptation_retraining_triggered
    
    def callback(drift_event: Any) -> None:
        # Record drift in metrics
        drift_type = getattr(drift_event, 'drift_type', 'unknown')
        if hasattr(drift_type, 'value'):
            drift_type = drift_type.value
        
        concept_drift_detected.inc(drift_type=str(drift_type))
        
        # Update demo context
        ctx = get_demo_context()
        if ctx and ctx.on_drift_detected:
            severity = getattr(drift_event, 'severity', 0.5)
            ctx.on_drift_detected(str(drift_type), severity)
        
        # Trigger adaptation if agent provided
        if adaptation_agent is not None:
            logger.info(
                "Triggering model adaptation",
                drift_type=str(drift_type),
                severity=getattr(drift_event, 'severity', 'unknown'),
            )
            
            # Queue adaptation task
            try:
                if hasattr(adaptation_agent, 'schedule_retraining'):
                    adaptation_agent.schedule_retraining(
                        reason='concept_drift',
                        metadata={'drift_event': str(drift_event)},
                    )
                    adaptation_retraining_triggered.inc(trigger_reason='concept_drift')
            except Exception as e:
                logger.error("Failed to trigger adaptation", error=str(e))
        
        logger.warning(
            "Concept drift detected",
            drift_type=str(drift_type),
            severity=getattr(drift_event, 'severity', 'unknown'),
        )
    
    return callback


# ============================================================================
# Demo Milestone Tracking
# ============================================================================

class DemoMilestones:
    """Track and report demo milestones."""
    
    def __init__(self):
        self._milestones: List[Dict[str, Any]] = []
        self._start_time = datetime.utcnow()
    
    def record(self, name: str, metadata: Dict[str, Any] = None) -> None:
        """Record a milestone."""
        elapsed = (datetime.utcnow() - self._start_time).total_seconds()
        
        milestone = {
            'name': name,
            'timestamp': datetime.utcnow().isoformat(),
            'elapsed_seconds': elapsed,
            'metadata': metadata or {},
        }
        
        self._milestones.append(milestone)
        
        # Print milestone to stdout for demo script
        print(f"[MILESTONE] {name} (T+{elapsed:.1f}s)")
        
        logger.info(
            "Demo milestone reached",
            name=name,
            elapsed_s=elapsed,
        )
    
    def get_milestones(self) -> List[Dict[str, Any]]:
        """Get all recorded milestones."""
        return list(self._milestones)
    
    def print_summary(self) -> None:
        """Print milestone summary."""
        print("\n" + "="*50)
        print("DEMO MILESTONES")
        print("="*50)
        
        for m in self._milestones:
            print(f"  [{m['elapsed_seconds']:6.1f}s] {m['name']}")
        
        print("="*50)


# Global milestones tracker
_milestones: Optional[DemoMilestones] = None


def get_milestones() -> DemoMilestones:
    """Get or create the milestones tracker."""
    global _milestones
    if _milestones is None:
        _milestones = DemoMilestones()
    return _milestones


def record_milestone(name: str, metadata: Dict[str, Any] = None) -> None:
    """Record a demo milestone."""
    get_milestones().record(name, metadata)


# Convenience functions for common milestones
def milestone_local_training_complete() -> None:
    record_milestone("Local training complete")


def milestone_federated_aggregation_complete() -> None:
    record_milestone("Federated aggregation complete")


def milestone_cross_bank_fraud_detected() -> None:
    record_milestone("Cross-bank fraud detected")


def milestone_explainability_generated() -> None:
    record_milestone("Explainability generated")


def milestone_audit_log_written() -> None:
    record_milestone("Audit log written")


def milestone_demo_complete() -> None:
    record_milestone("Demo complete")
    get_milestones().print_summary()
