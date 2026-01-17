"""
Demo Package

Integration and orchestration for PayCrypt demonstrations.
"""

from src.demo.integration import (
    DemoContext,
    DemoMilestones,
    get_demo_context,
    set_demo_context,
    clear_demo_context,
    get_milestones,
    record_milestone,
    wrap_inference_with_metrics,
    record_federated_round,
    update_model_performance,
    record_cross_bank_match,
    create_drift_callback,
    milestone_local_training_complete,
    milestone_federated_aggregation_complete,
    milestone_cross_bank_fraud_detected,
    milestone_explainability_generated,
    milestone_audit_log_written,
    milestone_demo_complete,
)

__all__ = [
    "DemoContext",
    "DemoMilestones",
    "get_demo_context",
    "set_demo_context",
    "clear_demo_context",
    "get_milestones",
    "record_milestone",
    "wrap_inference_with_metrics",
    "record_federated_round",
    "update_model_performance",
    "record_cross_bank_match",
    "create_drift_callback",
    "milestone_local_training_complete",
    "milestone_federated_aggregation_complete",
    "milestone_cross_bank_fraud_detected",
    "milestone_explainability_generated",
    "milestone_audit_log_written",
    "milestone_demo_complete",
]
