"""
Model Adaptation Agent.

Monitors model performance, detects concept drift,
and triggers retraining when necessary.
"""
from __future__ import annotations
from datetime import datetime, timedelta
from typing import Any, TypedDict

from langgraph.graph import StateGraph, END

from paycrypt.agents.base import BaseAgent, AgentState
from paycrypt.core.config import settings
from paycrypt.core.events import (
    DriftDetectedEvent,
    FeedbackReceivedEvent,
    RetrainingRequestedEvent,
)
from paycrypt.core.interfaces import IDriftDetector, IEventBus, IModelRegistry
from paycrypt.core.logging import get_logger
from paycrypt.core.models import DriftMetrics, RiskAssessment

logger = get_logger(__name__)


class ModelAdaptationState(AgentState):
    """State for model adaptation agent."""

    predictions: list[dict[str, Any]]
    feedback: list[dict[str, Any]]
    drift_metrics: dict[str, Any] | None
    drift_detected: bool
    retraining_triggered: bool
    last_retraining: str | None


class ModelAdaptationAgent(BaseAgent):
    """
    Agent for monitoring model performance and triggering adaptation.

    Workflow:
    1. Collect recent predictions and feedback
    2. Analyze for drift patterns
    3. Calculate drift metrics
    4. Determine if retraining is needed
    5. Trigger retraining or federated learning participation
    """

    def __init__(
        self,
        event_bus: IEventBus,
        drift_detector: IDriftDetector,
        model_registry: IModelRegistry,
    ) -> None:
        """
        Initialize model adaptation agent.

        Args:
            event_bus: Event bus for communication.
            drift_detector: Drift detection service.
            model_registry: Model version registry.
        """
        self.drift_detector = drift_detector
        self.model_registry = model_registry
        self._last_retraining: datetime | None = None
        self._cooldown_hours = settings.agent.retraining_cooldown_hours

        super().__init__(name="ModelAdaptationAgent", event_bus=event_bus)

    def _build_graph(self) -> StateGraph:
        """Build the model adaptation workflow graph."""
        graph = StateGraph(ModelAdaptationState)

        # Add nodes
        graph.add_node("collect", self._collect_data)
        graph.add_node("analyze", self._analyze_drift)
        graph.add_node("evaluate", self._evaluate_severity)
        graph.add_node("trigger_retraining", self._trigger_retraining)
        graph.add_node("publish_metrics", self._publish_metrics)

        # Add edges
        graph.set_entry_point("collect")
        graph.add_edge("collect", "analyze")
        graph.add_edge("analyze", "evaluate")

        # Conditional: retrain or just publish metrics
        graph.add_conditional_edges(
            "evaluate",
            self._should_retrain,
            {
                "retrain": "trigger_retraining",
                "monitor": "publish_metrics",
            },
        )
        graph.add_edge("trigger_retraining", "publish_metrics")
        graph.add_edge("publish_metrics", END)

        return graph

    async def _collect_data(
        self,
        state: ModelAdaptationState,
    ) -> ModelAdaptationState:
        """Collect recent predictions and feedback."""
        # In production, this would query from a database or event store
        predictions = state.get("predictions", [])
        feedback = state.get("feedback", [])

        state["context"]["prediction_count"] = len(predictions)
        state["context"]["feedback_count"] = len(feedback)

        logger.debug(
            "data_collected",
            predictions=len(predictions),
            feedback=len(feedback),
        )

        return state

    async def _analyze_drift(
        self,
        state: ModelAdaptationState,
    ) -> ModelAdaptationState:
        """Analyze predictions for drift patterns."""
        predictions_data = state.get("predictions", [])

        if not predictions_data:
            state["drift_metrics"] = None
            state["drift_detected"] = False
            return state

        # Convert to RiskAssessment objects
        assessments = []
        for pred in predictions_data:
            try:
                assessment = RiskAssessment(**pred)
                assessments.append(assessment)
            except Exception:
                continue

        if not assessments:
            state["drift_metrics"] = None
            state["drift_detected"] = False
            return state

        # Detect drift
        metrics = await self.drift_detector.detect(assessments)

        state["drift_metrics"] = metrics.model_dump()
        state["drift_detected"] = metrics.drift_detected

        # Update baseline if no drift
        if not metrics.drift_detected:
            self.drift_detector.update_baseline(assessments)

        logger.info(
            "drift_analysis_completed",
            drift_detected=metrics.drift_detected,
            prediction_drift=metrics.prediction_drift_score,
            concept_drift=metrics.concept_drift_score,
        )

        return state

    async def _evaluate_severity(
        self,
        state: ModelAdaptationState,
    ) -> ModelAdaptationState:
        """Evaluate drift severity and determine action."""
        metrics = state.get("drift_metrics")

        if not metrics:
            state["context"]["severity"] = "none"
            return state

        drift_metrics = DriftMetrics(**metrics)

        # Determine severity
        if drift_metrics.requires_retraining:
            severity = "high"
        elif drift_metrics.drift_detected:
            severity = "medium"
        else:
            severity = "low"

        state["context"]["severity"] = severity
        state["context"]["requires_retraining"] = drift_metrics.requires_retraining

        # Check cooldown period
        if self._last_retraining:
            cooldown_end = self._last_retraining + timedelta(hours=self._cooldown_hours)
            if datetime.utcnow() < cooldown_end:
                state["context"]["in_cooldown"] = True
                logger.info(
                    "in_retraining_cooldown",
                    cooldown_ends=cooldown_end.isoformat(),
                )

        logger.info(
            "severity_evaluated",
            severity=severity,
            requires_retraining=drift_metrics.requires_retraining,
        )

        return state

    def _should_retrain(self, state: ModelAdaptationState) -> str:
        """Determine if retraining should be triggered."""
        requires_retraining = state["context"].get("requires_retraining", False)
        in_cooldown = state["context"].get("in_cooldown", False)

        if requires_retraining and not in_cooldown:
            return "retrain"
        return "monitor"

    async def _trigger_retraining(
        self,
        state: ModelAdaptationState,
    ) -> ModelAdaptationState:
        """Trigger model retraining."""
        severity = state["context"].get("severity", "medium")

        # Determine priority based on severity
        priority_map = {
            "high": "high",
            "medium": "normal",
            "low": "low",
        }
        priority = priority_map.get(severity, "normal")

        # Get current model info
        metadata, _ = await self.model_registry.get_active_model("fraud_classifier")

        # Publish retraining request event
        event = RetrainingRequestedEvent(
            source=self.name,
            model_type="fraud_classifier",
            reason=f"Drift detected with {severity} severity",
            priority=priority,
            requested_by=self.name,
        )

        await self.publish_event(event)

        state["retraining_triggered"] = True
        self._last_retraining = datetime.utcnow()
        state["last_retraining"] = self._last_retraining.isoformat()

        logger.warning(
            "retraining_triggered",
            priority=priority,
            reason=event.reason,
        )

        return state

    async def _publish_metrics(
        self,
        state: ModelAdaptationState,
    ) -> ModelAdaptationState:
        """Publish drift detection metrics."""
        if state["drift_detected"] and state["drift_metrics"]:
            metrics = DriftMetrics(**state["drift_metrics"])

            event = DriftDetectedEvent(
                source=self.name,
                model_version=metrics.model_version,
                drift_type="concept" if metrics.concept_drift_score > 0.1 else "prediction",
                drift_score=max(metrics.prediction_drift_score, metrics.concept_drift_score),
                severity=state["context"].get("severity", "medium"),
                recommended_action="retrain" if metrics.requires_retraining else "monitor",
            )

            await self.publish_event(event)

        state["status"] = "completed"
        state["result"] = {
            "drift_detected": state["drift_detected"],
            "drift_metrics": state["drift_metrics"],
            "retraining_triggered": state.get("retraining_triggered", False),
        }

        return state

    async def process(
        self,
        predictions: list[RiskAssessment | dict[str, Any]],
        feedback: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Process predictions and feedback for drift detection.

        Args:
            predictions: Recent risk assessments.
            feedback: Optional ground truth feedback.

        Returns:
            Drift analysis results.
        """
        # Convert to dicts
        predictions_data = [
            p.model_dump() if isinstance(p, RiskAssessment) else p
            for p in predictions
        ]

        initial_state = ModelAdaptationState(
            **self._create_initial_state(),
            predictions=predictions_data,
            feedback=feedback or [],
            drift_metrics=None,
            drift_detected=False,
            retraining_triggered=False,
            last_retraining=None,
        )

        final_state = await self._run_graph(initial_state)
        return final_state.get("result", {})

    async def process_feedback(
        self,
        feedback_event: FeedbackReceivedEvent,
    ) -> None:
        """
        Process feedback for a specific transaction.

        Args:
            feedback_event: Feedback event with ground truth.
        """
        # Add to drift detector for performance tracking
        self.drift_detector.add_feedback(
            transaction_id=str(feedback_event.transaction_id),
            predicted_score=0.0,  # Would need to look up
            true_label=1 if feedback_event.correct_label == "fraud" else 0,
        )

        logger.info(
            "feedback_processed",
            transaction_id=str(feedback_event.transaction_id),
            correct_label=feedback_event.correct_label,
        )
