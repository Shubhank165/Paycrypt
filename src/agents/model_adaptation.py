"""
Model Adaptation Agent

Autonomous agent that:
- Monitors false positives/negatives
- Detects concept drift
- Triggers local retraining or FL participation
- Adapts decision thresholds
"""

from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
from typing import Any, Optional

import numpy as np

from src.agents.base import (
    AgentMessage,
    AgentState,
    AgentTool,
    BaseAgent,
)
from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import DriftReport, EventType

logger = get_logger(__name__)


class ModelAdaptationAgent(BaseAgent):
    """
    Model adaptation and drift detection agent.
    
    Continuously monitors model performance and triggers
    retraining when drift is detected.
    """
    
    @property
    def name(self) -> str:
        return "ModelAdaptationAgent"
    
    @property
    def subscribed_events(self) -> list[str]:
        return [
            EventType.TRANSACTION_SCORED.value,
            EventType.FRAUD_DETECTED.value,
        ]
    
    def __init__(
        self,
        agent_id: Optional[str] = None,
        event_bus: Optional[Any] = None,
        drift_detector: Optional[Any] = None,
        window_size: int = 1000,
    ) -> None:
        """
        Initialize the model adaptation agent.
        
        Args:
            agent_id: Unique agent identifier.
            event_bus: Event bus for communication.
            drift_detector: Drift detection component.
            window_size: Size of the sliding window for monitoring.
        """
        super().__init__(agent_id, event_bus)
        
        self.drift_detector = drift_detector
        self.window_size = window_size
        
        settings = get_settings()
        self.drift_threshold = settings.agent.drift_threshold
        self.check_interval = settings.agent.drift_check_interval_seconds
        
        # Sliding windows for monitoring
        self._predictions: deque[float] = deque(maxlen=window_size)
        self._labels: deque[Optional[int]] = deque(maxlen=window_size)
        self._features: deque[list[float]] = deque(maxlen=window_size)
        self._timestamps: deque[datetime] = deque(maxlen=window_size)
        
        # Reference distributions (from training)
        self._reference_predictions: Optional[np.ndarray] = None
        self._reference_features: Optional[np.ndarray] = None
        
        # Performance tracking
        self._false_positives = 0
        self._false_negatives = 0
        self._true_positives = 0
        self._true_negatives = 0
        
        # Drift state
        self._last_drift_check = datetime.utcnow()
        self._drift_reports: list[DriftReport] = []
        
        # Setup tools
        self._setup_tools()
    
    def _setup_handlers(self) -> None:
        """Set up event handlers."""
        self._handlers = {
            EventType.TRANSACTION_SCORED.value: self._handle_scored_transaction,
            EventType.FRAUD_DETECTED.value: self._handle_fraud_feedback,
        }
    
    def _setup_tools(self) -> None:
        """Set up agent tools."""
        self.tools = {
            "check_drift": AgentTool(
                name="check_drift",
                description="Check for model or data drift",
                func=self._check_drift,
            ),
            "trigger_retraining": AgentTool(
                name="trigger_retraining",
                description="Trigger model retraining",
                func=self._trigger_retraining,
            ),
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Main processing logic.
        
        Args:
            state: Current agent state.
            
        Returns:
            Updated state.
        """
        try:
            message_data = state.get("current_message", {})
            event_type = message_data.get("event_type", "")
            payload = message_data.get("payload", {})
            
            # Record prediction
            if event_type == EventType.TRANSACTION_SCORED.value:
                self._record_prediction(payload)
            
            # Check if it's time for drift check
            time_since_check = (
                datetime.utcnow() - self._last_drift_check
            ).total_seconds()
            
            if time_since_check >= self.check_interval:
                drift_report = await self._check_drift()
                
                if drift_report.drift_detected:
                    state["results"].append({
                        "action": "drift_detected",
                        "report": drift_report.__dict__,
                    })
                    
                    # Determine action based on severity
                    if drift_report.severity == "high":
                        await self._trigger_retraining()
                        state["messages_to_send"].append({
                            "event_type": EventType.TRAINING_REQUESTED.value,
                            "payload": {"reason": "drift_detected", "severity": "high"},
                        })
                    
                    logger.warning(
                        "Drift detected",
                        severity=drift_report.severity,
                        prediction_drift=drift_report.prediction_drift_score,
                    )
                
                self._last_drift_check = datetime.utcnow()
            
            state["should_continue"] = False
            
        except Exception as e:
            logger.error("Error in model adaptation", error=str(e))
            state["error"] = str(e)
        
        return state
    
    async def _handle_scored_transaction(
        self,
        message: AgentMessage,
    ) -> Optional[AgentMessage]:
        """Handle scored transaction events."""
        state = self.create_initial_state(message)
        state = await self.process(state)
        
        # Send any outbound messages
        for msg_data in state.get("messages_to_send", []):
            await self.send_message(
                event_type=msg_data["event_type"],
                payload=msg_data["payload"],
                correlation_id=message.correlation_id,
            )
        
        return None
    
    async def _handle_fraud_feedback(
        self,
        message: AgentMessage,
    ) -> Optional[AgentMessage]:
        """Handle fraud feedback for performance tracking."""
        payload = message.payload
        
        # Update performance metrics based on feedback
        # In production, this would come from manual review outcomes
        transaction_id = payload.get("transaction_id")
        was_fraud = payload.get("confirmed_fraud", None)
        prediction = payload.get("risk_score", 0.5)
        
        if was_fraud is not None:
            self._update_performance_metrics(
                prediction=prediction,
                actual=1 if was_fraud else 0,
            )
        
        return None
    
    def _record_prediction(self, payload: dict[str, Any]) -> None:
        """Record a prediction for monitoring."""
        self._predictions.append(payload.get("risk_score", 0.0))
        self._timestamps.append(datetime.utcnow())
        
        # Record features if available
        features = payload.get("features", [])
        if features:
            self._features.append(features)
    
    def _update_performance_metrics(
        self,
        prediction: float,
        actual: int,
        threshold: float = 0.5,
    ) -> None:
        """Update performance metrics."""
        predicted_fraud = prediction >= threshold
        
        if predicted_fraud and actual == 1:
            self._true_positives += 1
        elif predicted_fraud and actual == 0:
            self._false_positives += 1
        elif not predicted_fraud and actual == 1:
            self._false_negatives += 1
        else:
            self._true_negatives += 1
    
    async def _check_drift(self) -> DriftReport:
        """
        Check for model and data drift.
        
        Returns:
            DriftReport with drift analysis results.
        """
        report = DriftReport(
            window_start=self._timestamps[0] if self._timestamps else None,
            window_end=self._timestamps[-1] if self._timestamps else None,
            sample_size=len(self._predictions),
        )
        
        if len(self._predictions) < 100:
            # Not enough data
            report.drift_detected = False
            return report
        
        current_predictions = np.array(list(self._predictions))
        
        # Check prediction distribution drift
        if self._reference_predictions is not None:
            pred_drift = self._compute_prediction_drift(
                self._reference_predictions,
                current_predictions,
            )
            report.prediction_drift_score = pred_drift
        else:
            # Set current as reference
            self._reference_predictions = current_predictions.copy()
            report.prediction_drift_score = 0.0
        
        # Check feature drift if available
        if len(self._features) > 0:
            current_features = np.array(list(self._features))
            
            if self._reference_features is not None:
                feature_drift = self._compute_feature_drift(
                    self._reference_features,
                    current_features,
                )
                report.feature_drift_scores = feature_drift
            else:
                self._reference_features = current_features.copy()
        
        # Determine if drift is significant
        if report.prediction_drift_score > self.drift_threshold:
            report.drift_detected = True
            
            if report.prediction_drift_score > self.drift_threshold * 2:
                report.severity = "high"
                report.recommended_action = "retrain"
            else:
                report.severity = "medium"
                report.recommended_action = "investigate"
        else:
            report.severity = "low"
            report.recommended_action = "none"
        
        self._drift_reports.append(report)
        
        return report
    
    def _compute_prediction_drift(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> float:
        """
        Compute drift in prediction distribution using KL divergence.
        
        Args:
            reference: Reference predictions.
            current: Current predictions.
            
        Returns:
            Drift score (higher = more drift).
        """
        # Bin predictions into histograms
        bins = np.linspace(0, 1, 21)
        
        ref_hist, _ = np.histogram(reference, bins=bins, density=True)
        cur_hist, _ = np.histogram(current, bins=bins, density=True)
        
        # Add small epsilon to avoid division by zero
        epsilon = 1e-10
        ref_hist = ref_hist + epsilon
        cur_hist = cur_hist + epsilon
        
        # Normalize
        ref_hist = ref_hist / ref_hist.sum()
        cur_hist = cur_hist / cur_hist.sum()
        
        # KL divergence
        kl_div = np.sum(cur_hist * np.log(cur_hist / ref_hist))
        
        return float(kl_div)
    
    def _compute_feature_drift(
        self,
        reference: np.ndarray,
        current: np.ndarray,
    ) -> dict[str, float]:
        """
        Compute drift per feature using mean/std shift.
        
        Args:
            reference: Reference feature matrix.
            current: Current feature matrix.
            
        Returns:
            Drift scores per feature.
        """
        drift_scores = {}
        
        num_features = min(reference.shape[1], current.shape[1])
        
        for i in range(num_features):
            ref_mean = np.mean(reference[:, i])
            ref_std = np.std(reference[:, i]) + 1e-10
            
            cur_mean = np.mean(current[:, i])
            
            # Normalized shift
            shift = abs(cur_mean - ref_mean) / ref_std
            drift_scores[f"feature_{i}"] = float(shift)
        
        return drift_scores
    
    async def _trigger_retraining(self) -> None:
        """Trigger model retraining."""
        logger.info(
            "Triggering model retraining",
            false_positives=self._false_positives,
            false_negatives=self._false_negatives,
        )
        
        # In production, this would:
        # 1. Notify the FL client to participate in next round
        # 2. Prepare local training data
        # 3. Update model weights
    
    def get_performance_metrics(self) -> dict[str, Any]:
        """Get current performance metrics."""
        total = (
            self._true_positives + self._true_negatives +
            self._false_positives + self._false_negatives
        )
        
        if total == 0:
            return {"status": "no_data"}
        
        precision = (
            self._true_positives / (self._true_positives + self._false_positives)
            if (self._true_positives + self._false_positives) > 0 else 0.0
        )
        
        recall = (
            self._true_positives / (self._true_positives + self._false_negatives)
            if (self._true_positives + self._false_negatives) > 0 else 0.0
        )
        
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
        
        return {
            "true_positives": self._true_positives,
            "true_negatives": self._true_negatives,
            "false_positives": self._false_positives,
            "false_negatives": self._false_negatives,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "total_evaluated": total,
        }
    
    def set_reference_distribution(
        self,
        predictions: np.ndarray,
        features: Optional[np.ndarray] = None,
    ) -> None:
        """
        Set reference distributions for drift detection.
        
        Args:
            predictions: Reference prediction distribution.
            features: Optional reference feature distribution.
        """
        self._reference_predictions = predictions
        if features is not None:
            self._reference_features = features
        
        logger.info(
            "Reference distribution set",
            num_predictions=len(predictions),
        )
