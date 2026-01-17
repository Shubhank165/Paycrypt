"""
Fraud Detection Agent.

Consumes transaction stream, calls inference service,
and produces risk scores with metadata.
"""
from __future__ import annotations
from typing import Any, TypedDict
from uuid import UUID

from langgraph.graph import StateGraph, END

from paycrypt.agents.base import BaseAgent, AgentState
from paycrypt.core.config import settings
from paycrypt.core.events import (
    FraudAlertEvent,
    RiskAssessmentCompletedEvent,
    TransactionReceivedEvent,
)
from paycrypt.core.interfaces import IEventBus, IRiskEngine
from paycrypt.core.logging import get_logger
from paycrypt.core.models import RiskDecision, Transaction

logger = get_logger(__name__)


class FraudDetectionState(AgentState):
    """State for fraud detection agent."""

    transaction: dict[str, Any] | None
    risk_score: float | None
    decision: str | None
    confidence: float | None
    model_version: str | None
    explanation_requested: bool
    alert_sent: bool


class FraudDetectionAgent(BaseAgent):
    """
    Agent for real-time fraud detection.

    Workflow:
    1. Receive transaction
    2. Validate and preprocess
    3. Call risk engine for scoring
    4. Make decision (allow/step-up/block)
    5. Publish results and alerts
    """

    def __init__(
        self,
        event_bus: IEventBus,
        risk_engine: IRiskEngine,
    ) -> None:
        """
        Initialize fraud detection agent.

        Args:
            event_bus: Event bus for communication.
            risk_engine: Risk scoring engine.
        """
        self.risk_engine = risk_engine
        super().__init__(name="FraudDetectionAgent", event_bus=event_bus)

    def _build_graph(self) -> StateGraph:
        """Build the fraud detection workflow graph."""
        graph = StateGraph(FraudDetectionState)

        # Add nodes
        graph.add_node("validate", self._validate_transaction)
        graph.add_node("score", self._score_transaction)
        graph.add_node("decide", self._make_decision)
        graph.add_node("publish", self._publish_results)
        graph.add_node("alert", self._send_alert)

        # Add edges
        graph.set_entry_point("validate")
        graph.add_edge("validate", "score")
        graph.add_edge("score", "decide")

        # Conditional edge based on decision
        graph.add_conditional_edges(
            "decide",
            self._should_alert,
            {
                "alert": "alert",
                "publish": "publish",
            },
        )
        graph.add_edge("alert", "publish")
        graph.add_edge("publish", END)

        return graph

    async def _validate_transaction(
        self,
        state: FraudDetectionState,
    ) -> FraudDetectionState:
        """Validate and preprocess transaction."""
        transaction_data = state.get("transaction")

        if not transaction_data:
            state["status"] = "failed"
            state["error"] = "No transaction data provided"
            return state

        # Validate required fields
        required_fields = [
            "amount",
            "transaction_type",
            "channel",
            "merchant_id_hash",
            "customer_id_hash",
        ]

        missing = [f for f in required_fields if f not in transaction_data]
        if missing:
            state["status"] = "failed"
            state["error"] = f"Missing required fields: {missing}"
            return state

        logger.debug(
            "transaction_validated",
            transaction_id=transaction_data.get("transaction_id"),
        )

        return state

    async def _score_transaction(
        self,
        state: FraudDetectionState,
    ) -> FraudDetectionState:
        """Score transaction using risk engine."""
        import time

        transaction_data = state["transaction"]
        transaction = Transaction(**transaction_data)

        start_time = time.time()

        try:
            assessment = await self.risk_engine.assess(transaction)

            latency_ms = (time.time() - start_time) * 1000

            state["risk_score"] = assessment.risk_score
            state["confidence"] = assessment.confidence
            state["model_version"] = assessment.model_version
            state["context"]["latency_ms"] = latency_ms
            state["context"]["assessment_id"] = str(assessment.transaction_id)

            logger.info(
                "transaction_scored",
                transaction_id=str(transaction.transaction_id),
                risk_score=assessment.risk_score,
                latency_ms=latency_ms,
            )

        except Exception as e:
            logger.error(
                "scoring_failed",
                error=str(e),
            )
            state["status"] = "failed"
            state["error"] = str(e)

        return state

    async def _make_decision(
        self,
        state: FraudDetectionState,
    ) -> FraudDetectionState:
        """Make risk decision based on score."""
        risk_score = state.get("risk_score", 0.0)

        config = settings.inference

        if risk_score < config.risk_threshold_allow:
            decision = RiskDecision.ALLOW
        elif risk_score > config.risk_threshold_block:
            decision = RiskDecision.BLOCK
        else:
            decision = RiskDecision.STEP_UP

        state["decision"] = decision.value

        # Request explanation for high-risk transactions
        state["explanation_requested"] = risk_score > config.risk_threshold_allow

        logger.info(
            "decision_made",
            decision=decision.value,
            risk_score=risk_score,
        )

        return state

    def _should_alert(self, state: FraudDetectionState) -> str:
        """Determine if alert should be sent."""
        decision = state.get("decision")
        risk_score = state.get("risk_score", 0.0)

        if decision in ["block", "step_up"] or risk_score > 0.7:
            return "alert"
        return "publish"

    async def _send_alert(
        self,
        state: FraudDetectionState,
    ) -> FraudDetectionState:
        """Send fraud alert event."""
        transaction_data = state["transaction"]
        transaction_id = UUID(transaction_data.get("transaction_id", str(UUID(int=0))))

        alert_level = "critical" if state["decision"] == "block" else "warning"

        event = FraudAlertEvent(
            source=self.name,
            transaction_id=transaction_id,
            risk_score=state["risk_score"],
            decision=RiskDecision(state["decision"]),
            alert_level=alert_level,
            requires_review=state["decision"] == "step_up",
        )

        await self.publish_event(event)
        state["alert_sent"] = True

        logger.warning(
            "fraud_alert_sent",
            transaction_id=str(transaction_id),
            alert_level=alert_level,
        )

        return state

    async def _publish_results(
        self,
        state: FraudDetectionState,
    ) -> FraudDetectionState:
        """Publish risk assessment results."""
        transaction_data = state["transaction"]
        transaction_id = UUID(transaction_data.get("transaction_id", str(UUID(int=0))))

        event = RiskAssessmentCompletedEvent(
            source=self.name,
            transaction_id=transaction_id,
            risk_score=state["risk_score"],
            decision=RiskDecision(state["decision"]),
            confidence=state["confidence"],
            model_version=state["model_version"],
            latency_ms=state["context"].get("latency_ms", 0.0),
        )

        await self.publish_event(event)

        state["status"] = "completed"
        state["result"] = {
            "transaction_id": str(transaction_id),
            "risk_score": state["risk_score"],
            "decision": state["decision"],
            "confidence": state["confidence"],
            "explanation_requested": state["explanation_requested"],
        }

        return state

    async def process(self, transaction: Transaction | dict[str, Any]) -> dict[str, Any]:
        """
        Process a transaction through fraud detection.

        Args:
            transaction: Transaction to process.

        Returns:
            Risk assessment result.
        """
        if isinstance(transaction, Transaction):
            transaction_data = transaction.model_dump(mode="json")
        else:
            transaction_data = transaction

        initial_state = FraudDetectionState(
            **self._create_initial_state(),
            transaction=transaction_data,
            risk_score=None,
            decision=None,
            confidence=None,
            model_version=None,
            explanation_requested=False,
            alert_sent=False,
        )

        final_state = await self._run_graph(initial_state)
        return final_state.get("result", {})

    async def process_batch(
        self,
        transactions: list[Transaction | dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Process multiple transactions.

        Args:
            transactions: List of transactions to process.

        Returns:
            List of risk assessment results.
        """
        results = []
        for transaction in transactions:
            result = await self.process(transaction)
            results.append(result)
        return results
