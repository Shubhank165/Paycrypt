"""
Agent Orchestrator.

Coordinates all PayCrypt agents through a shared event bus
and manages agent lifecycle.
"""

import asyncio
from typing import Any, Callable
from uuid import UUID

from paycrypt.agents.base import BaseAgent, agent_registry
from paycrypt.core.config import settings
from paycrypt.core.events import (
    BaseEvent,
    DriftDetectedEvent,
    FeedbackReceivedEvent,
    RiskAssessmentCompletedEvent,
    TransactionReceivedEvent,
    deserialize_event,
)
from paycrypt.core.interfaces import IEventBus
from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


class AgentOrchestrator:
    """
    Orchestrates all PayCrypt agents.

    Responsibilities:
    - Route events to appropriate agents
    - Manage agent lifecycle
    - Handle agent failures and retries
    - Coordinate cross-agent workflows
    """

    def __init__(self, event_bus: IEventBus) -> None:
        """
        Initialize the orchestrator.

        Args:
            event_bus: Event bus for inter-agent communication.
        """
        self.event_bus = event_bus
        self._handlers: dict[str, list[Callable]] = {}
        self._running = False
        self._tasks: list[asyncio.Task] = []

        # Register default event handlers
        self._register_default_handlers()

        logger.info("orchestrator_initialized")

    def _register_default_handlers(self) -> None:
        """Register default event handlers."""
        # Transaction events -> Fraud Detection Agent
        self.register_handler(
            "transaction.received",
            self._handle_transaction_received,
        )

        # Assessment events -> Explainability Agent (for high-risk)
        self.register_handler(
            "risk.assessment.completed",
            self._handle_assessment_completed,
        )

        # Drift events -> Model Adaptation Agent
        self.register_handler(
            "drift.detected",
            self._handle_drift_detected,
        )

        # Feedback events -> Model Adaptation Agent
        self.register_handler(
            "feedback.received",
            self._handle_feedback_received,
        )

    def register_handler(
        self,
        event_type: str,
        handler: Callable[[BaseEvent], Any],
    ) -> None:
        """
        Register an event handler.

        Args:
            event_type: Event type to handle.
            handler: Handler function.
        """
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)

        logger.debug(
            "handler_registered",
            event_type=event_type,
        )

    def register_agent(self, agent: BaseAgent) -> None:
        """
        Register an agent with the orchestrator.

        Args:
            agent: Agent instance to register.
        """
        agent_registry.register(agent)

    async def _handle_transaction_received(
        self,
        event: TransactionReceivedEvent,
    ) -> None:
        """Handle incoming transaction events."""
        fraud_agent = agent_registry.get("FraudDetectionAgent")
        if not fraud_agent:
            logger.warning("fraud_detection_agent_not_registered")
            return

        try:
            result = await fraud_agent.process({
                "transaction_id": str(event.transaction_id),
                "amount": event.amount,
                "currency": event.currency,
                "channel": event.channel,
                "institution_id": event.institution_id,
            })

            logger.info(
                "transaction_processed",
                transaction_id=str(event.transaction_id),
                decision=result.get("decision"),
            )

        except Exception as e:
            logger.error(
                "transaction_processing_failed",
                transaction_id=str(event.transaction_id),
                error=str(e),
            )

    async def _handle_assessment_completed(
        self,
        event: RiskAssessmentCompletedEvent,
    ) -> None:
        """Handle completed risk assessments."""
        # Generate explanation for high-risk transactions
        if event.risk_score > settings.inference.risk_threshold_allow:
            explain_agent = agent_registry.get("ExplainabilityAgent")
            if explain_agent:
                try:
                    await explain_agent.process(
                        transaction={"transaction_id": str(event.transaction_id)},
                        assessment={
                            "risk_score": event.risk_score,
                            "decision": event.decision.value,
                            "confidence": event.confidence,
                            "model_version": event.model_version,
                        },
                    )
                except Exception as e:
                    logger.error(
                        "explanation_generation_failed",
                        error=str(e),
                    )

        # Collect for drift detection
        adaptation_agent = agent_registry.get("ModelAdaptationAgent")
        if adaptation_agent:
            # In production, would batch these
            pass

    async def _handle_drift_detected(
        self,
        event: DriftDetectedEvent,
    ) -> None:
        """Handle drift detection events."""
        if event.severity == "high":
            logger.warning(
                "high_severity_drift_detected",
                model_version=event.model_version,
                drift_score=event.drift_score,
            )

            # Could trigger immediate response
            evolution_agent = agent_registry.get("FraudEvolutionAgent")
            if evolution_agent:
                # Run stress test to understand drift impact
                try:
                    await evolution_agent.process({
                        "num_samples": 50,
                        "purpose": "drift_investigation",
                    })
                except Exception as e:
                    logger.error(
                        "stress_test_failed",
                        error=str(e),
                    )

    async def _handle_feedback_received(
        self,
        event: FeedbackReceivedEvent,
    ) -> None:
        """Handle feedback events."""
        adaptation_agent = agent_registry.get("ModelAdaptationAgent")
        if adaptation_agent:
            try:
                await adaptation_agent.process_feedback(event)
            except Exception as e:
                logger.error(
                    "feedback_processing_failed",
                    error=str(e),
                )

    async def _event_loop(self, topic: str) -> None:
        """Main event processing loop for a topic."""
        async for event_data in self.event_bus.subscribe(
            topic,
            group=f"orchestrator-{settings.institution_id}",
        ):
            try:
                event = deserialize_event(event_data.model_dump())
                handlers = self._handlers.get(event.event_type, [])

                for handler in handlers:
                    try:
                        await handler(event)
                    except Exception as e:
                        logger.error(
                            "handler_execution_failed",
                            event_type=event.event_type,
                            error=str(e),
                        )

            except Exception as e:
                logger.error(
                    "event_processing_failed",
                    error=str(e),
                )

    async def start(self) -> None:
        """Start the orchestrator event loops."""
        if self._running:
            return

        self._running = True
        logger.info("orchestrator_starting")

        # Subscribe to relevant topics
        topics = [
            "transactions",
            "fraud-alerts",
            "model-updates",
            "feedback",
        ]

        for topic in topics:
            task = asyncio.create_task(self._event_loop(topic))
            self._tasks.append(task)

        logger.info("orchestrator_started", topics=topics)

    async def stop(self) -> None:
        """Stop the orchestrator."""
        if not self._running:
            return

        self._running = False

        # Cancel all tasks
        for task in self._tasks:
            task.cancel()

        # Wait for cancellation
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        logger.info("orchestrator_stopped")

    async def process_transaction(
        self,
        transaction_data: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Process a transaction through the full pipeline.

        Args:
            transaction_data: Transaction to process.

        Returns:
            Complete processing result.
        """
        result = {
            "transaction_id": transaction_data.get("transaction_id"),
            "stages": {},
        }

        # Stage 1: Fraud Detection
        fraud_agent = agent_registry.get("FraudDetectionAgent")
        if fraud_agent:
            detection_result = await fraud_agent.process(transaction_data)
            result["stages"]["detection"] = detection_result
            result["risk_score"] = detection_result.get("risk_score")
            result["decision"] = detection_result.get("decision")

            # Stage 2: Explanation (if needed)
            if detection_result.get("explanation_requested"):
                explain_agent = agent_registry.get("ExplainabilityAgent")
                if explain_agent:
                    explanation_result = await explain_agent.process(
                        transaction=transaction_data,
                        assessment=detection_result,
                    )
                    result["stages"]["explanation"] = explanation_result
                    result["explanation"] = explanation_result.get("narrative")

        return result

    async def run_periodic_tasks(self) -> None:
        """Run periodic maintenance tasks."""
        while self._running:
            try:
                # Run drift detection every hour
                adaptation_agent = agent_registry.get("ModelAdaptationAgent")
                if adaptation_agent:
                    # Would get recent predictions from storage
                    # await adaptation_agent.process(recent_predictions)
                    pass

                # Run stress testing daily
                # evolution_agent = agent_registry.get("FraudEvolutionAgent")
                # if evolution_agent:
                #     await evolution_agent.process()

            except Exception as e:
                logger.error("periodic_task_failed", error=str(e))

            # Wait before next run
            await asyncio.sleep(3600)  # 1 hour

    def get_agent_status(self) -> dict[str, Any]:
        """Get status of all registered agents."""
        return {
            "registered_agents": agent_registry.list_agents(),
            "running": self._running,
            "active_tasks": len(self._tasks),
        }
