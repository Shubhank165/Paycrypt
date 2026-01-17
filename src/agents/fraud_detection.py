"""
Fraud Detection Agent

Autonomous agent that:
- Consumes transaction stream
- Calls inference service for real-time scoring
- Produces risk scores with metadata
- Triggers downstream agents
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import torch

from src.agents.base import (
    AgentMessage,
    AgentState,
    AgentTool,
    BaseAgent,
)
from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import (
    DecisionAction,
    EventType,
    RiskLevel,
    RiskScore,
    Transaction,
)
from src.core.utils import Timer

logger = get_logger(__name__)


class FraudDetectionAgent(BaseAgent):
    """
    Real-time fraud detection agent.
    
    Processes incoming transactions, scores them using the
    fraud detection model, and triggers appropriate actions.
    """
    
    @property
    def name(self) -> str:
        return "FraudDetectionAgent"
    
    @property
    def subscribed_events(self) -> list[str]:
        return [
            EventType.TRANSACTION_RECEIVED.value,
        ]
    
    def __init__(
        self,
        agent_id: Optional[str] = None,
        event_bus: Optional[Any] = None,
        model: Optional[Any] = None,
        encoder: Optional[Any] = None,
    ) -> None:
        """
        Initialize the fraud detection agent.
        
        Args:
            agent_id: Unique agent identifier.
            event_bus: Event bus for communication.
            model: Fraud detection model.
            encoder: Feature encoder.
        """
        super().__init__(agent_id, event_bus)
        
        self.model = model
        self.encoder = encoder
        
        settings = get_settings()
        self.fraud_threshold = settings.model.fraud_threshold
        self.high_risk_threshold = settings.model.high_risk_threshold
        self.critical_threshold = settings.model.critical_threshold
        self.max_latency_ms = settings.model.max_inference_latency_ms
        
        # Metrics tracking
        self._total_processed = 0
        self._total_fraud_detected = 0
        self._avg_latency_ms = 0.0
        
        # Setup tools
        self._setup_tools()
    
    def _setup_handlers(self) -> None:
        """Set up event handlers."""
        self._handlers = {
            EventType.TRANSACTION_RECEIVED.value: self._handle_transaction,
        }
    
    def _setup_tools(self) -> None:
        """Set up agent tools."""
        self.tools = {
            "score_transaction": AgentTool(
                name="score_transaction",
                description="Score a transaction for fraud risk",
                func=self._score_transaction,
            ),
            "make_decision": AgentTool(
                name="make_decision",
                description="Make a decision based on risk score",
                func=self._make_decision,
            ),
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Main processing logic.
        
        Args:
            state: Current agent state.
            
        Returns:
            Updated state with scoring results.
        """
        try:
            message_data = state.get("current_message", {})
            payload = message_data.get("payload", {})
            
            # Extract transaction
            transaction_data = payload.get("transaction", {})
            if not transaction_data:
                state["error"] = "No transaction data in message"
                return state
            
            # Score transaction
            with Timer() as timer:
                risk_score = await self._score_transaction_from_dict(transaction_data)
            
            # Check latency
            if timer.elapsed_ms > self.max_latency_ms:
                logger.warning(
                    "Inference latency exceeded threshold",
                    latency_ms=timer.elapsed_ms,
                    threshold_ms=self.max_latency_ms,
                )
            
            # Make decision
            decision = self._make_decision(risk_score)
            
            # Prepare result
            result = {
                "transaction_id": risk_score.transaction_id,
                "risk_score": risk_score.score,
                "risk_level": risk_score.risk_level.value,
                "decision": decision.value,
                "confidence": risk_score.confidence,
                "latency_ms": timer.elapsed_ms,
                "model_version": risk_score.model_version,
                "timestamp": datetime.utcnow().isoformat(),
            }
            
            state["results"].append(result)
            state["transaction_id"] = risk_score.transaction_id
            
            # Prepare messages for downstream agents
            state["messages_to_send"] = [
                {
                    "event_type": EventType.TRANSACTION_SCORED.value,
                    "payload": result,
                },
            ]
            
            # If fraud detected, send additional event
            if risk_score.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]:
                state["messages_to_send"].append({
                    "event_type": EventType.FRAUD_DETECTED.value,
                    "payload": result,
                })
            
            # Update metrics
            self._total_processed += 1
            if risk_score.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]:
                self._total_fraud_detected += 1
            
            # Update running average latency
            self._avg_latency_ms = (
                (self._avg_latency_ms * (self._total_processed - 1) + timer.elapsed_ms)
                / self._total_processed
            )
            
            state["should_continue"] = False
            
            logger.info(
                "Transaction scored",
                transaction_id=risk_score.transaction_id,
                score=risk_score.score,
                decision=decision.value,
                latency_ms=timer.elapsed_ms,
            )
            
        except Exception as e:
            logger.error("Error processing transaction", error=str(e))
            state["error"] = str(e)
        
        return state
    
    async def _handle_transaction(
        self,
        message: AgentMessage,
    ) -> Optional[AgentMessage]:
        """Handle incoming transaction message."""
        state = self.create_initial_state(message)
        state = await self.process(state)
        
        # Send outbound messages
        for msg_data in state.get("messages_to_send", []):
            await self.send_message(
                event_type=msg_data["event_type"],
                payload=msg_data["payload"],
                correlation_id=message.correlation_id,
            )
        
        # Return response if needed
        if state.get("results"):
            return AgentMessage(
                source_agent=self.agent_id,
                event_type=EventType.TRANSACTION_SCORED.value,
                payload=state["results"][0],
                correlation_id=message.correlation_id,
            )
        
        return None
    
    async def _score_transaction_from_dict(
        self,
        transaction_data: dict[str, Any],
    ) -> RiskScore:
        """
        Score a transaction from dictionary data.
        
        Args:
            transaction_data: Transaction as dictionary.
            
        Returns:
            RiskScore object.
        """
        transaction_id = transaction_data.get("transaction_id", "unknown")
        
        # Convert to feature vector
        if "feature_vector" in transaction_data:
            features = torch.tensor(
                transaction_data["feature_vector"],
                dtype=torch.float32,
            ).unsqueeze(0)
        else:
            # Extract basic features
            features = torch.tensor([
                transaction_data.get("amount", 0.0),
                transaction_data.get("velocity_1h", 0.0),
                transaction_data.get("velocity_24h", 0.0),
                transaction_data.get("amount_zscore", 0.0),
                transaction_data.get("distance_from_last", 0.0),
                transaction_data.get("time_since_last", 0.0),
            ], dtype=torch.float32).unsqueeze(0)
        
        # Use encoder if available
        if self.encoder is not None:
            features = self.encoder(features)
        
        return await self._score_transaction(features, transaction_id)
    
    async def _score_transaction(
        self,
        features: torch.Tensor,
        transaction_id: str,
    ) -> RiskScore:
        """
        Score a transaction using the model.
        
        Args:
            features: Encoded feature tensor.
            transaction_id: Transaction identifier.
            
        Returns:
            RiskScore object.
        """
        if self.model is None:
            # Return mock score if no model
            return RiskScore.from_prediction(
                transaction_id=transaction_id,
                fraud_probability=0.1,
                confidence=0.9,
                model_version="mock",
                latency_ms=0.0,
            )
        
        with Timer() as timer:
            with torch.no_grad():
                probabilities, confidence = self.model.predict(features)
        
        fraud_prob = probabilities[0].item()
        conf = confidence[0].item()
        
        return RiskScore.from_prediction(
            transaction_id=transaction_id,
            fraud_probability=fraud_prob,
            confidence=conf,
            model_version=self.model.version,
            latency_ms=timer.elapsed_ms,
        )
    
    def _make_decision(self, risk_score: RiskScore) -> DecisionAction:
        """
        Make a decision based on risk score.
        
        Args:
            risk_score: The computed risk score.
            
        Returns:
            Decision action to take.
        """
        if risk_score.score >= self.critical_threshold:
            return DecisionAction.BLOCK
        elif risk_score.score >= self.high_risk_threshold:
            return DecisionAction.MANUAL_REVIEW
        elif risk_score.score >= self.fraud_threshold:
            return DecisionAction.STEP_UP
        else:
            return DecisionAction.ALLOW
    
    def get_metrics(self) -> dict[str, Any]:
        """Get agent metrics."""
        return {
            "total_processed": self._total_processed,
            "total_fraud_detected": self._total_fraud_detected,
            "fraud_rate": (
                self._total_fraud_detected / self._total_processed
                if self._total_processed > 0 else 0.0
            ),
            "avg_latency_ms": self._avg_latency_ms,
        }
    
    async def score_transaction_direct(
        self,
        transaction: Transaction,
    ) -> RiskScore:
        """
        Direct scoring method for API use.
        
        Args:
            transaction: Transaction to score.
            
        Returns:
            RiskScore object.
        """
        # Convert transaction to feature vector
        features = torch.tensor([
            transaction.amount,
            transaction.velocity_1h,
            transaction.velocity_24h,
            transaction.amount_zscore,
            transaction.distance_from_last or 0.0,
            transaction.time_since_last or 0.0,
        ], dtype=torch.float32).unsqueeze(0)
        
        if self.encoder is not None:
            features = self.encoder(features)
        
        return await self._score_transaction(features, transaction.transaction_id)
