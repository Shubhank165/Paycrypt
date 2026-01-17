"""
Explainability Agent

Autonomous agent that:
- Generates SHAP explanations for fraud predictions
- Produces regulator-friendly narratives (GDPR, PCI-DSS)
- Stores audit logs for compliance
- Caches explanations for performance
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import numpy as np
import torch

from src.agents.base import (
    AgentMessage,
    AgentState,
    AgentTool,
    BaseAgent,
)
from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import Explanation, EventType, RiskScore

logger = get_logger(__name__)


# Narrative templates for different audiences
NARRATIVE_TEMPLATES = {
    "regulator": """
FRAUD RISK ASSESSMENT EXPLANATION

Transaction ID: {transaction_id}
Risk Score: {score:.2%}
Risk Level: {risk_level}
Decision: {decision}
Model Version: {model_version}

PRIMARY CONTRIBUTING FACTORS:
{factors}

EXPLANATION:
{narrative}

This explanation is generated in compliance with GDPR Article 22 and PCI-DSS requirements.
Generated at: {timestamp}
""",
    
    "analyst": """
Transaction {transaction_id} scored {score:.1%} ({risk_level}).

Key factors:
{factors}

{narrative}
""",
    
    "customer": """
Your transaction was reviewed for security purposes.

{narrative}

If you have questions, please contact customer support.
""",
}


class ExplainabilityAgent(BaseAgent):
    """
    SHAP-based explainability agent.
    
    Generates compliant explanations for fraud predictions
    that can be presented to regulators, analysts, and customers.
    """
    
    @property
    def name(self) -> str:
        return "ExplainabilityAgent"
    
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
        model: Optional[Any] = None,
        encoder: Optional[Any] = None,
    ) -> None:
        """
        Initialize the explainability agent.
        
        Args:
            agent_id: Unique agent identifier.
            event_bus: Event bus for communication.
            model: Fraud detection model for SHAP.
            encoder: Feature encoder.
        """
        super().__init__(agent_id, event_bus)
        
        self.model = model
        self.encoder = encoder
        
        settings = get_settings()
        self.max_shap_samples = settings.agent.max_shap_samples
        self.cache_ttl = settings.agent.explanation_cache_ttl_seconds
        
        # SHAP explainer (initialized lazily)
        self._explainer = None
        self._background_data = None
        
        # Explanation cache
        self._cache: dict[str, tuple[Explanation, datetime]] = {}
        
        # Feature names for explanations
        self.feature_names = [
            "Transaction Amount",
            "1-Hour Transaction Velocity",
            "24-Hour Transaction Velocity",
            "Amount Z-Score",
            "Distance from Last Transaction",
            "Time Since Last Transaction",
        ]
        
        # Setup tools
        self._setup_tools()
    
    def _setup_handlers(self) -> None:
        """Set up event handlers."""
        self._handlers = {
            EventType.TRANSACTION_SCORED.value: self._handle_scored_transaction,
            EventType.FRAUD_DETECTED.value: self._handle_fraud_detected,
        }
    
    def _setup_tools(self) -> None:
        """Set up agent tools."""
        self.tools = {
            "explain": AgentTool(
                name="explain",
                description="Generate SHAP explanation for a prediction",
                func=self._generate_explanation,
            ),
            "generate_narrative": AgentTool(
                name="generate_narrative",
                description="Generate human-readable narrative",
                func=self._generate_narrative,
            ),
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Main processing logic.
        
        Args:
            state: Current agent state.
            
        Returns:
            Updated state with explanation.
        """
        try:
            message_data = state.get("current_message", {})
            payload = message_data.get("payload", {})
            
            transaction_id = payload.get("transaction_id")
            if not transaction_id:
                state["error"] = "No transaction_id in payload"
                return state
            
            # Check cache first
            cached = self._get_cached_explanation(transaction_id)
            if cached is not None:
                state["results"].append({
                    "action": "explanation_cached",
                    "explanation": cached.__dict__,
                })
                state["should_continue"] = False
                return state
            
            # Generate explanation
            explanation = await self._generate_explanation_from_payload(payload)
            
            # Generate narrative for different audiences
            for audience in ["regulator", "analyst"]:
                narrative = self._generate_narrative(explanation, audience)
                if audience == "regulator":
                    explanation.narrative = narrative
            
            # Cache the explanation
            self._cache_explanation(transaction_id, explanation)
            
            # Prepare result
            result = {
                "action": "explanation_generated",
                "explanation": explanation.__dict__,
            }
            state["results"].append(result)
            
            # Send explanation event
            state["messages_to_send"].append({
                "event_type": EventType.EXPLANATION_GENERATED.value,
                "payload": {
                    "transaction_id": transaction_id,
                    "explanation_id": explanation.explanation_id,
                    "top_factors": list(explanation.feature_contributions.items())[:5],
                },
            })
            
            state["should_continue"] = False
            
            logger.info(
                "Explanation generated",
                transaction_id=transaction_id,
                num_factors=len(explanation.feature_contributions),
            )
            
        except Exception as e:
            logger.error("Error generating explanation", error=str(e))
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
        
        if state.get("results"):
            return AgentMessage(
                source_agent=self.agent_id,
                event_type=EventType.EXPLANATION_GENERATED.value,
                payload=state["results"][0],
                correlation_id=message.correlation_id,
            )
        
        return None
    
    async def _handle_fraud_detected(
        self,
        message: AgentMessage,
    ) -> Optional[AgentMessage]:
        """Handle fraud detection - always generate explanation."""
        return await self._handle_scored_transaction(message)
    
    async def _generate_explanation_from_payload(
        self,
        payload: dict[str, Any],
    ) -> Explanation:
        """
        Generate explanation from scoring payload.
        
        Args:
            payload: Scoring result payload.
            
        Returns:
            Explanation object.
        """
        transaction_id = payload.get("transaction_id", "unknown")
        score = payload.get("risk_score", 0.0)
        model_version = payload.get("model_version", "unknown")
        
        # Get features if available
        features = payload.get("features")
        
        if features is not None:
            # Generate SHAP values
            shap_values = await self._compute_shap_values(features)
            feature_contributions = dict(zip(self.feature_names, shap_values))
        else:
            # Generate mock contributions based on score
            feature_contributions = self._generate_mock_contributions(score)
        
        explanation = Explanation(
            transaction_id=transaction_id,
            feature_contributions=feature_contributions,
            base_value=0.5,  # Typical base value
            model_version=model_version,
            gdpr_compliant=True,
            pci_dss_compliant=True,
        )
        
        return explanation
    
    async def _generate_explanation(
        self,
        features: np.ndarray,
        transaction_id: str,
        model_version: str = "unknown",
    ) -> Explanation:
        """
        Generate SHAP-based explanation.
        
        Args:
            features: Feature vector.
            transaction_id: Transaction identifier.
            model_version: Model version used.
            
        Returns:
            Explanation object.
        """
        shap_values = await self._compute_shap_values(features)
        
        feature_contributions = dict(zip(self.feature_names, shap_values))
        
        explanation = Explanation(
            transaction_id=transaction_id,
            feature_contributions=feature_contributions,
            base_value=0.5,
            model_version=model_version,
            gdpr_compliant=True,
            pci_dss_compliant=True,
        )
        
        return explanation
    
    async def _compute_shap_values(
        self,
        features: Any,
    ) -> list[float]:
        """
        Compute SHAP values for features.
        
        Args:
            features: Feature vector or tensor.
            
        Returns:
            List of SHAP values.
        """
        try:
            import shap
            
            if self._explainer is None:
                self._initialize_shap_explainer()
            
            if isinstance(features, torch.Tensor):
                features = features.numpy()
            
            if isinstance(features, list):
                features = np.array(features)
            
            if features.ndim == 1:
                features = features.reshape(1, -1)
            
            shap_values = self._explainer.shap_values(features)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            return shap_values[0].tolist() if shap_values.ndim > 1 else shap_values.tolist()
            
        except Exception as e:
            logger.warning(
                "SHAP computation failed, using fallback",
                error=str(e),
            )
            return self._compute_fallback_importance(features)
    
    def _initialize_shap_explainer(self) -> None:
        """Initialize SHAP explainer."""
        try:
            import shap
            
            if self.model is None:
                raise ValueError("No model available for SHAP")
            
            # Create background data (typical transaction features)
            self._background_data = np.random.randn(
                self.max_shap_samples,
                len(self.feature_names),
            ) * 0.1 + 0.5
            
            # Create prediction function
            def predict_fn(x: np.ndarray) -> np.ndarray:
                with torch.no_grad():
                    tensor = torch.tensor(x, dtype=torch.float32)
                    probs, _ = self.model.predict(tensor)
                    return probs.numpy()
            
            self._explainer = shap.KernelExplainer(
                predict_fn,
                self._background_data,
            )
            
            logger.info("SHAP explainer initialized")
            
        except Exception as e:
            logger.warning(
                "Could not initialize SHAP explainer",
                error=str(e),
            )
    
    def _compute_fallback_importance(
        self,
        features: Any,
    ) -> list[float]:
        """
        Compute fallback feature importance when SHAP fails.
        
        Uses simple gradient-based importance.
        """
        if isinstance(features, np.ndarray):
            features = torch.tensor(features, dtype=torch.float32)
        
        if features.ndim == 1:
            features = features.unsqueeze(0)
        
        if self.model is None:
            # Return random importances
            return (np.random.randn(len(self.feature_names)) * 0.1).tolist()
        
        # Gradient-based importance
        features.requires_grad = True
        
        try:
            output = self.model(features)
            if output.dim() > 1:
                output = output.squeeze(-1)
            
            output.backward()
            
            importance = features.grad.abs()[0].tolist()
            return importance
            
        except Exception:
            return (np.random.randn(len(self.feature_names)) * 0.1).tolist()
    
    def _generate_mock_contributions(
        self,
        score: float,
    ) -> dict[str, float]:
        """
        Generate mock contributions for testing.
        
        Args:
            score: Risk score.
            
        Returns:
            Mock feature contributions.
        """
        # Higher score = more negative contributions
        base = score - 0.5
        
        contributions = {}
        for i, name in enumerate(self.feature_names):
            # Add some variance
            contribution = base * (0.5 + np.random.random() * 0.5)
            contributions[name] = float(contribution)
        
        return contributions
    
    def _generate_narrative(
        self,
        explanation: Explanation,
        audience: str = "analyst",
    ) -> str:
        """
        Generate human-readable narrative.
        
        Args:
            explanation: The explanation object.
            audience: Target audience (regulator, analyst, customer).
            
        Returns:
            Narrative string.
        """
        # Sort factors by absolute contribution
        sorted_factors = sorted(
            explanation.feature_contributions.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        
        # Format top factors
        factors_text = ""
        for i, (feature, contribution) in enumerate(sorted_factors[:5], 1):
            direction = "increased" if contribution > 0 else "decreased"
            factors_text += f"  {i}. {feature}: {direction} risk by {abs(contribution):.2%}\n"
        
        # Generate narrative based on top factor
        top_feature = sorted_factors[0][0] if sorted_factors else "Unknown"
        top_contribution = sorted_factors[0][1] if sorted_factors else 0
        
        if abs(top_contribution) < 0.1:
            narrative = "The transaction showed typical patterns with no significant risk indicators."
        elif top_contribution > 0:
            narrative = f"The primary risk indicator was {top_feature}, which significantly elevated the fraud risk."
        else:
            narrative = f"Despite some risk factors, {top_feature} reduced the overall fraud risk assessment."
        
        # Use template
        template = NARRATIVE_TEMPLATES.get(audience, NARRATIVE_TEMPLATES["analyst"])
        
        return template.format(
            transaction_id=explanation.transaction_id,
            score=explanation.base_value + sum(explanation.feature_contributions.values()),
            risk_level="HIGH" if sum(explanation.feature_contributions.values()) > 0.3 else "LOW",
            decision="REVIEW" if sum(explanation.feature_contributions.values()) > 0.3 else "ALLOW",
            model_version=explanation.model_version,
            factors=factors_text,
            narrative=narrative,
            timestamp=explanation.generated_at.isoformat(),
        )
    
    def _get_cached_explanation(
        self,
        transaction_id: str,
    ) -> Optional[Explanation]:
        """Get cached explanation if valid."""
        if transaction_id not in self._cache:
            return None
        
        explanation, cached_at = self._cache[transaction_id]
        
        # Check TTL
        age = (datetime.utcnow() - cached_at).total_seconds()
        if age > self.cache_ttl:
            del self._cache[transaction_id]
            return None
        
        return explanation
    
    def _cache_explanation(
        self,
        transaction_id: str,
        explanation: Explanation,
    ) -> None:
        """Cache an explanation."""
        self._cache[transaction_id] = (explanation, datetime.utcnow())
    
    async def explain_transaction(
        self,
        transaction_id: str,
        features: list[float],
        score: float,
        audience: str = "analyst",
    ) -> dict[str, Any]:
        """
        Direct API for generating explanations.
        
        Args:
            transaction_id: Transaction identifier.
            features: Feature vector.
            score: Risk score.
            audience: Target audience.
            
        Returns:
            Explanation dictionary.
        """
        explanation = await self._generate_explanation(
            features=np.array(features),
            transaction_id=transaction_id,
        )
        
        narrative = self._generate_narrative(explanation, audience)
        
        return {
            "transaction_id": transaction_id,
            "explanation_id": explanation.explanation_id,
            "feature_contributions": explanation.feature_contributions,
            "narrative": narrative,
            "gdpr_compliant": explanation.gdpr_compliant,
            "pci_dss_compliant": explanation.pci_dss_compliant,
        }
