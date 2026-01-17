"""
Explainability Agent.

Generates SHAP explanations and regulatory-compliant narratives
for fraud detection decisions.
"""
from __future__ import annotations
from datetime import datetime, timedelta
from typing import Any, TypedDict
from uuid import uuid4

import numpy as np
from langgraph.graph import StateGraph, END

from paycrypt.agents.base import BaseAgent, AgentState
from paycrypt.core.config import settings
from paycrypt.core.events import ExplanationGeneratedEvent
from paycrypt.core.interfaces import IAuditLogger, IEventBus, IExplainer
from paycrypt.core.logging import get_logger
from paycrypt.core.models import FraudExplanation, RiskAssessment, Transaction

logger = get_logger(__name__)


class ExplainabilityState(AgentState):
    """State for explainability agent."""

    transaction: dict[str, Any] | None
    assessment: dict[str, Any] | None
    shap_values: dict[str, float] | None
    narrative: str | None
    regulatory_summary: str | None
    explanation_id: str | None


class ExplainabilityAgent(BaseAgent):
    """
    Agent for generating model explanations.

    Workflow:
    1. Receive transaction and risk assessment
    2. Calculate SHAP values for the prediction
    3. Generate human-readable narrative
    4. Create regulatory-compliant summary
    5. Store audit log and publish explanation
    """

    def __init__(
        self,
        event_bus: IEventBus,
        explainer: IExplainer,
        audit_logger: IAuditLogger,
    ) -> None:
        """
        Initialize explainability agent.

        Args:
            event_bus: Event bus for communication.
            explainer: SHAP explainer service.
            audit_logger: Audit logging service.
        """
        self.explainer = explainer
        self.audit_logger = audit_logger

        super().__init__(name="ExplainabilityAgent", event_bus=event_bus)

    def _build_graph(self) -> StateGraph:
        """Build the explainability workflow graph."""
        graph = StateGraph(ExplainabilityState)

        # Add nodes
        graph.add_node("validate", self._validate_input)
        graph.add_node("calculate_shap", self._calculate_shap_values)
        graph.add_node("generate_narrative", self._generate_narrative)
        graph.add_node("create_regulatory", self._create_regulatory_summary)
        graph.add_node("store_audit", self._store_audit_log)
        graph.add_node("publish", self._publish_explanation)

        # Add edges
        graph.set_entry_point("validate")
        graph.add_edge("validate", "calculate_shap")
        graph.add_edge("calculate_shap", "generate_narrative")
        graph.add_edge("generate_narrative", "create_regulatory")
        graph.add_edge("create_regulatory", "store_audit")
        graph.add_edge("store_audit", "publish")
        graph.add_edge("publish", END)

        return graph

    async def _validate_input(
        self,
        state: ExplainabilityState,
    ) -> ExplainabilityState:
        """Validate input transaction and assessment."""
        transaction = state.get("transaction")
        assessment = state.get("assessment")

        if not transaction:
            state["status"] = "failed"
            state["error"] = "No transaction provided"
            return state

        if not assessment:
            state["status"] = "failed"
            state["error"] = "No assessment provided"
            return state

        state["explanation_id"] = str(uuid4())

        logger.debug(
            "input_validated",
            explanation_id=state["explanation_id"],
        )

        return state

    async def _calculate_shap_values(
        self,
        state: ExplainabilityState,
    ) -> ExplainabilityState:
        """Calculate SHAP values for the prediction."""
        transaction_data = state["transaction"]
        assessment_data = state["assessment"]

        try:
            transaction = Transaction(**transaction_data)
            assessment = RiskAssessment(**assessment_data)

            explanation = await self.explainer.explain(transaction, assessment)

            state["shap_values"] = explanation.feature_contributions
            state["context"]["base_value"] = explanation.base_value
            state["context"]["output_value"] = explanation.output_value

            logger.info(
                "shap_calculated",
                num_features=len(explanation.feature_contributions),
                top_feature=max(
                    explanation.feature_contributions.items(),
                    key=lambda x: abs(x[1]),
                    default=("none", 0.0),
                )[0],
            )

        except Exception as e:
            logger.error("shap_calculation_failed", error=str(e))
            state["shap_values"] = {}

        return state

    async def _generate_narrative(
        self,
        state: ExplainabilityState,
    ) -> ExplainabilityState:
        """Generate human-readable explanation narrative."""
        shap_values = state.get("shap_values", {})
        transaction = state.get("transaction", {})
        assessment = state.get("assessment", {})

        if not shap_values:
            state["narrative"] = "Unable to generate explanation due to missing data."
            return state

        # Sort features by absolute SHAP value
        sorted_features = sorted(
            shap_values.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        # Build narrative
        risk_score = assessment.get("risk_score", 0.0)
        decision = assessment.get("decision", "unknown")

        narrative_parts = [
            f"Transaction Risk Assessment: {risk_score:.1%} risk score, decision: {decision}.",
            "",
            "Key factors contributing to this assessment:",
        ]

        for i, (feature, value) in enumerate(sorted_features[:5], 1):
            direction = "increased" if value > 0 else "decreased"
            impact = abs(value)

            # Convert feature name to human-readable
            feature_name = self._humanize_feature_name(feature)

            narrative_parts.append(
                f"{i}. {feature_name}: {direction} risk by {impact:.2%}"
            )

        # Add transaction context
        amount = transaction.get("amount", 0)
        channel = transaction.get("channel", "unknown")
        narrative_parts.extend([
            "",
            f"Transaction details: {amount} via {channel} channel.",
        ])

        state["narrative"] = "\n".join(narrative_parts)

        logger.debug("narrative_generated")

        return state

    def _humanize_feature_name(self, feature: str) -> str:
        """Convert feature name to human-readable format."""
        mappings = {
            "amount_normalized": "Transaction amount",
            "amount_log": "Transaction size",
            "hour_sin": "Time of day",
            "hour_cos": "Time of day",
            "is_weekend": "Weekend transaction",
            "is_international": "Cross-border transaction",
            "velocity_last_hour": "Recent transaction frequency",
            "transaction_count_24h": "Daily transaction count",
            "avg_amount_ratio_7d": "Amount vs. typical spending",
            "unique_merchants_7d": "Merchant diversity",
            "merchant_fraud_rate_30d": "Merchant risk profile",
        }
        return mappings.get(feature, feature.replace("_", " ").title())

    async def _create_regulatory_summary(
        self,
        state: ExplainabilityState,
    ) -> ExplainabilityState:
        """Create regulatory-compliant explanation summary."""
        shap_values = state.get("shap_values", {})
        assessment = state.get("assessment", {})

        # GDPR-compliant summary (no PII, explains automated decision)
        risk_score = assessment.get("risk_score", 0.0)
        decision = assessment.get("decision", "unknown")

        # Get top factors
        sorted_features = sorted(
            shap_values.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:3]

        factors = ", ".join([
            self._humanize_feature_name(f).lower()
            for f, _ in sorted_features
        ])

        summary = f"""
AUTOMATED DECISION EXPLANATION
(GDPR Article 22 / PCI-DSS Compliance)

Decision Type: Fraud Risk Assessment
Risk Score: {risk_score:.1%}
Outcome: {decision.upper()}

This decision was made by an automated fraud detection system.
The primary factors considered were: {factors}.

No personal identification data was used in making this decision.
The assessment is based solely on transaction patterns and behavioral analytics.

You have the right to:
- Request human review of this decision
- Obtain a detailed explanation of the factors considered
- Contest this decision through our customer service channels

Model Version: {assessment.get('model_version', 'N/A')}
Assessment ID: {state.get('explanation_id', 'N/A')}
Generated: {datetime.utcnow().isoformat()}
""".strip()

        state["regulatory_summary"] = summary

        logger.debug("regulatory_summary_created")

        return state

    async def _store_audit_log(
        self,
        state: ExplainabilityState,
    ) -> ExplainabilityState:
        """Store explanation in audit log."""
        from paycrypt.core.models import AuditLogEntry

        transaction = state.get("transaction", {})
        assessment = state.get("assessment", {})

        entry = AuditLogEntry(
            event_type="explanation_generated",
            transaction_id=transaction.get("transaction_id"),
            institution_id=settings.institution_id,
            actor_type="agent",
            actor_id=self.name,
            action="generate_explanation",
            resource_type="explanation",
            resource_id=state.get("explanation_id"),
            decision=assessment.get("decision"),
            risk_score=assessment.get("risk_score"),
            model_version=assessment.get("model_version"),
            metadata={
                "num_features_explained": len(state.get("shap_values", {})),
                "has_narrative": bool(state.get("narrative")),
                "has_regulatory_summary": bool(state.get("regulatory_summary")),
            },
            expires_at=datetime.utcnow() + timedelta(
                days=settings.compliance.explanation_retention_days
            ),
        )

        await self.audit_logger.log(entry)

        logger.info(
            "audit_log_stored",
            explanation_id=state.get("explanation_id"),
        )

        return state

    async def _publish_explanation(
        self,
        state: ExplainabilityState,
    ) -> ExplainabilityState:
        """Publish explanation event."""
        from uuid import UUID

        transaction = state.get("transaction", {})

        event = ExplanationGeneratedEvent(
            source=self.name,
            transaction_id=UUID(transaction.get("transaction_id", str(uuid4()))),
            explanation_id=UUID(state.get("explanation_id", str(uuid4()))),
            narrative_summary=state.get("narrative", "")[:200],  # Truncate for event
        )

        await self.publish_event(event)

        state["status"] = "completed"
        state["result"] = {
            "explanation_id": state.get("explanation_id"),
            "shap_values": state.get("shap_values"),
            "narrative": state.get("narrative"),
            "regulatory_summary": state.get("regulatory_summary"),
        }

        return state

    async def process(
        self,
        transaction: Transaction | dict[str, Any],
        assessment: RiskAssessment | dict[str, Any],
    ) -> dict[str, Any]:
        """
        Generate explanation for a risk assessment.

        Args:
            transaction: The assessed transaction.
            assessment: The risk assessment result.

        Returns:
            Explanation with SHAP values and narratives.
        """
        transaction_data = (
            transaction.model_dump() if isinstance(transaction, Transaction)
            else transaction
        )
        assessment_data = (
            assessment.model_dump() if isinstance(assessment, RiskAssessment)
            else assessment
        )

        initial_state = ExplainabilityState(
            **self._create_initial_state(),
            transaction=transaction_data,
            assessment=assessment_data,
            shap_values=None,
            narrative=None,
            regulatory_summary=None,
            explanation_id=None,
        )

        final_state = await self._run_graph(initial_state)
        return final_state.get("result", {})

    async def get_explanation(
        self,
        explanation_id: str,
    ) -> FraudExplanation | None:
        """
        Retrieve a stored explanation.

        Args:
            explanation_id: Explanation ID to retrieve.

        Returns:
            Stored explanation or None.
        """
        # Would query from storage in production
        return None
