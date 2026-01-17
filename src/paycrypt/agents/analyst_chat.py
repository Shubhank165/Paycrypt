"""
Analyst Chat Agent.

Conversational interface for fraud analysts to query
transaction decisions and receive explanations.
"""
from __future__ import annotations
from typing import Any, TypedDict
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from paycrypt.agents.base import BaseAgent, AgentState
from paycrypt.core.config import settings
from paycrypt.core.events import AnalystQueryEvent, AnalystResponseEvent
from paycrypt.core.interfaces import IAuditLogger, IEventBus
from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


# System prompt for the analyst chat agent
ANALYST_SYSTEM_PROMPT = """You are a fraud detection assistant for PayCrypt, a privacy-preserving payment fraud detection platform.

Your role is to help fraud analysts understand:
1. Why specific transactions were flagged or blocked
2. The risk factors that contributed to decisions
3. Historical patterns and trends
4. Model performance and drift metrics

Guidelines:
- Always be factual and precise
- Reference specific data and metrics when available
- Never reveal raw PII or sensitive customer data
- Explain technical concepts in accessible terms
- Acknowledge uncertainty when appropriate
- Suggest follow-up actions when relevant

When explaining a flagged transaction:
1. State the risk score and decision
2. List the top contributing factors
3. Provide context from similar transactions
4. Suggest next steps for review

Remember: You are assisting trained fraud analysts, so you can use domain-specific terminology."""


class AnalystChatState(AgentState):
    """State for analyst chat agent."""

    query: str
    transaction_id: str | None
    chat_history: list[dict[str, str]]
    retrieved_context: list[dict[str, Any]]
    response: str | None
    sources: list[str]
    confidence: float


class AnalystChatAgent(BaseAgent):
    """
    Conversational agent for fraud analysts.

    Supports:
    - Transaction-specific queries ("Why was TX-123 blocked?")
    - General fraud pattern questions
    - Policy and procedure explanations
    - Model performance queries
    """

    def __init__(
        self,
        event_bus: IEventBus,
        audit_logger: IAuditLogger,
        vector_store: Any | None = None,
        llm: Any | None = None,
    ) -> None:
        """
        Initialize analyst chat agent.

        Args:
            event_bus: Event bus for communication.
            audit_logger: Audit logging service.
            vector_store: Vector store for RAG (optional).
            llm: Language model for generation (optional).
        """
        self.audit_logger = audit_logger
        self.vector_store = vector_store
        self._llm = llm
        self._init_llm()

        super().__init__(name="AnalystChatAgent", event_bus=event_bus)

    def _init_llm(self) -> None:
        """Initialize the language model."""
        if self._llm is not None:
            return

        try:
            if settings.agent.llm_provider == "openai":
                from langchain_openai import ChatOpenAI
                self._llm = ChatOpenAI(
                    model=settings.agent.llm_model,
                    temperature=settings.agent.llm_temperature,
                )
            else:
                # Fallback to a mock LLM for testing
                self._llm = None
                logger.warning("no_llm_configured")
        except Exception as e:
            logger.error("llm_init_failed", error=str(e))
            self._llm = None

    def _build_graph(self) -> StateGraph:
        """Build the analyst chat workflow graph."""
        graph = StateGraph(AnalystChatState)

        # Add nodes
        graph.add_node("parse_query", self._parse_query)
        graph.add_node("retrieve_context", self._retrieve_context)
        graph.add_node("generate_response", self._generate_response)
        graph.add_node("validate_response", self._validate_response)
        graph.add_node("publish", self._publish_response)

        # Add edges
        graph.set_entry_point("parse_query")
        graph.add_edge("parse_query", "retrieve_context")
        graph.add_edge("retrieve_context", "generate_response")
        graph.add_edge("generate_response", "validate_response")
        graph.add_edge("validate_response", "publish")
        graph.add_edge("publish", END)

        return graph

    async def _parse_query(
        self,
        state: AnalystChatState,
    ) -> AnalystChatState:
        """Parse the analyst query to extract intent and entities."""
        query = state.get("query", "")

        # Simple entity extraction
        transaction_id = None

        # Look for transaction ID patterns
        import re
        tx_patterns = [
            r"TX-([A-Za-z0-9-]+)",
            r"transaction[:\s]+([A-Za-z0-9-]+)",
            r"txn[:\s]+([A-Za-z0-9-]+)",
        ]

        for pattern in tx_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                transaction_id = match.group(1)
                break

        state["transaction_id"] = transaction_id

        # Determine query type
        query_lower = query.lower()
        if "why" in query_lower and ("flagged" in query_lower or "blocked" in query_lower):
            state["context"]["query_type"] = "explanation"
        elif "pattern" in query_lower or "trend" in query_lower:
            state["context"]["query_type"] = "pattern_analysis"
        elif "model" in query_lower or "performance" in query_lower:
            state["context"]["query_type"] = "model_info"
        else:
            state["context"]["query_type"] = "general"

        logger.debug(
            "query_parsed",
            query_type=state["context"]["query_type"],
            transaction_id=transaction_id,
        )

        return state

    async def _retrieve_context(
        self,
        state: AnalystChatState,
    ) -> AnalystChatState:
        """Retrieve relevant context using RAG."""
        query = state.get("query", "")
        transaction_id = state.get("transaction_id")
        retrieved_context = []

        # Retrieve transaction-specific context
        if transaction_id:
            # In production, would query from database
            tx_context = await self._get_transaction_context(transaction_id)
            if tx_context:
                retrieved_context.append({
                    "type": "transaction",
                    "content": tx_context,
                })

            # Get explanation if available
            explanation_context = await self._get_explanation_context(transaction_id)
            if explanation_context:
                retrieved_context.append({
                    "type": "explanation",
                    "content": explanation_context,
                })

        # Vector search for relevant documents
        if self.vector_store and settings.agent.enable_rag:
            try:
                docs = await self._vector_search(query)
                for doc in docs[:3]:  # Top 3 documents
                    retrieved_context.append({
                        "type": "document",
                        "content": doc,
                    })
            except Exception as e:
                logger.warning("vector_search_failed", error=str(e))

        state["retrieved_context"] = retrieved_context
        state["sources"] = [ctx["type"] for ctx in retrieved_context]

        logger.debug(
            "context_retrieved",
            num_contexts=len(retrieved_context),
        )

        return state

    async def _get_transaction_context(
        self,
        transaction_id: str,
    ) -> dict[str, Any] | None:
        """Get transaction context from database."""
        # Mock implementation - would query database in production
        return {
            "transaction_id": transaction_id,
            "risk_score": 0.85,
            "decision": "step_up",
            "amount": 1500.00,
            "channel": "online",
            "merchant_category": "electronics",
            "assessed_at": "2025-01-15T10:30:00Z",
        }

    async def _get_explanation_context(
        self,
        transaction_id: str,
    ) -> dict[str, Any] | None:
        """Get explanation context for a transaction."""
        # Mock implementation
        return {
            "top_factors": [
                {"feature": "amount_ratio_7d", "impact": 0.35},
                {"feature": "velocity_last_hour", "impact": 0.25},
                {"feature": "is_international", "impact": 0.15},
            ],
            "narrative": "Transaction amount significantly exceeds typical spending pattern.",
        }

    async def _vector_search(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[str]:
        """Search vector store for relevant documents."""
        if not self.vector_store:
            return []

        # Would use actual vector search in production
        return []

    async def _generate_response(
        self,
        state: AnalystChatState,
    ) -> AnalystChatState:
        """Generate response using LLM."""
        query = state.get("query", "")
        context = state.get("retrieved_context", [])
        chat_history = state.get("chat_history", [])

        # Build context string
        context_str = self._format_context(context)

        if self._llm is None:
            # Fallback response without LLM
            state["response"] = self._generate_fallback_response(state)
            state["confidence"] = 0.5
            return state

        # Build messages
        messages = [
            SystemMessage(content=ANALYST_SYSTEM_PROMPT),
        ]

        # Add chat history
        for msg in chat_history[-5:]:  # Last 5 messages
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))

        # Add current query with context
        user_message = f"""Query: {query}

Relevant Context:
{context_str}

Please provide a helpful response based on the available information."""

        messages.append(HumanMessage(content=user_message))

        try:
            response = await self._llm.ainvoke(messages)
            state["response"] = response.content
            state["confidence"] = 0.9
        except Exception as e:
            logger.error("llm_generation_failed", error=str(e))
            state["response"] = self._generate_fallback_response(state)
            state["confidence"] = 0.5

        return state

    def _format_context(self, context: list[dict[str, Any]]) -> str:
        """Format retrieved context for the prompt."""
        if not context:
            return "No specific context available."

        parts = []
        for ctx in context:
            ctx_type = ctx.get("type", "unknown")
            content = ctx.get("content", {})

            if ctx_type == "transaction":
                parts.append(f"""
Transaction Details:
- ID: {content.get('transaction_id')}
- Risk Score: {content.get('risk_score', 'N/A'):.1%}
- Decision: {content.get('decision', 'N/A')}
- Amount: ${content.get('amount', 0):.2f}
- Channel: {content.get('channel', 'N/A')}
""")
            elif ctx_type == "explanation":
                factors = content.get("top_factors", [])
                factors_str = "\n".join([
                    f"  - {f['feature']}: {f['impact']:.1%} impact"
                    for f in factors
                ])
                parts.append(f"""
Explanation:
{content.get('narrative', 'No narrative available.')}

Top Risk Factors:
{factors_str}
""")

        return "\n".join(parts)

    def _generate_fallback_response(self, state: AnalystChatState) -> str:
        """Generate a fallback response without LLM."""
        context = state.get("retrieved_context", [])
        transaction_id = state.get("transaction_id")

        if transaction_id and context:
            # Find transaction context
            tx_ctx = next(
                (c["content"] for c in context if c["type"] == "transaction"),
                None,
            )
            exp_ctx = next(
                (c["content"] for c in context if c["type"] == "explanation"),
                None,
            )

            if tx_ctx:
                response = f"""
Transaction {transaction_id}:

Risk Assessment:
- Risk Score: {tx_ctx.get('risk_score', 0):.1%}
- Decision: {tx_ctx.get('decision', 'unknown').upper()}
- Amount: ${tx_ctx.get('amount', 0):.2f}
- Channel: {tx_ctx.get('channel', 'unknown')}
"""
                if exp_ctx:
                    response += f"""
Contributing Factors:
{exp_ctx.get('narrative', 'No explanation available.')}
"""
                return response.strip()

        return "I'm sorry, I couldn't find the requested information. Please try rephrasing your query or provide more specific details."

    async def _validate_response(
        self,
        state: AnalystChatState,
    ) -> AnalystChatState:
        """Validate response for PII and compliance."""
        response = state.get("response", "")

        # Check for potential PII leakage
        pii_patterns = [
            r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b",  # Card numbers
            r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b",  # SSN
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
        ]

        import re
        for pattern in pii_patterns:
            if re.search(pattern, response):
                logger.warning("potential_pii_in_response")
                response = re.sub(pattern, "[REDACTED]", response)

        state["response"] = response

        return state

    async def _publish_response(
        self,
        state: AnalystChatState,
    ) -> AnalystChatState:
        """Publish response event and update state."""
        query_id = uuid4()

        # Publish response event
        event = AnalystResponseEvent(
            source=self.name,
            query_id=query_id,
            response_text=state.get("response", "")[:500],  # Truncate
            sources=state.get("sources", []),
            confidence=state.get("confidence", 0.0),
        )

        await self.publish_event(event)

        # Log for audit
        from paycrypt.core.models import AuditLogEntry
        
        entry = AuditLogEntry(
            event_type="analyst_query",
            institution_id=settings.institution_id,
            actor_type="agent",
            actor_id=self.name,
            action="respond_to_query",
            resource_type="chat_response",
            resource_id=str(query_id),
            metadata={
                "query_type": state["context"].get("query_type"),
                "transaction_id": state.get("transaction_id"),
                "num_sources": len(state.get("sources", [])),
                "confidence": state.get("confidence"),
            },
        )

        await self.audit_logger.log(entry)

        state["status"] = "completed"
        state["result"] = {
            "response": state.get("response"),
            "sources": state.get("sources"),
            "confidence": state.get("confidence"),
            "transaction_id": state.get("transaction_id"),
        }

        return state

    async def process(
        self,
        query: str,
        chat_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """
        Process an analyst query.

        Args:
            query: The analyst's question.
            chat_history: Previous conversation history.

        Returns:
            Response with sources and confidence.
        """
        initial_state = AnalystChatState(
            **self._create_initial_state(),
            query=query,
            transaction_id=None,
            chat_history=chat_history or [],
            retrieved_context=[],
            response=None,
            sources=[],
            confidence=0.0,
        )

        final_state = await self._run_graph(initial_state)
        return final_state.get("result", {})

    async def explain_transaction(
        self,
        transaction_id: str,
    ) -> str:
        """
        Quick method to explain a specific transaction.

        Args:
            transaction_id: Transaction to explain.

        Returns:
            Explanation text.
        """
        result = await self.process(
            f"Why was transaction {transaction_id} flagged?"
        )
        return result.get("response", "Unable to explain transaction.")
