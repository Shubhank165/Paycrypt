"""
Analyst Chat Agent

Conversational interface that:
- Answers "why was this transaction flagged?"
- Uses RAG over explanations and policies
- Provides investigative insights
- Supports natural language queries
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from src.agents.base import (
    AgentMessage,
    AgentState,
    AgentTool,
    BaseAgent,
)
from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import EventType

logger = get_logger(__name__)


# System prompt for the chat agent
SYSTEM_PROMPT = """You are a fraud investigation assistant for a financial institution.
You help analysts understand fraud detections, explain risk scores, and provide investigative insights.

You have access to:
1. Transaction risk scores and explanations
2. Historical fraud patterns
3. Policy documentation
4. Model performance metrics

When answering questions:
- Be concise and factual
- Reference specific data when available
- Never reveal raw PII
- Focus on actionable insights
- Cite compliance requirements when relevant

Always maintain professional communication suitable for financial services."""


class AnalystChatAgent(BaseAgent):
    """
    Conversational agent for fraud investigation.
    
    Provides a natural language interface for analysts
    to investigate flagged transactions.
    """
    
    @property
    def name(self) -> str:
        return "AnalystChatAgent"
    
    @property
    def subscribed_events(self) -> list[str]:
        return [
            "chat.query",
            EventType.EXPLANATION_GENERATED.value,
        ]
    
    def __init__(
        self,
        agent_id: Optional[str] = None,
        event_bus: Optional[Any] = None,
        llm: Optional[Any] = None,
        explanation_store: Optional[Any] = None,
        policy_store: Optional[Any] = None,
    ) -> None:
        """
        Initialize the analyst chat agent.
        
        Args:
            agent_id: Unique agent identifier.
            event_bus: Event bus for communication.
            llm: Language model for response generation.
            explanation_store: Store for retrieving explanations.
            policy_store: Store for policy documents (RAG).
        """
        super().__init__(agent_id, event_bus)
        
        self.llm = llm
        self.explanation_store = explanation_store or {}
        self.policy_store = policy_store or {}
        
        settings = get_settings()
        self.llm_temperature = settings.agent.llm_temperature
        self.max_tokens = settings.agent.llm_max_tokens
        
        # Conversation history per session
        self._sessions: dict[str, list[dict[str, str]]] = {}
        
        # Quick lookup for recent explanations
        self._recent_explanations: dict[str, dict[str, Any]] = {}
        
        # Setup tools
        self._setup_tools()
    
    def _setup_handlers(self) -> None:
        """Set up event handlers."""
        self._handlers = {
            "chat.query": self._handle_chat_query,
            EventType.EXPLANATION_GENERATED.value: self._handle_explanation,
        }
    
    def _setup_tools(self) -> None:
        """Set up agent tools."""
        self.tools = {
            "lookup_explanation": AgentTool(
                name="lookup_explanation",
                description="Look up explanation for a transaction",
                func=self._lookup_explanation,
            ),
            "search_similar": AgentTool(
                name="search_similar",
                description="Search for similar transactions",
                func=self._search_similar_transactions,
            ),
            "get_policy": AgentTool(
                name="get_policy",
                description="Get relevant policy documentation",
                func=self._get_relevant_policy,
            ),
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Main processing logic.
        
        Args:
            state: Current agent state.
            
        Returns:
            Updated state with response.
        """
        try:
            message_data = state.get("current_message", {})
            payload = message_data.get("payload", {})
            
            query = payload.get("query", "")
            session_id = payload.get("session_id", "default")
            
            if not query:
                state["error"] = "No query provided"
                return state
            
            # Get or create session
            if session_id not in self._sessions:
                self._sessions[session_id] = []
            
            session = self._sessions[session_id]
            
            # Generate response
            response = await self._generate_response(query, session)
            
            # Update session history
            session.append({"role": "user", "content": query})
            session.append({"role": "assistant", "content": response})
            
            # Trim session if too long
            if len(session) > 20:
                session = session[-20:]
                self._sessions[session_id] = session
            
            state["results"].append({
                "response": response,
                "session_id": session_id,
                "timestamp": datetime.utcnow().isoformat(),
            })
            
            state["should_continue"] = False
            
        except Exception as e:
            logger.error("Error processing chat query", error=str(e))
            state["error"] = str(e)
        
        return state
    
    async def _handle_chat_query(
        self,
        message: AgentMessage,
    ) -> Optional[AgentMessage]:
        """Handle chat query events."""
        state = self.create_initial_state(message)
        state = await self.process(state)
        
        if state.get("results"):
            return AgentMessage(
                source_agent=self.agent_id,
                event_type="chat.response",
                payload=state["results"][0],
                correlation_id=message.correlation_id,
            )
        
        return None
    
    async def _handle_explanation(
        self,
        message: AgentMessage,
    ) -> None:
        """Handle incoming explanations for RAG."""
        payload = message.payload
        transaction_id = payload.get("transaction_id")
        
        if transaction_id:
            self._recent_explanations[transaction_id] = payload
            
            # Limit size
            if len(self._recent_explanations) > 1000:
                # Remove oldest
                oldest = list(self._recent_explanations.keys())[0]
                del self._recent_explanations[oldest]
    
    async def _generate_response(
        self,
        query: str,
        session: list[dict[str, str]],
    ) -> str:
        """
        Generate response to analyst query.
        
        Args:
            query: The analyst's question.
            session: Conversation history.
            
        Returns:
            Response text.
        """
        # Check if query is about a specific transaction
        transaction_id = self._extract_transaction_id(query)
        
        # Gather context
        context_parts = []
        
        if transaction_id:
            explanation = await self._lookup_explanation(transaction_id)
            if explanation:
                context_parts.append(f"Transaction {transaction_id} details:\n{explanation}")
        
        # Get relevant policy
        policy = await self._get_relevant_policy(query)
        if policy:
            context_parts.append(f"Relevant policy:\n{policy}")
        
        context = "\n\n".join(context_parts) if context_parts else "No specific context available."
        
        # Generate response
        if self.llm is not None:
            response = await self._call_llm(query, context, session)
        else:
            response = self._generate_fallback_response(query, context, transaction_id)
        
        return response
    
    def _extract_transaction_id(self, query: str) -> Optional[str]:
        """Extract transaction ID from query if present."""
        import re
        
        # Look for common transaction ID patterns
        patterns = [
            r'txn[_-]?\w+',
            r'transaction[_-]?\w+',
            r'[A-Z0-9]{8,}',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return match.group()
        
        return None
    
    async def _lookup_explanation(
        self,
        transaction_id: str,
    ) -> Optional[str]:
        """
        Look up explanation for a transaction.
        
        Args:
            transaction_id: Transaction identifier.
            
        Returns:
            Explanation text if found.
        """
        # Check recent explanations
        if transaction_id in self._recent_explanations:
            exp = self._recent_explanations[transaction_id]
            factors = exp.get("top_factors", [])
            factors_text = "\n".join(
                f"  - {f[0]}: {f[1]:.2%}" for f in factors[:5]
            )
            return f"Risk factors:\n{factors_text}"
        
        # Check explanation store
        if transaction_id in self.explanation_store:
            return str(self.explanation_store[transaction_id])
        
        return None
    
    async def _search_similar_transactions(
        self,
        transaction_id: str,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Search for similar transactions.
        
        Args:
            transaction_id: Reference transaction.
            limit: Maximum results.
            
        Returns:
            List of similar transactions.
        """
        # In production, this would search a vector database
        # For now, return empty list
        return []
    
    async def _get_relevant_policy(
        self,
        query: str,
    ) -> Optional[str]:
        """
        Get relevant policy documentation.
        
        Args:
            query: The query to match.
            
        Returns:
            Relevant policy text.
        """
        # Simple keyword matching
        keywords = {
            "gdpr": "GDPR Article 22 requires meaningful information about the logic involved in automated decision-making.",
            "pci": "PCI-DSS requires audit trails for all access to cardholder data and fraud detection systems.",
            "threshold": "Fraud thresholds: Low (<30%), Medium (30-60%), High (60-85%), Critical (>85%)",
            "false positive": "False positives should be reviewed within 24 hours and used to refine model training.",
            "block": "Transaction blocking requires immediate customer notification and appeal process.",
        }
        
        query_lower = query.lower()
        for keyword, policy in keywords.items():
            if keyword in query_lower:
                return policy
        
        return None
    
    async def _call_llm(
        self,
        query: str,
        context: str,
        session: list[dict[str, str]],
    ) -> str:
        """
        Call the language model for response generation.
        
        Args:
            query: User query.
            context: Retrieved context.
            session: Conversation history.
            
        Returns:
            LLM response.
        """
        try:
            # Build messages
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            
            # Add context
            if context:
                messages.append({
                    "role": "system",
                    "content": f"Context:\n{context}",
                })
            
            # Add conversation history
            messages.extend(session[-6:])  # Last 3 exchanges
            
            # Add current query
            messages.append({"role": "user", "content": query})
            
            # Call LLM
            response = await self.llm.agenerate(messages)
            
            return response.generations[0][0].text
            
        except Exception as e:
            logger.error("LLM call failed", error=str(e))
            return self._generate_fallback_response(query, context, None)
    
    def _generate_fallback_response(
        self,
        query: str,
        context: str,
        transaction_id: Optional[str],
    ) -> str:
        """
        Generate fallback response without LLM.
        
        Args:
            query: User query.
            context: Available context.
            transaction_id: Optional transaction ID.
            
        Returns:
            Response text.
        """
        query_lower = query.lower()
        
        if "why" in query_lower and "flagged" in query_lower:
            if transaction_id and context:
                return f"Transaction {transaction_id} was flagged based on the following factors:\n\n{context}\n\nPlease review the detailed explanation for more information."
            return "The transaction was flagged due to multiple risk indicators exceeding our thresholds. Use the transaction ID to get specific details."
        
        if "score" in query_lower:
            return "Risk scores range from 0-100%. Scores above 50% indicate elevated fraud risk and may require additional verification or manual review."
        
        if "false positive" in query_lower:
            return "To report a false positive, please update the transaction status in the review system. This feedback helps improve model accuracy."
        
        if "policy" in query_lower or "rule" in query_lower:
            return context if context else "Please specify which policy or rule you'd like information about."
        
        return f"I can help you investigate fraud detections. {context if context else 'Please provide a transaction ID or specify what you would like to know.'}"
    
    async def chat(
        self,
        query: str,
        session_id: str = "default",
    ) -> str:
        """
        Direct chat interface for API use.
        
        Args:
            query: Analyst query.
            session_id: Session identifier.
            
        Returns:
            Response text.
        """
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        
        session = self._sessions[session_id]
        response = await self._generate_response(query, session)
        
        session.append({"role": "user", "content": query})
        session.append({"role": "assistant", "content": response})
        
        return response
    
    def clear_session(self, session_id: str) -> None:
        """Clear a conversation session."""
        if session_id in self._sessions:
            del self._sessions[session_id]
    
    def get_session_history(
        self,
        session_id: str,
    ) -> list[dict[str, str]]:
        """Get conversation history for a session."""
        return self._sessions.get(session_id, [])
