"""
Base Agent Framework.

Provides the foundation for all PayCrypt agents using LangGraph
for state machine-based orchestration.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Callable, TypedDict
from uuid import UUID, uuid4

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from paycrypt.core.config import settings
from paycrypt.core.interfaces import IEventBus
from paycrypt.core.logging import get_logger
from paycrypt.core.events import BaseEvent

logger = get_logger(__name__)


class AgentState(TypedDict, total=False):
    """Base state for all agents."""

    agent_id: str
    agent_name: str
    iteration: int
    max_iterations: int
    started_at: str
    last_updated: str
    status: str  # "running", "completed", "failed", "waiting"
    error: str | None
    context: dict[str, Any]
    messages: list[dict[str, Any]]
    result: Any


class BaseAgent(ABC):
    """
    Base class for all PayCrypt agents.

    Provides common functionality for:
    - State management
    - Event bus integration
    - Logging and monitoring
    - Error handling
    """

    def __init__(
        self,
        name: str,
        event_bus: IEventBus,
        max_iterations: int | None = None,
    ) -> None:
        """
        Initialize base agent.

        Args:
            name: Agent name for identification.
            event_bus: Event bus for inter-agent communication.
            max_iterations: Maximum iterations before timeout.
        """
        self.name = name
        self.agent_id = str(uuid4())
        self.event_bus = event_bus
        self.max_iterations = max_iterations or settings.agent.max_iterations

        # Build the agent graph
        self._graph = self._build_graph()
        self._checkpointer = MemorySaver()
        self._compiled = self._graph.compile(checkpointer=self._checkpointer)

        logger.info(
            "agent_initialized",
            agent_name=name,
            agent_id=self.agent_id,
        )

    @abstractmethod
    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph state machine for this agent.

        Returns:
            Configured StateGraph instance.
        """
        pass

    @abstractmethod
    async def process(self, input_data: Any) -> Any:
        """
        Process input data through the agent.

        Args:
            input_data: Input to process.

        Returns:
            Processing result.
        """
        pass

    def _create_initial_state(self, context: dict[str, Any] | None = None) -> AgentState:
        """Create initial agent state."""
        return AgentState(
            agent_id=self.agent_id,
            agent_name=self.name,
            iteration=0,
            max_iterations=self.max_iterations,
            started_at=datetime.utcnow().isoformat(),
            last_updated=datetime.utcnow().isoformat(),
            status="running",
            error=None,
            context=context or {},
            messages=[],
            result=None,
        )

    async def _run_graph(
        self,
        initial_state: AgentState,
        config: dict[str, Any] | None = None,
    ) -> AgentState:
        """
        Run the agent graph.

        Args:
            initial_state: Starting state.
            config: Optional configuration.

        Returns:
            Final state after execution.
        """
        thread_id = str(uuid4())
        run_config = {
            "configurable": {"thread_id": thread_id},
            **(config or {}),
        }

        try:
            result = await self._compiled.ainvoke(initial_state, run_config)
            return result
        except Exception as e:
            logger.error(
                "agent_execution_failed",
                agent_name=self.name,
                error=str(e),
            )
            initial_state["status"] = "failed"
            initial_state["error"] = str(e)
            return initial_state

    async def publish_event(self, event: BaseEvent) -> None:
        """Publish an event to the event bus."""
        event.source = self.name
        await self.event_bus.publish(event.event_type, event)

    def _check_iteration_limit(self, state: AgentState) -> bool:
        """Check if iteration limit has been reached."""
        return state["iteration"] >= state["max_iterations"]

    def _increment_iteration(self, state: AgentState) -> AgentState:
        """Increment iteration counter."""
        state["iteration"] += 1
        state["last_updated"] = datetime.utcnow().isoformat()
        return state


class ConditionalEdge:
    """Helper for creating conditional edges in LangGraph."""

    def __init__(
        self,
        condition: Callable[[AgentState], str],
        edges: dict[str, str],
    ) -> None:
        """
        Initialize conditional edge.

        Args:
            condition: Function returning edge name based on state.
            edges: Mapping of edge names to target nodes.
        """
        self.condition = condition
        self.edges = edges

    def __call__(self, state: AgentState) -> str:
        """Evaluate condition and return target node."""
        return self.condition(state)


class AgentRegistry:
    """
    Registry for managing agent instances.

    Enables discovery and communication between agents.
    """

    _instance: "AgentRegistry | None" = None
    _agents: dict[str, BaseAgent] = {}

    def __new__(cls) -> "AgentRegistry":
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def register(self, agent: BaseAgent) -> None:
        """Register an agent."""
        self._agents[agent.name] = agent
        logger.info("agent_registered", agent_name=agent.name)

    def get(self, name: str) -> BaseAgent | None:
        """Get an agent by name."""
        return self._agents.get(name)

    def list_agents(self) -> list[str]:
        """List all registered agent names."""
        return list(self._agents.keys())

    def unregister(self, name: str) -> None:
        """Unregister an agent."""
        if name in self._agents:
            del self._agents[name]
            logger.info("agent_unregistered", agent_name=name)


# Global registry instance
agent_registry = AgentRegistry()
