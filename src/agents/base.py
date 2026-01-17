"""
Base Agent Classes and Types

Foundation for all autonomous agents in the PayCrypt platform.
Provides common interfaces, state management, and messaging.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional, TypedDict
from uuid import uuid4

from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import EventType

logger = get_logger(__name__)


class AgentStatus(str, Enum):
    """Agent operational status."""
    
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    ERROR = "error"


@dataclass
class AgentMessage:
    """
    Message passed between agents via the event bus.
    """
    
    message_id: str = field(default_factory=lambda: str(uuid4()))
    source_agent: str = ""
    target_agent: Optional[str] = None  # None = broadcast
    event_type: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    correlation_id: Optional[str] = None  # For tracking related messages
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "message_id": self.message_id,
            "source_agent": self.source_agent,
            "target_agent": self.target_agent,
            "event_type": self.event_type,
            "payload": self.payload,
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentMessage":
        """Create from dictionary."""
        return cls(
            message_id=data.get("message_id", str(uuid4())),
            source_agent=data.get("source_agent", ""),
            target_agent=data.get("target_agent"),
            event_type=data.get("event_type", ""),
            payload=data.get("payload", {}),
            timestamp=datetime.fromisoformat(data["timestamp"]) if "timestamp" in data else datetime.utcnow(),
            correlation_id=data.get("correlation_id"),
        )


class AgentState(TypedDict, total=False):
    """
    Shared state for LangGraph agent execution.
    
    This state is passed through the agent graph
    and can be modified by each node.
    """
    
    # Current message being processed
    current_message: dict[str, Any]
    
    # Agent-specific data
    agent_data: dict[str, Any]
    
    # Processing results
    results: list[dict[str, Any]]
    
    # Error information
    error: Optional[str]
    
    # Control flow
    next_action: str
    should_continue: bool
    
    # Metadata
    transaction_id: Optional[str]
    correlation_id: Optional[str]
    start_time: str
    
    # Inter-agent communication
    messages_to_send: list[dict[str, Any]]


class BaseAgent(ABC):
    """
    Abstract base class for all PayCrypt agents.
    
    Agents are autonomous components that:
    - Subscribe to specific events
    - Process data independently
    - Communicate via the event bus
    - Can be independently deployed
    """
    
    def __init__(
        self,
        agent_id: Optional[str] = None,
        event_bus: Optional[Any] = None,
    ) -> None:
        """
        Initialize the agent.
        
        Args:
            agent_id: Unique identifier for this agent instance.
            event_bus: Event bus for inter-agent communication.
        """
        self.agent_id = agent_id or f"{self.name}_{uuid4().hex[:8]}"
        self.event_bus = event_bus
        self.status = AgentStatus.IDLE
        
        self._handlers: dict[str, Callable] = {}
        self._setup_handlers()
        
        logger.info(
            "Agent initialized",
            agent_id=self.agent_id,
            agent_type=self.name,
        )
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the agent type name."""
        pass
    
    @property
    @abstractmethod
    def subscribed_events(self) -> list[str]:
        """Return list of event types this agent subscribes to."""
        pass
    
    @abstractmethod
    def _setup_handlers(self) -> None:
        """Set up event handlers for subscribed events."""
        pass
    
    @abstractmethod
    async def process(self, state: AgentState) -> AgentState:
        """
        Main processing logic for the agent.
        
        This is called by the LangGraph workflow.
        
        Args:
            state: Current agent state.
            
        Returns:
            Updated agent state.
        """
        pass
    
    async def handle_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """
        Handle an incoming message.
        
        Args:
            message: The message to handle.
            
        Returns:
            Optional response message.
        """
        handler = self._handlers.get(message.event_type)
        
        if handler is None:
            logger.warning(
                "No handler for event type",
                agent_id=self.agent_id,
                event_type=message.event_type,
            )
            return None
        
        try:
            self.status = AgentStatus.RUNNING
            result = await handler(message)
            self.status = AgentStatus.IDLE
            return result
        except Exception as e:
            logger.error(
                "Error handling message",
                agent_id=self.agent_id,
                event_type=message.event_type,
                error=str(e),
            )
            self.status = AgentStatus.ERROR
            raise
    
    async def send_message(
        self,
        event_type: str,
        payload: dict[str, Any],
        target_agent: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> None:
        """
        Send a message via the event bus.
        
        Args:
            event_type: Type of event.
            payload: Message payload.
            target_agent: Optional specific target.
            correlation_id: Optional correlation ID.
        """
        message = AgentMessage(
            source_agent=self.agent_id,
            target_agent=target_agent,
            event_type=event_type,
            payload=payload,
            correlation_id=correlation_id,
        )
        
        if self.event_bus is not None:
            await self.event_bus.publish(event_type, message.to_dict())
        
        logger.debug(
            "Message sent",
            agent_id=self.agent_id,
            event_type=event_type,
            target=target_agent,
        )
    
    async def start(self) -> None:
        """Start the agent and begin processing events."""
        self.status = AgentStatus.RUNNING
        
        if self.event_bus is not None:
            for event_type in self.subscribed_events:
                await self.event_bus.subscribe(
                    [event_type],
                    self._message_callback,
                )
        
        logger.info("Agent started", agent_id=self.agent_id)
    
    async def stop(self) -> None:
        """Stop the agent gracefully."""
        self.status = AgentStatus.IDLE
        
        if self.event_bus is not None:
            await self.event_bus.unsubscribe(self.subscribed_events)
        
        logger.info("Agent stopped", agent_id=self.agent_id)
    
    async def _message_callback(self, data: dict[str, Any]) -> None:
        """Internal callback for event bus messages."""
        message = AgentMessage.from_dict(data)
        await self.handle_message(message)
    
    def create_initial_state(
        self,
        message: Optional[AgentMessage] = None,
        **kwargs: Any,
    ) -> AgentState:
        """
        Create initial state for agent processing.
        
        Args:
            message: Optional initial message.
            **kwargs: Additional state values.
            
        Returns:
            Initial agent state.
        """
        state: AgentState = {
            "current_message": message.to_dict() if message else {},
            "agent_data": {},
            "results": [],
            "error": None,
            "next_action": "start",
            "should_continue": True,
            "transaction_id": None,
            "correlation_id": message.correlation_id if message else None,
            "start_time": datetime.utcnow().isoformat(),
            "messages_to_send": [],
        }
        state.update(kwargs)
        return state


class AgentTool:
    """
    A tool that agents can use to perform actions.
    
    Tools encapsulate specific capabilities like:
    - Calling ML models
    - Querying databases
    - Generating explanations
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        func: Callable[..., Any],
    ) -> None:
        """
        Initialize the tool.
        
        Args:
            name: Tool name.
            description: Tool description for the agent.
            func: The function to execute.
        """
        self.name = name
        self.description = description
        self.func = func
    
    async def execute(self, **kwargs: Any) -> Any:
        """Execute the tool with given arguments."""
        import asyncio
        
        if asyncio.iscoroutinefunction(self.func):
            return await self.func(**kwargs)
        return self.func(**kwargs)


def create_agent_graph(agent: BaseAgent) -> Any:
    """
    Create a LangGraph workflow for an agent.
    
    This function builds the graph structure for
    the agent's processing pipeline.
    
    Args:
        agent: The agent to create a graph for.
        
    Returns:
        LangGraph compiled graph.
    """
    try:
        from langgraph.graph import StateGraph, END
    except ImportError:
        logger.warning("LangGraph not installed, returning mock graph")
        return None
    
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add the main processing node
    async def process_node(state: AgentState) -> AgentState:
        return await agent.process(state)
    
    workflow.add_node("process", process_node)
    
    # Add conditional routing
    def should_continue(state: AgentState) -> str:
        if state.get("error"):
            return END
        if not state.get("should_continue", True):
            return END
        return state.get("next_action", END)
    
    workflow.add_conditional_edges("process", should_continue)
    
    # Set entry point
    workflow.set_entry_point("process")
    
    return workflow.compile()
