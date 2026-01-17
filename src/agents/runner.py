"""
Agent Runner

Orchestrates multiple agents and manages their lifecycle.
Provides a unified interface for running the agentic AI layer.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

from src.agents.base import AgentMessage, AgentState, BaseAgent
from src.agents.fraud_detection import FraudDetectionAgent
from src.agents.model_adaptation import ModelAdaptationAgent
from src.agents.fraud_evolution import FraudEvolutionAgent
from src.agents.explainability import ExplainabilityAgent
from src.agents.analyst_chat import AnalystChatAgent
from src.core.config import get_settings
from src.core.logging import get_logger
from src.pipeline.event_bus import EventBus

logger = get_logger(__name__)


class AgentRunner:
    """
    Orchestrates and manages multiple agents.
    
    Provides lifecycle management, message routing,
    and monitoring for the agentic AI layer.
    """
    
    def __init__(
        self,
        event_bus: Optional[EventBus] = None,
        model: Optional[Any] = None,
        encoder: Optional[Any] = None,
        fraud_gan: Optional[Any] = None,
        llm: Optional[Any] = None,
    ) -> None:
        """
        Initialize the agent runner.
        
        Args:
            event_bus: Event bus for agent communication.
            model: Fraud detection model.
            encoder: Feature encoder.
            fraud_gan: Fraud generation GAN.
            llm: Language model for chat.
        """
        self.event_bus = event_bus
        self.model = model
        self.encoder = encoder
        self.fraud_gan = fraud_gan
        self.llm = llm
        
        self.agents: dict[str, BaseAgent] = {}
        self._running = False
        
        logger.info("Agent runner initialized")
    
    def register_agent(self, agent: BaseAgent) -> None:
        """
        Register an agent with the runner.
        
        Args:
            agent: The agent to register.
        """
        self.agents[agent.agent_id] = agent
        logger.info("Agent registered", agent_id=agent.agent_id, type=agent.name)
    
    def create_default_agents(self) -> None:
        """Create and register the default set of agents."""
        # Fraud Detection Agent
        detection_agent = FraudDetectionAgent(
            event_bus=self.event_bus,
            model=self.model,
            encoder=self.encoder,
        )
        self.register_agent(detection_agent)
        
        # Model Adaptation Agent
        adaptation_agent = ModelAdaptationAgent(
            event_bus=self.event_bus,
        )
        self.register_agent(adaptation_agent)
        
        # Fraud Evolution Agent
        evolution_agent = FraudEvolutionAgent(
            event_bus=self.event_bus,
            fraud_gan=self.fraud_gan,
            detection_model=self.model,
        )
        self.register_agent(evolution_agent)
        
        # Explainability Agent
        explainability_agent = ExplainabilityAgent(
            event_bus=self.event_bus,
            model=self.model,
            encoder=self.encoder,
        )
        self.register_agent(explainability_agent)
        
        # Analyst Chat Agent
        chat_agent = AnalystChatAgent(
            event_bus=self.event_bus,
            llm=self.llm,
        )
        self.register_agent(chat_agent)
        
        logger.info(
            "Default agents created",
            count=len(self.agents),
        )
    
    async def start(self) -> None:
        """Start all registered agents."""
        if self._running:
            logger.warning("Agent runner already running")
            return
        
        self._running = True
        
        # Start all agents
        start_tasks = [agent.start() for agent in self.agents.values()]
        await asyncio.gather(*start_tasks)
        
        logger.info(
            "All agents started",
            count=len(self.agents),
        )
    
    async def stop(self) -> None:
        """Stop all registered agents."""
        if not self._running:
            return
        
        self._running = False
        
        # Stop all agents
        stop_tasks = [agent.stop() for agent in self.agents.values()]
        await asyncio.gather(*stop_tasks)
        
        logger.info("All agents stopped")
    
    async def send_message(
        self,
        event_type: str,
        payload: dict[str, Any],
        target_agent: Optional[str] = None,
    ) -> Optional[AgentMessage]:
        """
        Send a message to agents.
        
        Args:
            event_type: Type of event.
            payload: Message payload.
            target_agent: Optional specific target.
            
        Returns:
            Response from the first responding agent.
        """
        message = AgentMessage(
            source_agent="runner",
            target_agent=target_agent,
            event_type=event_type,
            payload=payload,
        )
        
        if target_agent and target_agent in self.agents:
            # Direct message to specific agent
            return await self.agents[target_agent].handle_message(message)
        
        # Broadcast to all agents that handle this event type
        responses = []
        for agent in self.agents.values():
            if event_type in agent.subscribed_events:
                response = await agent.handle_message(message)
                if response:
                    responses.append(response)
        
        return responses[0] if responses else None
    
    def get_agent(self, agent_id: str) -> Optional[BaseAgent]:
        """Get an agent by ID."""
        return self.agents.get(agent_id)
    
    def get_agents_by_type(self, agent_type: str) -> list[BaseAgent]:
        """Get all agents of a specific type."""
        return [
            agent for agent in self.agents.values()
            if agent.name == agent_type
        ]
    
    def get_status(self) -> dict[str, Any]:
        """Get status of all agents."""
        return {
            "running": self._running,
            "agent_count": len(self.agents),
            "agents": {
                agent_id: {
                    "type": agent.name,
                    "status": agent.status.value,
                }
                for agent_id, agent in self.agents.items()
            },
        }
    
    def get_metrics(self) -> dict[str, Any]:
        """Get metrics from all agents."""
        metrics = {}
        
        for agent_id, agent in self.agents.items():
            if hasattr(agent, "get_metrics"):
                metrics[agent_id] = agent.get_metrics()
        
        return metrics


async def run_agents_standalone(
    event_bus: Optional[EventBus] = None,
) -> None:
    """
    Run agents as a standalone process.
    
    Args:
        event_bus: Optional event bus.
    """
    from src.pipeline.event_bus import create_event_bus
    
    settings = get_settings()
    
    # Create event bus if not provided
    if event_bus is None:
        event_bus = await create_event_bus()
    
    # Create runner
    runner = AgentRunner(event_bus=event_bus)
    runner.create_default_agents()
    
    try:
        await runner.start()
        
        # Run until interrupted
        while True:
            await asyncio.sleep(1)
            
    except KeyboardInterrupt:
        logger.info("Shutting down agents")
    finally:
        await runner.stop()


def main() -> None:
    """Main entry point for running agents."""
    asyncio.run(run_agents_standalone())


if __name__ == "__main__":
    main()
