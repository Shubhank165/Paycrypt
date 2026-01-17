"""
Event Bus

Central event bus for inter-component communication.
Supports Redis Streams and in-memory backends.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Awaitable, Callable, Optional

from src.core.config import get_settings
from src.core.logging import get_logger

logger = get_logger(__name__)


class EventPriority(Enum):
    """Event priority levels."""
    
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Event:
    """Represents an event in the system."""
    
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    source: str = ""
    priority: EventPriority = EventPriority.NORMAL
    correlation_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "payload": self.payload,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
            "priority": self.priority.value,
            "correlation_id": self.correlation_id,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Event":
        """Create from dictionary."""
        return cls(
            event_id=data.get("event_id", str(uuid.uuid4())),
            event_type=data["event_type"],
            payload=data.get("payload", {}),
            timestamp=datetime.fromisoformat(data["timestamp"]) if "timestamp" in data else datetime.utcnow(),
            source=data.get("source", ""),
            priority=EventPriority(data.get("priority", "normal")),
            correlation_id=data.get("correlation_id"),
            metadata=data.get("metadata", {}),
        )


EventHandler = Callable[[Event], Awaitable[None]]


class EventBusBackend(ABC):
    """Abstract backend for event bus."""
    
    @abstractmethod
    async def connect(self) -> None:
        """Connect to the backend."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the backend."""
        pass
    
    @abstractmethod
    async def publish(self, stream: str, event: Event) -> None:
        """Publish an event to a stream."""
        pass
    
    @abstractmethod
    async def subscribe(
        self,
        stream: str,
        handler: EventHandler,
        group: Optional[str] = None,
    ) -> None:
        """Subscribe to a stream."""
        pass
    
    @abstractmethod
    async def unsubscribe(self, stream: str) -> None:
        """Unsubscribe from a stream."""
        pass


class InMemoryBackend(EventBusBackend):
    """In-memory event bus backend for development/testing."""
    
    def __init__(self) -> None:
        """Initialize in-memory backend."""
        self._handlers: dict[str, list[EventHandler]] = {}
        self._running = False
        self._queue: asyncio.Queue[tuple[str, Event]] = asyncio.Queue()
        self._consumer_task: Optional[asyncio.Task] = None
    
    async def connect(self) -> None:
        """Start the event processor."""
        self._running = True
        self._consumer_task = asyncio.create_task(self._process_events())
        logger.info("In-memory event bus connected")
    
    async def disconnect(self) -> None:
        """Stop the event processor."""
        self._running = False
        if self._consumer_task:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass
        logger.info("In-memory event bus disconnected")
    
    async def publish(self, stream: str, event: Event) -> None:
        """Publish an event."""
        await self._queue.put((stream, event))
    
    async def subscribe(
        self,
        stream: str,
        handler: EventHandler,
        group: Optional[str] = None,
    ) -> None:
        """Subscribe to a stream."""
        if stream not in self._handlers:
            self._handlers[stream] = []
        self._handlers[stream].append(handler)
    
    async def unsubscribe(self, stream: str) -> None:
        """Unsubscribe from a stream."""
        self._handlers.pop(stream, None)
    
    async def _process_events(self) -> None:
        """Process events from the queue."""
        while self._running:
            try:
                stream, event = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=1.0,
                )
                
                handlers = self._handlers.get(stream, [])
                for handler in handlers:
                    try:
                        await handler(event)
                    except Exception as e:
                        logger.error(
                            "Handler error",
                            stream=stream,
                            event_id=event.event_id,
                            error=str(e),
                        )
                        
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break


class RedisBackend(EventBusBackend):
    """Redis Streams backend for production."""
    
    def __init__(
        self,
        url: str = "redis://localhost:6379",
        consumer_name: Optional[str] = None,
    ) -> None:
        """
        Initialize Redis backend.
        
        Args:
            url: Redis connection URL.
            consumer_name: Name for this consumer instance.
        """
        self.url = url
        self.consumer_name = consumer_name or f"consumer-{uuid.uuid4().hex[:8]}"
        self._redis: Optional[Any] = None
        self._handlers: dict[str, list[EventHandler]] = {}
        self._consumer_tasks: dict[str, asyncio.Task] = {}
        self._running = False
    
    async def connect(self) -> None:
        """Connect to Redis."""
        try:
            import redis.asyncio as aioredis
            
            self._redis = await aioredis.from_url(
                self.url,
                encoding="utf-8",
                decode_responses=True,
            )
            self._running = True
            logger.info("Redis event bus connected", url=self.url)
        except ImportError:
            logger.warning("redis-py not installed, falling back to in-memory")
            raise
    
    async def disconnect(self) -> None:
        """Disconnect from Redis."""
        self._running = False
        
        # Cancel all consumer tasks
        for task in self._consumer_tasks.values():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        
        if self._redis:
            await self._redis.close()
        
        logger.info("Redis event bus disconnected")
    
    async def publish(self, stream: str, event: Event) -> None:
        """Publish an event to Redis Stream."""
        if not self._redis:
            raise RuntimeError("Not connected to Redis")
        
        await self._redis.xadd(
            stream,
            {"data": json.dumps(event.to_dict())},
        )
    
    async def subscribe(
        self,
        stream: str,
        handler: EventHandler,
        group: Optional[str] = None,
    ) -> None:
        """Subscribe to a Redis Stream."""
        if stream not in self._handlers:
            self._handlers[stream] = []
        self._handlers[stream].append(handler)
        
        # Create consumer group if specified
        if group:
            try:
                await self._redis.xgroup_create(
                    stream,
                    group,
                    id="0",
                    mkstream=True,
                )
            except Exception:
                pass  # Group may already exist
        
        # Start consumer task if not already running
        if stream not in self._consumer_tasks:
            self._consumer_tasks[stream] = asyncio.create_task(
                self._consume_stream(stream, group)
            )
    
    async def unsubscribe(self, stream: str) -> None:
        """Unsubscribe from a stream."""
        self._handlers.pop(stream, None)
        
        if stream in self._consumer_tasks:
            self._consumer_tasks[stream].cancel()
            del self._consumer_tasks[stream]
    
    async def _consume_stream(
        self,
        stream: str,
        group: Optional[str] = None,
    ) -> None:
        """Consume events from a Redis Stream."""
        last_id = "$"  # Start from newest
        
        while self._running:
            try:
                if group:
                    # Consumer group read
                    messages = await self._redis.xreadgroup(
                        group,
                        self.consumer_name,
                        {stream: ">"},
                        count=10,
                        block=1000,
                    )
                else:
                    # Simple read
                    messages = await self._redis.xread(
                        {stream: last_id},
                        count=10,
                        block=1000,
                    )
                
                if not messages:
                    continue
                
                for _, entries in messages:
                    for msg_id, data in entries:
                        last_id = msg_id
                        
                        try:
                            event_data = json.loads(data["data"])
                            event = Event.from_dict(event_data)
                            
                            handlers = self._handlers.get(stream, [])
                            for handler in handlers:
                                try:
                                    await handler(event)
                                except Exception as e:
                                    logger.error(
                                        "Handler error",
                                        stream=stream,
                                        event_id=event.event_id,
                                        error=str(e),
                                    )
                            
                            # Acknowledge if using consumer group
                            if group:
                                await self._redis.xack(stream, group, msg_id)
                                
                        except Exception as e:
                            logger.error(
                                "Failed to process message",
                                msg_id=msg_id,
                                error=str(e),
                            )
                            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Stream consumer error", stream=stream, error=str(e))
                await asyncio.sleep(1)


class EventBus:
    """
    Central event bus for the application.
    
    Provides publish/subscribe functionality with
    support for multiple backends.
    """
    
    def __init__(self, backend: Optional[EventBusBackend] = None) -> None:
        """
        Initialize the event bus.
        
        Args:
            backend: Event bus backend. Defaults to in-memory.
        """
        self.backend = backend or InMemoryBackend()
        self._connected = False
    
    async def connect(self) -> None:
        """Connect to the event bus."""
        await self.backend.connect()
        self._connected = True
    
    async def disconnect(self) -> None:
        """Disconnect from the event bus."""
        await self.backend.disconnect()
        self._connected = False
    
    async def publish(
        self,
        event_type: str,
        payload: dict[str, Any],
        source: str = "",
        priority: EventPriority = EventPriority.NORMAL,
        correlation_id: Optional[str] = None,
    ) -> str:
        """
        Publish an event.
        
        Args:
            event_type: Type of event.
            payload: Event payload.
            source: Source component.
            priority: Event priority.
            correlation_id: Correlation ID for tracing.
            
        Returns:
            Event ID.
        """
        event = Event(
            event_type=event_type,
            payload=payload,
            source=source,
            priority=priority,
            correlation_id=correlation_id,
        )
        
        await self.backend.publish(event_type, event)
        
        logger.debug(
            "Event published",
            event_id=event.event_id,
            event_type=event_type,
        )
        
        return event.event_id
    
    async def subscribe(
        self,
        event_type: str,
        handler: EventHandler,
        group: Optional[str] = None,
    ) -> None:
        """
        Subscribe to an event type.
        
        Args:
            event_type: Type of event to subscribe to.
            handler: Handler function.
            group: Optional consumer group name.
        """
        await self.backend.subscribe(event_type, handler, group)
        
        logger.debug("Subscribed to event", event_type=event_type)
    
    async def unsubscribe(self, event_type: str) -> None:
        """Unsubscribe from an event type."""
        await self.backend.unsubscribe(event_type)
    
    @property
    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected


async def create_event_bus() -> EventBus:
    """
    Create and configure an event bus.
    
    Returns:
        Configured EventBus instance.
    """
    settings = get_settings()
    
    backend: EventBusBackend
    
    if settings.redis_url:
        try:
            backend = RedisBackend(url=settings.redis_url)
        except ImportError:
            logger.warning("Redis not available, using in-memory backend")
            backend = InMemoryBackend()
    else:
        backend = InMemoryBackend()
    
    bus = EventBus(backend=backend)
    await bus.connect()
    
    return bus
