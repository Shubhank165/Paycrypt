"""
Transaction Stream

Real-time transaction ingestion and streaming.
Supports Kafka, Redis Streams, and in-memory queues.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator, Callable, Optional

from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import Transaction

logger = get_logger(__name__)


@dataclass
class StreamMessage:
    """A message from the transaction stream."""
    
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    transaction: Transaction = field(default_factory=lambda: Transaction(
        transaction_id="",
        amount=0.0,
        currency="USD",
        timestamp=datetime.utcnow(),
        merchant_id="",
        customer_id="",
        payment_method="card",
    ))
    offset: Optional[str] = None
    partition: int = 0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


class StreamBackend(ABC):
    """Abstract backend for transaction streaming."""
    
    @abstractmethod
    async def connect(self) -> None:
        """Connect to the stream backend."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the stream backend."""
        pass
    
    @abstractmethod
    async def produce(self, transaction: Transaction) -> str:
        """
        Produce a transaction to the stream.
        
        Returns:
            Message ID.
        """
        pass
    
    @abstractmethod
    async def consume(self) -> AsyncIterator[StreamMessage]:
        """Consume transactions from the stream."""
        pass
    
    @abstractmethod
    async def commit(self, message_id: str) -> None:
        """Commit/acknowledge a message."""
        pass


class InMemoryStreamBackend(StreamBackend):
    """In-memory stream backend for development/testing."""
    
    def __init__(self, max_size: int = 10000) -> None:
        """Initialize in-memory backend."""
        self._queue: asyncio.Queue[StreamMessage] = asyncio.Queue(maxsize=max_size)
        self._running = False
    
    async def connect(self) -> None:
        """Connect to the stream."""
        self._running = True
        logger.info("In-memory stream connected")
    
    async def disconnect(self) -> None:
        """Disconnect from the stream."""
        self._running = False
        logger.info("In-memory stream disconnected")
    
    async def produce(self, transaction: Transaction) -> str:
        """Produce a transaction."""
        message = StreamMessage(
            transaction=transaction,
            offset=str(self._queue.qsize()),
        )
        await self._queue.put(message)
        return message.message_id
    
    async def consume(self) -> AsyncIterator[StreamMessage]:
        """Consume transactions."""
        while self._running:
            try:
                message = await asyncio.wait_for(
                    self._queue.get(),
                    timeout=1.0,
                )
                yield message
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
    
    async def commit(self, message_id: str) -> None:
        """Commit a message (no-op for in-memory)."""
        pass


class KafkaStreamBackend(StreamBackend):
    """Kafka stream backend for production."""
    
    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        topic: str = "transactions",
        group_id: str = "paycrypt-consumers",
        client_id: Optional[str] = None,
    ) -> None:
        """
        Initialize Kafka backend.
        
        Args:
            bootstrap_servers: Kafka broker addresses.
            topic: Topic name.
            group_id: Consumer group ID.
            client_id: Client identifier.
        """
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self.group_id = group_id
        self.client_id = client_id or f"paycrypt-{uuid.uuid4().hex[:8]}"
        
        self._producer: Optional[Any] = None
        self._consumer: Optional[Any] = None
        self._running = False
    
    async def connect(self) -> None:
        """Connect to Kafka."""
        try:
            from aiokafka import AIOKafkaProducer, AIOKafkaConsumer
            
            self._producer = AIOKafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                client_id=self.client_id,
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            )
            
            self._consumer = AIOKafkaConsumer(
                self.topic,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                client_id=f"{self.client_id}-consumer",
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
                auto_offset_reset="latest",
            )
            
            await self._producer.start()
            await self._consumer.start()
            self._running = True
            
            logger.info(
                "Kafka stream connected",
                bootstrap_servers=self.bootstrap_servers,
                topic=self.topic,
            )
            
        except ImportError:
            logger.error("aiokafka not installed")
            raise
    
    async def disconnect(self) -> None:
        """Disconnect from Kafka."""
        self._running = False
        
        if self._producer:
            await self._producer.stop()
        if self._consumer:
            await self._consumer.stop()
        
        logger.info("Kafka stream disconnected")
    
    async def produce(self, transaction: Transaction) -> str:
        """Produce a transaction to Kafka."""
        if not self._producer:
            raise RuntimeError("Not connected to Kafka")
        
        message_id = str(uuid.uuid4())
        
        value = {
            "message_id": message_id,
            "transaction": {
                "transaction_id": transaction.transaction_id,
                "amount": transaction.amount,
                "currency": transaction.currency,
                "timestamp": transaction.timestamp.isoformat(),
                "merchant_id": transaction.merchant_id,
                "customer_id": transaction.customer_id,
                "payment_method": transaction.payment_method,
                "card_present": transaction.card_present,
                "country": transaction.country,
                "ip_address": transaction.ip_address,
                "device_id": transaction.device_id,
                "metadata": transaction.metadata,
            },
        }
        
        await self._producer.send_and_wait(self.topic, value)
        
        return message_id
    
    async def consume(self) -> AsyncIterator[StreamMessage]:
        """Consume transactions from Kafka."""
        if not self._consumer:
            raise RuntimeError("Not connected to Kafka")
        
        async for msg in self._consumer:
            if not self._running:
                break
            
            try:
                data = msg.value
                tx_data = data["transaction"]
                
                transaction = Transaction(
                    transaction_id=tx_data["transaction_id"],
                    amount=tx_data["amount"],
                    currency=tx_data["currency"],
                    timestamp=datetime.fromisoformat(tx_data["timestamp"]),
                    merchant_id=tx_data["merchant_id"],
                    customer_id=tx_data["customer_id"],
                    payment_method=tx_data.get("payment_method", "card"),
                    card_present=tx_data.get("card_present", True),
                    country=tx_data.get("country"),
                    ip_address=tx_data.get("ip_address"),
                    device_id=tx_data.get("device_id"),
                    metadata=tx_data.get("metadata", {}),
                )
                
                yield StreamMessage(
                    message_id=data["message_id"],
                    transaction=transaction,
                    offset=str(msg.offset),
                    partition=msg.partition,
                    timestamp=datetime.fromtimestamp(msg.timestamp / 1000),
                )
                
            except Exception as e:
                logger.error(
                    "Failed to parse message",
                    offset=msg.offset,
                    error=str(e),
                )
    
    async def commit(self, message_id: str) -> None:
        """Commit offset (handled automatically by Kafka consumer)."""
        if self._consumer:
            await self._consumer.commit()


class TransactionStream:
    """
    High-level transaction streaming interface.
    
    Provides a unified API for consuming and producing
    transactions with support for multiple backends.
    """
    
    def __init__(
        self,
        backend: Optional[StreamBackend] = None,
    ) -> None:
        """
        Initialize transaction stream.
        
        Args:
            backend: Stream backend. Defaults to in-memory.
        """
        self.backend = backend or InMemoryStreamBackend()
        self._connected = False
        self._consumers: list[Callable[[Transaction], Any]] = []
        self._consumer_task: Optional[asyncio.Task] = None
    
    async def connect(self) -> None:
        """Connect to the stream."""
        await self.backend.connect()
        self._connected = True
    
    async def disconnect(self) -> None:
        """Disconnect from the stream."""
        if self._consumer_task:
            self._consumer_task.cancel()
            try:
                await self._consumer_task
            except asyncio.CancelledError:
                pass
        
        await self.backend.disconnect()
        self._connected = False
    
    async def produce(self, transaction: Transaction) -> str:
        """
        Produce a transaction to the stream.
        
        Args:
            transaction: Transaction to produce.
            
        Returns:
            Message ID.
        """
        if not self._connected:
            raise RuntimeError("Not connected to stream")
        
        message_id = await self.backend.produce(transaction)
        
        logger.debug(
            "Transaction produced",
            transaction_id=transaction.transaction_id,
            message_id=message_id,
        )
        
        return message_id
    
    async def consume(self) -> AsyncIterator[Transaction]:
        """
        Consume transactions from the stream.
        
        Yields:
            Transactions from the stream.
        """
        if not self._connected:
            raise RuntimeError("Not connected to stream")
        
        async for message in self.backend.consume():
            yield message.transaction
    
    def on_transaction(
        self,
        handler: Callable[[Transaction], Any],
    ) -> None:
        """
        Register a transaction handler.
        
        Args:
            handler: Function to call for each transaction.
        """
        self._consumers.append(handler)
    
    async def start_consuming(self) -> None:
        """Start consuming transactions in the background."""
        self._consumer_task = asyncio.create_task(self._consume_loop())
    
    async def _consume_loop(self) -> None:
        """Internal consumption loop."""
        async for transaction in self.consume():
            for handler in self._consumers:
                try:
                    result = handler(transaction)
                    if asyncio.iscoroutine(result):
                        await result
                except Exception as e:
                    logger.error(
                        "Handler error",
                        transaction_id=transaction.transaction_id,
                        error=str(e),
                    )
    
    @property
    def is_connected(self) -> bool:
        """Check if connected."""
        return self._connected


async def create_transaction_stream() -> TransactionStream:
    """
    Create and configure a transaction stream.
    
    Returns:
        Configured TransactionStream instance.
    """
    settings = get_settings()
    
    backend: StreamBackend
    
    if settings.kafka_bootstrap_servers:
        try:
            backend = KafkaStreamBackend(
                bootstrap_servers=settings.kafka_bootstrap_servers,
                topic="transactions",
            )
        except ImportError:
            logger.warning("Kafka not available, using in-memory backend")
            backend = InMemoryStreamBackend()
    else:
        backend = InMemoryStreamBackend()
    
    stream = TransactionStream(backend=backend)
    await stream.connect()
    
    return stream
