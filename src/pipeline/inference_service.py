"""
Inference Service

Low-latency fraud detection inference with caching,
batching, and model versioning support.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import torch

from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import (
    DecisionType,
    RiskLevel,
    RiskScore,
    Transaction,
)
from src.models.encoder import TransactionEncoder
from src.models.fraud_classifier import FraudClassifier
from src.pipeline.event_bus import EventBus, EventPriority

logger = get_logger(__name__)


# Latency target in milliseconds
LATENCY_TARGET_MS = 150


@dataclass
class InferenceRequest:
    """A request for fraud inference."""
    
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    transaction: Transaction = field(default_factory=lambda: Transaction(
        transaction_id="",
        amount=0.0,
        currency="USD",
        timestamp=datetime.utcnow(),
        merchant_id="",
        customer_id="",
        payment_method="card",
    ))
    timestamp: datetime = field(default_factory=datetime.utcnow)
    priority: int = 0
    timeout_ms: float = LATENCY_TARGET_MS


@dataclass
class InferenceResult:
    """Result of fraud inference."""
    
    request_id: str
    transaction_id: str
    risk_score: RiskScore
    latency_ms: float
    model_version: str
    cached: bool = False
    batch_size: int = 1
    timestamp: datetime = field(default_factory=datetime.utcnow)


class InferenceCache:
    """LRU cache for inference results."""
    
    def __init__(self, max_size: int = 10000, ttl_seconds: float = 300) -> None:
        """
        Initialize the cache.
        
        Args:
            max_size: Maximum cache size.
            ttl_seconds: Time-to-live for entries.
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: dict[str, tuple[RiskScore, float]] = {}
        self._access_order: list[str] = []
    
    def get(self, key: str) -> Optional[RiskScore]:
        """Get a cached result."""
        if key not in self._cache:
            return None
        
        score, timestamp = self._cache[key]
        
        # Check TTL
        if time.time() - timestamp > self.ttl_seconds:
            del self._cache[key]
            self._access_order.remove(key)
            return None
        
        # Update access order
        self._access_order.remove(key)
        self._access_order.append(key)
        
        return score
    
    def put(self, key: str, score: RiskScore) -> None:
        """Cache a result."""
        if key in self._cache:
            self._access_order.remove(key)
        elif len(self._cache) >= self.max_size:
            # Evict oldest
            oldest = self._access_order.pop(0)
            del self._cache[oldest]
        
        self._cache[key] = (score, time.time())
        self._access_order.append(key)
    
    def clear(self) -> None:
        """Clear the cache."""
        self._cache.clear()
        self._access_order.clear()
    
    def __len__(self) -> int:
        return len(self._cache)


class InferenceBatcher:
    """Batches inference requests for efficiency."""
    
    def __init__(
        self,
        max_batch_size: int = 32,
        max_wait_ms: float = 5.0,
    ) -> None:
        """
        Initialize the batcher.
        
        Args:
            max_batch_size: Maximum batch size.
            max_wait_ms: Maximum wait time before processing.
        """
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        
        self._queue: asyncio.Queue[tuple[InferenceRequest, asyncio.Future]] = asyncio.Queue()
        self._running = False
        self._batch_task: Optional[asyncio.Task] = None
        self._process_fn: Optional[Any] = None
    
    def set_processor(
        self,
        process_fn: Any,
    ) -> None:
        """Set the batch processing function."""
        self._process_fn = process_fn
    
    async def start(self) -> None:
        """Start the batcher."""
        self._running = True
        self._batch_task = asyncio.create_task(self._batch_loop())
    
    async def stop(self) -> None:
        """Stop the batcher."""
        self._running = False
        if self._batch_task:
            self._batch_task.cancel()
            try:
                await self._batch_task
            except asyncio.CancelledError:
                pass
    
    async def submit(self, request: InferenceRequest) -> InferenceResult:
        """
        Submit a request for batched processing.
        
        Args:
            request: The inference request.
            
        Returns:
            Inference result.
        """
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        await self._queue.put((request, future))
        return await future
    
    async def _batch_loop(self) -> None:
        """Process batches of requests."""
        while self._running:
            try:
                batch: list[tuple[InferenceRequest, asyncio.Future]] = []
                
                # Wait for first request
                try:
                    item = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=0.1,
                    )
                    batch.append(item)
                except asyncio.TimeoutError:
                    continue
                
                # Collect more requests up to batch size or timeout
                deadline = time.time() + (self.max_wait_ms / 1000)
                
                while len(batch) < self.max_batch_size:
                    remaining = deadline - time.time()
                    if remaining <= 0:
                        break
                    
                    try:
                        item = await asyncio.wait_for(
                            self._queue.get(),
                            timeout=remaining,
                        )
                        batch.append(item)
                    except asyncio.TimeoutError:
                        break
                
                # Process batch
                if batch and self._process_fn:
                    try:
                        requests = [req for req, _ in batch]
                        results = await self._process_fn(requests)
                        
                        for (_, future), result in zip(batch, results):
                            future.set_result(result)
                            
                    except Exception as e:
                        for _, future in batch:
                            future.set_exception(e)
                            
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Batch loop error", error=str(e))


class InferenceService:
    """
    High-performance fraud inference service.
    
    Features:
    - Low-latency inference (<150ms target)
    - Request batching for GPU efficiency
    - Result caching for repeated transactions
    - Model versioning and hot-swapping
    - Metrics and monitoring
    """
    
    def __init__(
        self,
        model: Optional[FraudClassifier] = None,
        encoder: Optional[TransactionEncoder] = None,
        event_bus: Optional[EventBus] = None,
        enable_caching: bool = True,
        enable_batching: bool = True,
    ) -> None:
        """
        Initialize the inference service.
        
        Args:
            model: Fraud classifier model.
            encoder: Transaction encoder.
            event_bus: Event bus for publishing decisions.
            enable_caching: Whether to enable result caching.
            enable_batching: Whether to enable request batching.
        """
        self.model = model
        self.encoder = encoder
        self.event_bus = event_bus
        
        self.enable_caching = enable_caching
        self.enable_batching = enable_batching
        
        self.cache = InferenceCache() if enable_caching else None
        self.batcher = InferenceBatcher() if enable_batching else None
        
        if self.batcher:
            self.batcher.set_processor(self._process_batch)
        
        self.model_version = "unknown"
        self._running = False
        
        # Metrics
        self._total_requests = 0
        self._cache_hits = 0
        self._total_latency_ms = 0.0
        self._latency_violations = 0
        
        logger.info(
            "Inference service initialized",
            caching=enable_caching,
            batching=enable_batching,
        )
    
    def load_model(
        self,
        model: FraudClassifier,
        encoder: TransactionEncoder,
        version: str,
    ) -> None:
        """
        Load or update the model.
        
        Args:
            model: Fraud classifier.
            encoder: Transaction encoder.
            version: Model version.
        """
        self.model = model
        self.encoder = encoder
        self.model_version = version
        
        # Clear cache on model update
        if self.cache:
            self.cache.clear()
        
        logger.info("Model loaded", version=version)
    
    async def start(self) -> None:
        """Start the inference service."""
        self._running = True
        
        if self.batcher:
            await self.batcher.start()
        
        logger.info("Inference service started")
    
    async def stop(self) -> None:
        """Stop the inference service."""
        self._running = False
        
        if self.batcher:
            await self.batcher.stop()
        
        logger.info("Inference service stopped")
    
    async def predict(self, transaction: Transaction) -> InferenceResult:
        """
        Predict fraud risk for a transaction.
        
        Args:
            transaction: The transaction to score.
            
        Returns:
            Inference result with risk score.
        """
        start_time = time.time()
        self._total_requests += 1
        
        request = InferenceRequest(transaction=transaction)
        
        # Check cache
        if self.cache:
            cache_key = self._get_cache_key(transaction)
            cached_score = self.cache.get(cache_key)
            
            if cached_score:
                self._cache_hits += 1
                latency_ms = (time.time() - start_time) * 1000
                
                return InferenceResult(
                    request_id=request.request_id,
                    transaction_id=transaction.transaction_id,
                    risk_score=cached_score,
                    latency_ms=latency_ms,
                    model_version=self.model_version,
                    cached=True,
                )
        
        # Use batcher or direct inference
        if self.batcher and self.enable_batching:
            result = await self.batcher.submit(request)
        else:
            results = await self._process_batch([request])
            result = results[0]
        
        # Track metrics
        self._total_latency_ms += result.latency_ms
        if result.latency_ms > LATENCY_TARGET_MS:
            self._latency_violations += 1
        
        return result
    
    async def predict_batch(
        self,
        transactions: list[Transaction],
    ) -> list[InferenceResult]:
        """
        Predict fraud risk for multiple transactions.
        
        Args:
            transactions: List of transactions.
            
        Returns:
            List of inference results.
        """
        requests = [InferenceRequest(transaction=tx) for tx in transactions]
        return await self._process_batch(requests)
    
    async def _process_batch(
        self,
        requests: list[InferenceRequest],
    ) -> list[InferenceResult]:
        """
        Process a batch of inference requests.
        
        Args:
            requests: List of requests.
            
        Returns:
            List of results.
        """
        if not self.model or not self.encoder:
            raise RuntimeError("Model not loaded")
        
        start_time = time.time()
        
        # Encode transactions
        features_list = []
        for request in requests:
            features = self.encoder.encode(request.transaction)
            features_list.append(features)
        
        # Stack into batch
        batch_features = torch.stack(features_list)
        
        # Run inference
        with torch.no_grad():
            probabilities = self.model(batch_features)
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Create results
        results = []
        for i, request in enumerate(requests):
            prob = probabilities[i].item()
            
            # Determine risk level and decision
            risk_level = self._get_risk_level(prob)
            decision = self._get_decision(prob, risk_level)
            
            risk_score = RiskScore(
                transaction_id=request.transaction.transaction_id,
                score=prob,
                risk_level=risk_level,
                decision=decision,
                confidence=abs(prob - 0.5) * 2,  # 0-1 confidence
                explanation={},
            )
            
            # Cache result
            if self.cache:
                cache_key = self._get_cache_key(request.transaction)
                self.cache.put(cache_key, risk_score)
            
            # Publish decision event
            if self.event_bus:
                await self._publish_decision(request.transaction, risk_score)
            
            result = InferenceResult(
                request_id=request.request_id,
                transaction_id=request.transaction.transaction_id,
                risk_score=risk_score,
                latency_ms=latency_ms / len(requests),  # Per-request latency
                model_version=self.model_version,
                batch_size=len(requests),
            )
            
            results.append(result)
        
        return results
    
    def _get_cache_key(self, transaction: Transaction) -> str:
        """Generate cache key for a transaction."""
        # Use key features for caching
        return f"{transaction.masked_account_id}:{transaction.masked_merchant_id}:{transaction.amount}"
    
    def _get_risk_level(self, probability: float) -> RiskLevel:
        """Determine risk level from probability."""
        if probability >= 0.9:
            return RiskLevel.CRITICAL
        elif probability >= 0.7:
            return RiskLevel.HIGH
        elif probability >= 0.4:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW
    
    def _get_decision(
        self,
        probability: float,
        risk_level: RiskLevel,
    ) -> DecisionType:
        """Determine decision from probability and risk level."""
        if risk_level == RiskLevel.CRITICAL:
            return DecisionType.BLOCK
        elif risk_level == RiskLevel.HIGH:
            return DecisionType.CHALLENGE
        elif risk_level == RiskLevel.MEDIUM:
            return DecisionType.REVIEW
        else:
            return DecisionType.ALLOW
    
    async def _publish_decision(
        self,
        transaction: Transaction,
        risk_score: RiskScore,
    ) -> None:
        """Publish decision to event bus."""
        if not self.event_bus:
            return
        
        priority = EventPriority.CRITICAL if risk_score.risk_level in [
            RiskLevel.CRITICAL, RiskLevel.HIGH
        ] else EventPriority.NORMAL
        
        await self.event_bus.publish(
            event_type="fraud.decision",
            payload={
                "transaction_id": transaction.transaction_id,
                "risk_score": risk_score.score,
                "risk_level": risk_score.risk_level.value,
                "decision": risk_score.decision.value,
                "model_version": self.model_version,
            },
            source="inference_service",
            priority=priority,
        )
    
    def get_metrics(self) -> dict[str, Any]:
        """Get service metrics."""
        return {
            "total_requests": self._total_requests,
            "cache_hits": self._cache_hits,
            "cache_hit_rate": self._cache_hits / max(1, self._total_requests),
            "cache_size": len(self.cache) if self.cache else 0,
            "avg_latency_ms": self._total_latency_ms / max(1, self._total_requests),
            "latency_violations": self._latency_violations,
            "latency_violation_rate": self._latency_violations / max(1, self._total_requests),
            "model_version": self.model_version,
        }
    
    def reset_metrics(self) -> None:
        """Reset metrics counters."""
        self._total_requests = 0
        self._cache_hits = 0
        self._total_latency_ms = 0.0
        self._latency_violations = 0


async def create_inference_service(
    event_bus: Optional[EventBus] = None,
) -> InferenceService:
    """
    Create and configure an inference service.
    
    Args:
        event_bus: Optional event bus.
        
    Returns:
        Configured InferenceService instance.
    """
    settings = get_settings()
    
    service = InferenceService(
        event_bus=event_bus,
        enable_caching=True,
        enable_batching=True,
    )
    
    await service.start()
    
    return service
