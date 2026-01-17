"""
Real-time Inference Pipeline.

Low-latency pipeline for fraud detection with <150ms SLA.
"""
from __future__ import annotations
import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from paycrypt.core.config import get_settings
from paycrypt.core.interfaces import IFeatureEncoder, IFraudModel
from paycrypt.core.logging import get_logger
from paycrypt.core.models import RiskAssessment, RiskDecision, Transaction, TransactionChannel
from paycrypt.models.classifier import TransformerFraudClassifier
from paycrypt.models.encoder import TransactionFeatureEncoder

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for inference pipeline."""

    # Latency settings
    max_latency_ms: float = 150.0
    timeout_ms: float = 200.0

    # Batching
    enable_batching: bool = True
    batch_size: int = 32
    batch_timeout_ms: float = 10.0

    # Caching
    enable_feature_cache: bool = True
    cache_ttl_seconds: int = 300

    # Model settings
    model_version: str = "v1.0.0"
    fallback_enabled: bool = True

    # Decision thresholds
    low_risk_threshold: float = 0.3
    high_risk_threshold: float = 0.7
    critical_risk_threshold: float = 0.9
    auto_decline_threshold: float = 0.95


@dataclass
class PipelineMetrics:
    """Metrics for pipeline monitoring."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    timeout_requests: int = 0

    # Latency tracking
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=10000))

    # Decision counts
    approved: int = 0
    declined: int = 0
    review: int = 0

    def record_latency(self, latency_ms: float) -> None:
        """Record a latency measurement."""
        self.latencies_ms.append(latency_ms)

    def get_p50_latency(self) -> float:
        """Get P50 latency."""
        if not self.latencies_ms:
            return 0.0
        return float(np.percentile(list(self.latencies_ms), 50))

    def get_p99_latency(self) -> float:
        """Get P99 latency."""
        if not self.latencies_ms:
            return 0.0
        return float(np.percentile(list(self.latencies_ms), 99))

    def get_success_rate(self) -> float:
        """Get success rate."""
        if self.total_requests == 0:
            return 1.0
        return self.successful_requests / self.total_requests


class FeatureCache:
    """LRU cache for encoded features."""

    def __init__(self, max_size: int = 10000, ttl_seconds: int = 300) -> None:
        """
        Initialize feature cache.

        Args:
            max_size: Maximum cache size.
            ttl_seconds: Time-to-live for entries.
        """
        self._cache: dict[str, tuple[Any, float]] = {}
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> Any | None:
        """Get cached value if not expired."""
        async with self._lock:
            if key in self._cache:
                value, timestamp = self._cache[key]
                if time.time() - timestamp < self._ttl:
                    return value
                del self._cache[key]
        return None

    async def set(self, key: str, value: Any) -> None:
        """Set cache value."""
        async with self._lock:
            # Evict oldest if at capacity
            if len(self._cache) >= self._max_size:
                oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
                del self._cache[oldest_key]

            self._cache[key] = (value, time.time())

    async def clear(self) -> None:
        """Clear all cache entries."""
        async with self._lock:
            self._cache.clear()


class BatchProcessor:
    """Batch processor for efficient inference."""

    def __init__(self, batch_size: int = 32, timeout_ms: float = 10.0) -> None:
        """
        Initialize batch processor.

        Args:
            batch_size: Maximum batch size.
            timeout_ms: Maximum wait time for batching.
        """
        self.batch_size = batch_size
        self.timeout_ms = timeout_ms
        self._queue: asyncio.Queue = asyncio.Queue()
        self._results: dict[str, asyncio.Future] = {}
        self._running = False
        self._lock = asyncio.Lock()

    async def submit(
        self,
        transaction: Transaction,
    ) -> asyncio.Future:
        """
        Submit transaction for batched processing.

        Args:
            transaction: Transaction to process.

        Returns:
            Future containing the result.
        """
        future: asyncio.Future = asyncio.get_event_loop().create_future()
        async with self._lock:
            self._results[transaction.transaction_id] = future
        await self._queue.put(transaction)
        return future

    async def start(self, process_fn: Any) -> None:
        """Start batch processing loop."""
        self._running = True

        while self._running:
            batch: list[Transaction] = []
            deadline = time.time() + (self.timeout_ms / 1000)

            # Collect batch
            while len(batch) < self.batch_size and time.time() < deadline:
                try:
                    timeout = max(0, deadline - time.time())
                    tx = await asyncio.wait_for(
                        self._queue.get(),
                        timeout=timeout,
                    )
                    batch.append(tx)
                except asyncio.TimeoutError:
                    break

            if batch:
                # Process batch
                try:
                    results = await process_fn(batch)
                    for tx, result in zip(batch, results):
                        async with self._lock:
                            if tx.transaction_id in self._results:
                                self._results[tx.transaction_id].set_result(result)
                                del self._results[tx.transaction_id]
                except Exception as e:
                    for tx in batch:
                        async with self._lock:
                            if tx.transaction_id in self._results:
                                self._results[tx.transaction_id].set_exception(e)
                                del self._results[tx.transaction_id]

    async def stop(self) -> None:
        """Stop batch processing."""
        self._running = False


class InferencePipeline:
    """
    Real-time inference pipeline for fraud detection.

    Designed for <150ms latency with batching and caching.
    """

    def __init__(
        self,
        config: PipelineConfig | None = None,
        encoder: IFeatureEncoder | None = None,
        model: IFraudModel | None = None,
    ) -> None:
        """
        Initialize inference pipeline.

        Args:
            config: Pipeline configuration.
            encoder: Feature encoder.
            model: Fraud detection model.
        """
        self.config = config or PipelineConfig()
        self.encoder = encoder or TransactionFeatureEncoder()
        self.model = model or self._create_default_model()

        self.metrics = PipelineMetrics()
        self._feature_cache = FeatureCache(
            ttl_seconds=self.config.cache_ttl_seconds,
        )
        self._batch_processor: BatchProcessor | None = None
        self._start_time = time.time()

        logger.info(
            "inference_pipeline_initialized",
            model_version=self.config.model_version,
            max_latency_ms=self.config.max_latency_ms,
        )

    def _create_default_model(self) -> IFraudModel:
        """Create default Transformer-based fraud model."""
        return TransformerFraudClassifier(
            input_dim=45,
            hidden_dim=128,
            num_heads=4,
            num_layers=2,
        )

    async def start(self) -> None:
        """Start the pipeline."""
        if self.config.enable_batching:
            self._batch_processor = BatchProcessor(
                batch_size=self.config.batch_size,
                timeout_ms=self.config.batch_timeout_ms,
            )
            asyncio.create_task(
                self._batch_processor.start(self._process_batch)
            )

        logger.info("inference_pipeline_started")

    async def stop(self) -> None:
        """Stop the pipeline."""
        if self._batch_processor:
            await self._batch_processor.stop()

        logger.info("inference_pipeline_stopped")

    async def score_transaction(
        self,
        transaction: Transaction,
    ) -> RiskAssessment:
        """
        Score a single transaction for fraud risk.

        Args:
            transaction: Transaction to score.

        Returns:
            Risk assessment result.
        """
        start_time = time.time()
        self.metrics.total_requests += 1

        try:
            # Use batching if enabled
            if self.config.enable_batching and self._batch_processor:
                future = await self._batch_processor.submit(transaction)
                result = await asyncio.wait_for(
                    future,
                    timeout=self.config.timeout_ms / 1000,
                )
            else:
                results = await self._process_batch([transaction])
                result = results[0]

            self.metrics.successful_requests += 1
            self._update_decision_metrics(result)

            latency_ms = (time.time() - start_time) * 1000
            self.metrics.record_latency(latency_ms)

            # Log if SLA exceeded
            if latency_ms > self.config.max_latency_ms:
                logger.warning(
                    "sla_exceeded",
                    transaction_id=transaction.transaction_id,
                    latency_ms=latency_ms,
                    max_latency_ms=self.config.max_latency_ms,
                )

            return result

        except asyncio.TimeoutError:
            self.metrics.timeout_requests += 1
            logger.error(
                "inference_timeout",
                transaction_id=transaction.transaction_id,
            )

            # Return fallback result
            if self.config.fallback_enabled:
                return self._create_fallback_assessment(transaction)
            raise

        except Exception as e:
            self.metrics.failed_requests += 1
            logger.error(
                "inference_error",
                transaction_id=transaction.transaction_id,
                error=str(e),
            )
            raise

    async def score_batch(
        self,
        transactions: list[Transaction],
    ) -> list[RiskAssessment]:
        """
        Score multiple transactions.

        Args:
            transactions: Transactions to score.

        Returns:
            List of risk assessments.
        """
        start_time = time.time()

        results = await self._process_batch(transactions)

        latency_ms = (time.time() - start_time) * 1000
        logger.info(
            "batch_scored",
            batch_size=len(transactions),
            latency_ms=latency_ms,
        )

        return results

    async def _process_batch(
        self,
        transactions: list[Transaction],
    ) -> list[RiskAssessment]:
        """Process a batch of transactions."""
        import torch

        # Encode features (with caching)
        features_list: list[Any] = []
        for tx in transactions:
            cached = await self._feature_cache.get(tx.transaction_id)
            if cached is not None:
                features_list.append(cached)
            else:
                encoded = self.encoder.encode(tx)
                if self.config.enable_feature_cache:
                    await self._feature_cache.set(tx.transaction_id, encoded)
                features_list.append(encoded)

        # Stack features
        features = torch.stack(features_list)

        # Run inference
        with torch.no_grad():
            scores, confidences = self.model.predict(features)

        # Create assessments
        assessments: list[RiskAssessment] = []
        processing_time = time.time()

        for tx, score, conf in zip(transactions, scores, confidences):
            if isinstance(score, torch.Tensor):
                score_val = score.item()
            else:
                score_val = float(score)
            
            if isinstance(conf, torch.Tensor):
                conf_val = conf.item()
            else:
                conf_val = float(conf)

            risk_level = self._determine_risk_level(score_val)
            decision = self._determine_decision(score_val)
            processing_time_ms = (time.time() - processing_time) * 1000
            
            # Convert risk factors to the expected format: list[dict[str, float]]
            # Each dict has feature name as key and contribution as value
            risk_factors = self._extract_risk_factors(tx, score_val)
            top_risk_factors = [{f: 0.1} for f in risk_factors]

            assessment = RiskAssessment(
                transaction_id=tx.transaction_id,
                risk_score=score_val,
                decision=decision,
                confidence=conf_val,
                inference_latency_ms=processing_time_ms,
                model_version=self.config.model_version,
                top_risk_factors=top_risk_factors,
            )
            assessments.append(assessment)

        return assessments

    def _determine_risk_level(self, score: float) -> str:
        """Determine risk level from score."""
        if score >= self.config.critical_risk_threshold:
            return "critical"
        elif score >= self.config.high_risk_threshold:
            return "high"
        elif score >= self.config.low_risk_threshold:
            return "medium"
        return "low"

    def _determine_decision(self, score: float) -> RiskDecision:
        """Determine decision from score."""
        if score >= self.config.auto_decline_threshold:
            return RiskDecision.BLOCK
        elif score >= self.config.high_risk_threshold:
            return RiskDecision.REVIEW
        return RiskDecision.ALLOW

    def _calculate_confidence(self, score: float) -> float:
        """Calculate model confidence."""
        # Confidence is higher when score is further from 0.5
        return abs(score - 0.5) * 2

    def _extract_risk_factors(
        self,
        transaction: Transaction,
        score: float,
    ) -> list[str]:
        """Extract human-readable risk factors."""
        factors: list[str] = []

        if float(transaction.amount) > 1000:
            factors.append("High transaction amount")

        if transaction.channel == TransactionChannel.ONLINE:
            factors.append("Online transaction")

        if not transaction.device_fingerprint_hash:
            factors.append("Unknown device")

        if transaction.is_international:
            factors.append("International transaction")

        if score > 0.7:
            factors.append("Pattern matches known fraud signatures")

        return factors

    def _create_fallback_assessment(
        self,
        transaction: Transaction,
    ) -> RiskAssessment:
        """Create fallback assessment when inference fails."""
        return RiskAssessment(
            transaction_id=transaction.transaction_id,
            risk_score=0.5,  # Neutral score
            decision=RiskDecision.REVIEW,  # Default to review
            confidence=0.0,
            inference_latency_ms=0.0,
            model_version="fallback",
            top_risk_factors=[{"Fallback assessment - manual review required": 1.0}],
        )

    def _update_decision_metrics(self, assessment: RiskAssessment) -> None:
        """Update decision count metrics."""
        if assessment.decision == RiskDecision.ALLOW:
            self.metrics.approved += 1
        elif assessment.decision == RiskDecision.BLOCK:
            self.metrics.declined += 1
        else:
            self.metrics.review += 1

    def get_health(self) -> dict[str, Any]:
        """Get pipeline health status."""
        return {
            "status": "healthy" if self.metrics.get_success_rate() > 0.99 else "degraded",
            "model_loaded": self.model is not None,
            "latency_p50_ms": self.metrics.get_p50_latency(),
            "latency_p99_ms": self.metrics.get_p99_latency(),
            "uptime_seconds": time.time() - self._start_time,
            "success_rate": self.metrics.get_success_rate(),
            "total_requests": self.metrics.total_requests,
        }


class StreamProcessor:
    """
    Kafka/Redis stream processor for real-time transactions.

    Consumes transactions from message queues and pushes to pipeline.
    """

    def __init__(
        self,
        pipeline: InferencePipeline,
        kafka_bootstrap_servers: str | None = None,
        redis_url: str | None = None,
    ) -> None:
        """
        Initialize stream processor.

        Args:
            pipeline: Inference pipeline to use.
            kafka_bootstrap_servers: Kafka servers (optional).
            redis_url: Redis URL for streams (optional).
        """
        self.pipeline = pipeline
        self._kafka_servers = kafka_bootstrap_servers
        self._redis_url = redis_url
        self._running = False

        logger.info("stream_processor_initialized")

    async def start_kafka_consumer(
        self,
        topic: str = "transactions",
        group_id: str = "fraud-detection",
    ) -> None:
        """
        Start consuming from Kafka.

        Args:
            topic: Kafka topic to consume.
            group_id: Consumer group ID.
        """
        # Placeholder - would use aiokafka in production
        logger.info(
            "kafka_consumer_starting",
            topic=topic,
            group_id=group_id,
        )

        self._running = True
        while self._running:
            # Simulate consuming messages
            await asyncio.sleep(0.1)

    async def start_redis_consumer(
        self,
        stream_key: str = "transactions:stream",
        group_name: str = "fraud-detection",
    ) -> None:
        """
        Start consuming from Redis Streams.

        Args:
            stream_key: Redis stream key.
            group_name: Consumer group name.
        """
        # Placeholder - would use aioredis in production
        logger.info(
            "redis_consumer_starting",
            stream_key=stream_key,
            group_name=group_name,
        )

        self._running = True
        while self._running:
            # Simulate consuming messages
            await asyncio.sleep(0.1)

    async def stop(self) -> None:
        """Stop stream processing."""
        self._running = False
        logger.info("stream_processor_stopped")

    async def _process_message(
        self,
        message: dict[str, Any],
    ) -> None:
        """Process a single message from stream."""
        transaction = Transaction(
            transaction_id=message["transaction_id"],
            timestamp=datetime.fromisoformat(message["timestamp"]),
            amount=float(message["amount"]),
            currency=message["currency"],
            merchant_id=message["merchant_id"],
            merchant_category_code=message.get("mcc", "0000"),
            customer_id=message["customer_id"],
            card_id=message["card_id"],
            country_code=message.get("country_code", "US"),
            is_online=message.get("is_online", True),
            device_fingerprint=message.get("device_fingerprint"),
            ip_address=message.get("ip_address"),
        )

        assessment = await self.pipeline.score_transaction(transaction)

        # Publish result
        await self._publish_result(assessment)

    async def _publish_result(
        self,
        assessment: RiskAssessment,
    ) -> None:
        """Publish assessment result to output stream."""
        # Placeholder - would publish to Kafka/Redis
        logger.debug(
            "result_published",
            transaction_id=assessment.transaction_id,
            decision=assessment.decision,
        )
