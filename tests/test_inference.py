"""
Tests for the inference service.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

from src.core.types import Transaction, RiskLevel, DecisionType
from src.pipeline.inference_service import (
    InferenceService,
    InferenceCache,
    InferenceRequest,
)


class TestInferenceCache:
    """Tests for the inference cache."""
    
    def test_cache_put_and_get(self):
        """Test basic cache operations."""
        cache = InferenceCache(max_size=100)
        
        from src.core.types import RiskScore
        
        score = RiskScore(
            transaction_id="tx123",
            score=0.85,
            risk_level=RiskLevel.HIGH,
            decision=DecisionType.CHALLENGE,
            confidence=0.9,
        )
        
        cache.put("key1", score)
        result = cache.get("key1")
        
        assert result is not None
        assert result.transaction_id == "tx123"
        assert result.score == 0.85
    
    def test_cache_miss(self):
        """Test cache miss."""
        cache = InferenceCache(max_size=100)
        
        result = cache.get("nonexistent")
        assert result is None
    
    def test_cache_eviction(self):
        """Test LRU eviction."""
        cache = InferenceCache(max_size=3)
        
        from src.core.types import RiskScore
        
        for i in range(5):
            score = RiskScore(
                transaction_id=f"tx{i}",
                score=0.5,
                risk_level=RiskLevel.MEDIUM,
                decision=DecisionType.REVIEW,
                confidence=0.8,
            )
            cache.put(f"key{i}", score)
        
        # First two should be evicted
        assert cache.get("key0") is None
        assert cache.get("key1") is None
        
        # Last three should still be there
        assert cache.get("key2") is not None
        assert cache.get("key3") is not None
        assert cache.get("key4") is not None


class TestInferenceService:
    """Tests for the inference service."""
    
    def test_get_risk_level(self):
        """Test risk level classification."""
        service = InferenceService()
        
        assert service._get_risk_level(0.95) == RiskLevel.CRITICAL
        assert service._get_risk_level(0.75) == RiskLevel.HIGH
        assert service._get_risk_level(0.50) == RiskLevel.MEDIUM
        assert service._get_risk_level(0.20) == RiskLevel.LOW
    
    def test_get_decision(self):
        """Test decision mapping."""
        service = InferenceService()
        
        assert service._get_decision(0.95, RiskLevel.CRITICAL) == DecisionType.BLOCK
        assert service._get_decision(0.75, RiskLevel.HIGH) == DecisionType.CHALLENGE
        assert service._get_decision(0.50, RiskLevel.MEDIUM) == DecisionType.REVIEW
        assert service._get_decision(0.20, RiskLevel.LOW) == DecisionType.ALLOW
    
    def test_cache_key_generation(self):
        """Test cache key generation."""
        service = InferenceService()
        
        tx = Transaction(
            transaction_id="tx123",
            masked_account_id="cust1",
            masked_merchant_id="merch1",
            amount=100.0,
            currency="USD",
            merchant_category_code="5411",
            timestamp=datetime.utcnow(),
            channel="online",
            country_code="US",
        )
        
        key = service._get_cache_key(tx)
        assert "cust1" in key
        assert "merch1" in key
        assert "100.0" in key
    
    def test_metrics(self):
        """Test metrics tracking."""
        service = InferenceService()
        
        metrics = service.get_metrics()
        
        assert "total_requests" in metrics
        assert "cache_hit_rate" in metrics
        assert "avg_latency_ms" in metrics
        assert "model_version" in metrics


class TestTransaction:
    """Tests for transaction data structures."""
    
    def test_transaction_creation(self):
        """Test transaction creation."""
        tx = Transaction(
            transaction_id="tx123",
            masked_account_id="cust_12345",
            masked_merchant_id="merch_amazon",
            amount=150.0,
            currency="USD",
            merchant_category_code="5411",
            timestamp=datetime.utcnow(),
            channel="online",
            country_code="US",
        )
        
        assert tx.transaction_id == "tx123"
        assert tx.amount == 150.0
        assert tx.currency == "USD"
        assert tx.masked_merchant_id == "merch_amazon"
        assert tx.channel == "online"
        assert tx.country_code == "US"
