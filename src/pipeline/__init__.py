"""
Pipeline Package

Real-time transaction processing pipeline with
event-driven architecture and low-latency inference.
"""

from src.pipeline.event_bus import EventBus, create_event_bus
from src.pipeline.transaction_stream import TransactionStream
from src.pipeline.inference_service import InferenceService

__all__ = [
    "EventBus",
    "create_event_bus",
    "TransactionStream",
    "InferenceService",
]
