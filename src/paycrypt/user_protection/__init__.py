"""
User Protection Module.

Transforms fraud detection intelligence into user-facing safety actions.
This module bridges the gap between bank-side fraud detection and 
user-side protection with human-understandable guidance.

Key Components:
- SafetyActions: User-facing actions (confirm, delay, block, report, follow-up)
- VoiceExplainer: Low-literacy, voice-grade explanations
- UserResponseHandler: Process and react to user responses
- SafetySignalTranslator: Convert fraud signals to human-understandable messages
- UserOutcomeTracker: Track and optimize for user safety outcomes
"""

from paycrypt.user_protection.models import (
    SafetyAction,
    SafetyActionType,
    SafetyLevel,
    SafetySignal,
    UserDecision,
    UserOutcome,
    UserProtectionResult,
    UserResponse,
    UserSafetyContext,
    VoiceExplanation,
)
from paycrypt.user_protection.actions import SafetyActionManager
from paycrypt.user_protection.explainer import VoiceGradeExplainer
from paycrypt.user_protection.response_handler import UserResponseHandler
from paycrypt.user_protection.signal_translator import SafetySignalTranslator
from paycrypt.user_protection.outcome_tracker import UserOutcomeTracker
from paycrypt.user_protection.orchestrator import UserProtectionOrchestrator

__all__ = [
    # Models
    "SafetyAction",
    "SafetyActionType",
    "SafetyLevel",
    "SafetySignal",
    "UserDecision",
    "UserOutcome",
    "UserProtectionResult",
    "UserResponse",
    "UserSafetyContext",
    "VoiceExplanation",
    # Components
    "SafetyActionManager",
    "VoiceGradeExplainer",
    "UserResponseHandler",
    "SafetySignalTranslator",
    "UserOutcomeTracker",
    "UserProtectionOrchestrator",
]
