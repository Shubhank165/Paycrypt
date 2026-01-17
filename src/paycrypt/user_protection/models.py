"""
User Protection Domain Models.

Defines the core data structures for user-facing fraud protection,
including safety actions, user responses, and outcome tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


# =============================================================================
# Enums
# =============================================================================


class SafetyLevel(str, Enum):
    """User-facing safety levels (not technical risk scores)."""
    
    SAFE = "safe"                    # Transaction appears safe
    CHECK = "check"                  # User should verify details
    CAUTION = "caution"              # Potential risk, proceed carefully
    WARNING = "warning"              # High risk, not recommended
    DANGER = "danger"                # Critical risk, strongly discouraged
    BLOCKED = "blocked"              # Transaction blocked for protection


class SafetyActionType(str, Enum):
    """Actions that can be taken for user protection."""
    
    # Immediate actions
    PROCEED = "proceed"              # Safe to continue
    CONFIRM = "confirm"              # Verify with user before proceeding
    DELAY = "delay"                  # Hold transaction, give user time to think
    BLOCK = "block"                  # Stop transaction
    
    # User engagement
    EDUCATE = "educate"              # Show scam education content
    WARN = "warn"                    # Display warning with explanation
    VERIFY_IDENTITY = "verify_identity"  # Additional identity verification
    VERIFY_RECIPIENT = "verify_recipient"  # Verify recipient details
    
    # Follow-up actions  
    REPORT = "report"                # Report to authorities/fraud team
    FOLLOW_UP = "follow_up"          # Schedule follow-up contact
    ESCALATE = "escalate"            # Escalate to human agent
    MONITOR = "monitor"              # Enhanced monitoring for future transactions


class UserDecision(str, Enum):
    """Decisions a user can make in response to safety guidance."""
    
    PROCEED_ANYWAY = "proceed_anyway"    # User accepts risk and continues
    CANCEL = "cancel"                    # User cancels transaction
    MODIFY = "modify"                    # User modifies transaction details
    REPORT_FRAUD = "report_fraud"        # User confirms it's fraud
    CONFIRM_LEGITIMATE = "confirm_legitimate"  # User confirms it's legitimate
    NEED_HELP = "need_help"              # User requests human assistance
    DELAY = "delay"                      # User wants to think about it
    NOT_SURE = "not_sure"                # User is uncertain


class UserOutcomeType(str, Enum):
    """Outcome types for user protection tracking."""
    
    PROTECTED = "protected"              # User was protected from fraud
    WARNED = "warned"                    # User was warned, heeded advice
    IGNORED_WARNING = "ignored_warning"  # User ignored warning
    FALSE_POSITIVE = "false_positive"    # Warning was unnecessary
    FRAUD_PREVENTED = "fraud_prevented"  # Fraud successfully prevented
    FRAUD_OCCURRED = "fraud_occurred"    # Fraud happened despite warning
    LEGITIMATE_BLOCKED = "legitimate_blocked"  # Legitimate tx incorrectly blocked
    USER_EDUCATED = "user_educated"      # User learned about fraud patterns


class ScamType(str, Enum):
    """Common scam types for user education."""
    
    ROMANCE_SCAM = "romance_scam"
    INVESTMENT_SCAM = "investment_scam"
    TECH_SUPPORT_SCAM = "tech_support_scam"
    IMPERSONATION_SCAM = "impersonation_scam"
    LOTTERY_SCAM = "lottery_scam"
    ADVANCE_FEE_SCAM = "advance_fee_scam"
    PHISHING = "phishing"
    ACCOUNT_TAKEOVER = "account_takeover"
    CARD_TESTING = "card_testing"
    MONEY_MULE = "money_mule"
    PURCHASE_SCAM = "purchase_scam"
    JOB_SCAM = "job_scam"
    UNKNOWN = "unknown"


class CommunicationChannel(str, Enum):
    """Channels for user communication."""
    
    IN_APP = "in_app"
    SMS = "sms"
    VOICE_CALL = "voice_call"
    PUSH_NOTIFICATION = "push_notification"
    EMAIL = "email"
    WHATSAPP = "whatsapp"


class LiteracyLevel(str, Enum):
    """User literacy levels for explanation adaptation."""
    
    BASIC = "basic"          # Simple words, short sentences
    STANDARD = "standard"    # Regular explanations
    DETAILED = "detailed"    # Technical details included


# =============================================================================
# Pydantic Models (API-facing)
# =============================================================================


class SafetySignal(BaseModel):
    """A translated safety signal for user consumption."""
    
    signal_id: str = Field(default_factory=lambda: str(uuid4()))
    level: SafetyLevel
    headline: str = Field(..., description="Short, attention-grabbing headline")
    summary: str = Field(..., description="One-line summary of the concern")
    
    # Human-readable details
    what_we_noticed: List[str] = Field(
        default_factory=list,
        description="Simple explanations of risk indicators"
    )
    why_it_matters: str = Field(
        default="",
        description="Why this should concern the user"
    )
    what_you_can_do: List[str] = Field(
        default_factory=list,
        description="Action steps for the user"
    )
    
    # Scam context
    possible_scam_type: Optional[ScamType] = None
    scam_education_url: Optional[str] = None
    
    # Voice-ready content
    voice_message: Optional[str] = Field(
        None,
        description="Message optimized for voice/audio delivery"
    )
    
    # Urgency and timing
    urgency: str = Field(default="normal", description="low, normal, high, critical")
    display_duration_seconds: int = Field(default=30)
    requires_acknowledgment: bool = Field(default=False)


class SafetyAction(BaseModel):
    """An action to protect the user."""
    
    action_id: str = Field(default_factory=lambda: str(uuid4()))
    action_type: SafetyActionType
    priority: int = Field(default=1, ge=1, le=10, description="1=highest priority")
    
    # User-facing content
    title: str = Field(..., description="Action title for user")
    description: str = Field(..., description="What this action does")
    button_text: str = Field(default="", description="Text for action button")
    
    # Execution details
    is_reversible: bool = Field(default=True)
    requires_confirmation: bool = Field(default=False)
    timeout_seconds: Optional[int] = Field(None, description="Auto-execute after timeout")
    
    # Additional data
    metadata: Dict[str, Any] = Field(default_factory=dict)


class VoiceExplanation(BaseModel):
    """Voice-grade, low-literacy explanation of fraud risk."""
    
    explanation_id: str = Field(default_factory=lambda: str(uuid4()))
    transaction_id: str
    
    # Primary message (15-20 words max, simple language)
    short_message: str = Field(
        ...,
        description="Very short message for SMS/voice (15-20 words)"
    )
    
    # Standard message (spoken in ~30 seconds)
    spoken_message: str = Field(
        ...,
        description="Message optimized for voice reading (30 seconds)"
    )
    
    # Detailed explanation (for in-app display)
    detailed_message: str = Field(
        ...,
        description="Full explanation with context"
    )
    
    # Accessibility
    reading_level: str = Field(
        default="grade_6",
        description="Reading level (grade_3 to grade_12)"
    )
    languages_available: List[str] = Field(
        default_factory=lambda: ["en"],
        description="ISO language codes"
    )
    
    # Voice-specific
    suggested_tone: str = Field(
        default="calm_concerned",
        description="calm, urgent, friendly, serious"
    )
    pause_points: List[int] = Field(
        default_factory=list,
        description="Character positions for pauses in voice"
    )
    
    # Safety level context
    safety_level: SafetyLevel
    recommended_actions: List[SafetyActionType] = Field(default_factory=list)


class UserResponse(BaseModel):
    """User's response to safety guidance."""
    
    response_id: str = Field(default_factory=lambda: str(uuid4()))
    transaction_id: str
    user_id: str
    
    # Decision
    decision: UserDecision
    decision_timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Response context
    time_spent_seconds: float = Field(
        default=0,
        description="How long user took to decide"
    )
    viewed_education_content: bool = Field(default=False)
    requested_callback: bool = Field(default=False)
    
    # User feedback
    user_comment: Optional[str] = None
    confidence_in_decision: Optional[str] = Field(
        None,
        description="very_sure, somewhat_sure, not_sure"
    )
    
    # Device/channel context
    response_channel: CommunicationChannel = CommunicationChannel.IN_APP
    device_type: Optional[str] = None


class UserOutcome(BaseModel):
    """Tracked outcome for user protection effectiveness."""
    
    outcome_id: str = Field(default_factory=lambda: str(uuid4()))
    transaction_id: str
    user_id: str
    
    # Outcome classification
    outcome_type: UserOutcomeType
    outcome_timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # What happened
    initial_safety_level: SafetyLevel
    user_decision: Optional[UserDecision] = None
    final_transaction_status: str = Field(
        default="unknown",
        description="completed, cancelled, blocked, pending"
    )
    
    # Ground truth (when available)
    was_actually_fraud: Optional[bool] = None
    fraud_confirmed_by: Optional[str] = None
    fraud_confirmed_at: Optional[datetime] = None
    
    # Impact measurement
    amount_at_risk: float = Field(default=0.0)
    amount_saved: float = Field(default=0.0)
    
    # Feedback loop
    user_feedback_score: Optional[int] = Field(
        None,
        ge=1,
        le=5,
        description="User satisfaction 1-5"
    )
    user_feedback_text: Optional[str] = None
    
    # Learning
    contributed_to_model_update: bool = Field(default=False)


class UserSafetyContext(BaseModel):
    """Context about the user for personalized protection."""
    
    user_id: str
    
    # User profile
    account_age_days: int = Field(default=0)
    transaction_history_count: int = Field(default=0)
    previous_fraud_incidents: int = Field(default=0)
    
    # Preferences
    preferred_language: str = Field(default="en")
    literacy_level: LiteracyLevel = Field(default=LiteracyLevel.STANDARD)
    preferred_channel: CommunicationChannel = Field(default=CommunicationChannel.IN_APP)
    
    # Trust indicators
    verified_phone: bool = Field(default=False)
    verified_email: bool = Field(default=False)
    biometric_enrolled: bool = Field(default=False)
    
    # Protection preferences
    enable_proactive_warnings: bool = Field(default=True)
    enable_delay_for_large_transactions: bool = Field(default=True)
    large_transaction_threshold: float = Field(default=1000.0)
    trusted_recipients: List[str] = Field(default_factory=list)
    
    # Recent activity
    last_login: Optional[datetime] = None
    unusual_activity_detected: bool = Field(default=False)


class UserProtectionResult(BaseModel):
    """Complete result of user protection analysis."""
    
    result_id: str = Field(default_factory=lambda: str(uuid4()))
    transaction_id: str
    user_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Safety assessment
    safety_level: SafetyLevel
    risk_score: float = Field(..., ge=0, le=1, description="Technical risk score")
    
    # User-facing outputs
    safety_signal: SafetySignal
    voice_explanation: VoiceExplanation
    recommended_actions: List[SafetyAction]
    
    # Primary action
    primary_action: SafetyActionType
    auto_action_taken: Optional[SafetyActionType] = Field(
        None,
        description="Action taken automatically"
    )
    
    # Timing
    processing_time_ms: float
    response_deadline: Optional[datetime] = Field(
        None,
        description="When user must respond by"
    )
    
    # Metadata
    model_version: str
    protection_version: str = "1.0.0"


# =============================================================================
# Dataclasses (Internal use)
# =============================================================================


@dataclass
class TransactionSafetyAnalysis:
    """Internal analysis result before user-facing translation."""
    
    transaction_id: str
    risk_score: float
    risk_factors: List[Dict[str, Any]] = field(default_factory=list)
    possible_scam_types: List[ScamType] = field(default_factory=list)
    similar_fraud_patterns: List[str] = field(default_factory=list)
    
    # Technical details
    model_confidence: float = 0.0
    feature_contributions: Dict[str, float] = field(default_factory=dict)
    
    # Recommendations
    suggested_safety_level: SafetyLevel = SafetyLevel.SAFE
    suggested_actions: List[SafetyActionType] = field(default_factory=list)


@dataclass
class ProtectionMetrics:
    """Metrics for measuring protection effectiveness."""
    
    period_start: datetime
    period_end: datetime
    
    # User impact
    users_protected: int = 0
    fraud_attempts_blocked: int = 0
    total_amount_saved: float = 0.0
    
    # Accuracy
    true_positives: int = 0  # Correctly warned about fraud
    true_negatives: int = 0  # Correctly allowed legitimate
    false_positives: int = 0  # Unnecessary warnings
    false_negatives: int = 0  # Missed fraud
    
    # User experience
    average_response_time_seconds: float = 0.0
    warnings_acknowledged_rate: float = 0.0
    user_satisfaction_score: float = 0.0
    
    # Education
    users_educated: int = 0
    scam_types_prevented: Dict[str, int] = field(default_factory=dict)
