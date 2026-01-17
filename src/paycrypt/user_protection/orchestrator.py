"""
User Protection Orchestrator.

The main entry point for user protection features. Orchestrates:
- Safety signal generation
- Voice-grade explanations
- Action recommendations
- User response handling
- Outcome tracking

This transforms bank-side fraud detection into user-side protection.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from uuid import uuid4

from paycrypt.core.logging import get_logger
from paycrypt.user_protection.actions import SafetyActionManager
from paycrypt.user_protection.explainer import VoiceGradeExplainer
from paycrypt.user_protection.models import (
    CommunicationChannel,
    LiteracyLevel,
    ProtectionMetrics,
    SafetyAction,
    SafetyActionType,
    SafetyLevel,
    SafetySignal,
    ScamType,
    TransactionSafetyAnalysis,
    UserDecision,
    UserOutcome,
    UserOutcomeType,
    UserProtectionResult,
    UserResponse,
    UserSafetyContext,
    VoiceExplanation,
)
from paycrypt.user_protection.outcome_tracker import UserOutcomeTracker
from paycrypt.user_protection.response_handler import UserResponseHandler
from paycrypt.user_protection.signal_translator import SafetySignalTranslator

logger = get_logger(__name__)


class UserProtectionOrchestrator:
    """
    Main orchestrator for user protection.
    
    Transforms fraud detection into user-facing protection by:
    1. Translating risk scores to safety levels
    2. Generating voice-grade explanations
    3. Recommending protective actions
    4. Handling user responses
    5. Tracking protection outcomes
    
    Key principle: The system now reacts to transactions AND user responses.
    """
    
    def __init__(
        self,
        enable_auto_actions: bool = True,
        enable_voice_explanations: bool = True,
        enable_outcome_tracking: bool = True,
        default_literacy_level: LiteracyLevel = LiteracyLevel.STANDARD,
    ) -> None:
        """Initialize the user protection orchestrator."""
        # Core components
        self.signal_translator = SafetySignalTranslator()
        self.explainer = VoiceGradeExplainer(
            default_literacy_level=default_literacy_level
        )
        self.action_manager = SafetyActionManager(
            enable_auto_block=enable_auto_actions
        )
        self.response_handler = UserResponseHandler()
        self.outcome_tracker = UserOutcomeTracker()
        
        # Configuration
        self.enable_auto_actions = enable_auto_actions
        self.enable_voice_explanations = enable_voice_explanations
        self.enable_outcome_tracking = enable_outcome_tracking
        self.default_literacy_level = default_literacy_level
        
        # State
        self._active_protections: Dict[str, UserProtectionResult] = {}
        
        logger.info(
            "user_protection_orchestrator_initialized",
            auto_actions=enable_auto_actions,
            voice_explanations=enable_voice_explanations,
        )
    
    async def protect_user(
        self,
        transaction_id: str,
        user_id: str,
        risk_score: float,
        risk_factors: List[Dict[str, Any]],
        feature_contributions: Dict[str, float],
        amount: float,
        user_context: Optional[UserSafetyContext] = None,
        is_new_recipient: bool = False,
    ) -> UserProtectionResult:
        """
        Main entry point: Transform fraud detection into user protection.
        
        Takes the output from fraud detection and creates a complete
        user protection response with:
        - Safety level and signals
        - Voice-grade explanations
        - Recommended actions
        - Auto-executed protective measures
        """
        start_time = datetime.utcnow()
        
        # Get literacy level from user context or use default
        literacy_level = (
            user_context.literacy_level
            if user_context
            else self.default_literacy_level
        )
        
        # Create internal analysis
        analysis = TransactionSafetyAnalysis(
            transaction_id=transaction_id,
            risk_score=risk_score,
            risk_factors=risk_factors,
            feature_contributions=feature_contributions,
            model_confidence=0.9,  # Would come from model
        )
        
        # 1. Identify possible scam types
        scam_types = await self.signal_translator.identify_scam_type(
            risk_factors=risk_factors,
            feature_contributions=feature_contributions,
            transaction_context={
                "amount": amount,
                "is_new_recipient": is_new_recipient,
                "is_international": "international" in str(risk_factors).lower(),
            },
        )
        analysis.possible_scam_types = scam_types
        
        # 2. Translate to user-friendly safety signal
        safety_signal = await self.signal_translator.translate(
            analysis=analysis,
            amount=amount,
            literacy_level=literacy_level,
        )
        
        # 3. Generate voice-grade explanation
        voice_explanation = await self.explainer.generate_explanation(
            transaction_id=transaction_id,
            safety_level=safety_signal.level,
            risk_score=risk_score,
            risk_factors=[f.get("name", str(f)) for f in risk_factors],
            amount=amount,
            scam_type=scam_types[0] if scam_types else None,
            literacy_level=literacy_level,
        )
        
        # 4. Determine recommended actions
        recommended_actions = await self.action_manager.determine_actions(
            transaction_id=transaction_id,
            risk_score=risk_score,
            safety_level=safety_signal.level,
            amount=amount,
            user_context=user_context,
            scam_type=scam_types[0] if scam_types else None,
            is_new_recipient=is_new_recipient,
        )
        
        # 5. Execute auto-actions if enabled
        auto_action_taken = None
        if self.enable_auto_actions and safety_signal.level == SafetyLevel.BLOCKED:
            auto_action_taken = SafetyActionType.BLOCK
            await self.action_manager.execute_action(
                transaction_id=transaction_id,
                action=recommended_actions[0] if recommended_actions else SafetyAction(
                    action_type=SafetyActionType.BLOCK,
                    title="Blocked",
                    description="Transaction blocked for protection",
                ),
                user_context=user_context,
            )
        
        # 6. Calculate response deadline for user
        response_deadline = None
        if safety_signal.level in [SafetyLevel.WARNING, SafetyLevel.DANGER]:
            # Give user 5 minutes to respond before auto-block
            response_deadline = datetime.utcnow() + timedelta(minutes=5)
        
        # Calculate processing time
        processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
        
        # Create result
        result = UserProtectionResult(
            result_id=str(uuid4()),
            transaction_id=transaction_id,
            user_id=user_id,
            safety_level=safety_signal.level,
            risk_score=risk_score,
            safety_signal=safety_signal,
            voice_explanation=voice_explanation,
            recommended_actions=recommended_actions,
            primary_action=self.action_manager.get_primary_action(recommended_actions),
            auto_action_taken=auto_action_taken,
            processing_time_ms=processing_time,
            response_deadline=response_deadline,
            model_version="v1.0.0",
        )
        
        # Store active protection
        self._active_protections[transaction_id] = result
        
        logger.info(
            "user_protection_generated",
            transaction_id=transaction_id,
            safety_level=safety_signal.level.value,
            primary_action=result.primary_action.value if result.primary_action else None,
            processing_time_ms=processing_time,
        )
        
        return result
    
    async def handle_user_response(
        self,
        transaction_id: str,
        user_id: str,
        decision: UserDecision,
        time_spent_seconds: float = 0,
        viewed_education: bool = False,
        user_comment: Optional[str] = None,
        response_channel: CommunicationChannel = CommunicationChannel.IN_APP,
    ) -> Dict[str, Any]:
        """
        Handle a user's response to safety guidance.
        
        The system now reacts to user responses, not just transactions.
        """
        # Get active protection for this transaction
        protection = self._active_protections.get(transaction_id)
        
        if not protection:
            logger.warning(
                "no_active_protection",
                transaction_id=transaction_id,
            )
            return {
                "success": False,
                "error": "No active protection for this transaction",
            }
        
        # Create response object
        response = UserResponse(
            response_id=str(uuid4()),
            transaction_id=transaction_id,
            user_id=user_id,
            decision=decision,
            time_spent_seconds=time_spent_seconds,
            viewed_education_content=viewed_education,
            user_comment=user_comment,
            response_channel=response_channel,
        )
        
        # Handle the response
        result = await self.response_handler.handle_response(
            response=response,
            safety_level=protection.safety_level,
            scam_type=protection.safety_signal.possible_scam_type,
        )
        
        # Track outcome if enabled
        if self.enable_outcome_tracking:
            outcome = UserOutcome(
                outcome_id=str(uuid4()),
                transaction_id=transaction_id,
                user_id=user_id,
                outcome_type=result["outcome"]["outcome_type"],
                initial_safety_level=protection.safety_level,
                user_decision=decision,
                amount_at_risk=protection.risk_score * 1000,  # Placeholder
            )
            
            # Calculate amount saved if fraud was prevented
            if outcome.outcome_type in [
                UserOutcomeType.PROTECTED,
                UserOutcomeType.FRAUD_PREVENTED,
            ]:
                outcome.amount_saved = outcome.amount_at_risk
            
            await self.outcome_tracker.record_outcome(
                outcome=outcome,
                scam_type=protection.safety_signal.possible_scam_type,
            )
        
        logger.info(
            "user_response_handled",
            transaction_id=transaction_id,
            decision=decision.value,
            outcome=result["outcome"]["outcome_type"],
        )
        
        return result
    
    async def get_user_guidance(
        self,
        transaction_id: str,
        format: str = "all",
    ) -> Dict[str, Any]:
        """
        Get user guidance for an active protection.
        
        Formats:
        - "all": Complete guidance package
        - "voice": Voice-optimized guidance
        - "sms": SMS-length guidance
        - "app": In-app display guidance
        """
        protection = self._active_protections.get(transaction_id)
        
        if not protection:
            return {"error": "No active protection for this transaction"}
        
        if format == "voice":
            return {
                "message": protection.voice_explanation.spoken_message,
                "tone": protection.voice_explanation.suggested_tone,
                "pause_points": protection.voice_explanation.pause_points,
            }
        
        elif format == "sms":
            return {
                "message": protection.voice_explanation.short_message,
                "safety_level": protection.safety_level.value,
            }
        
        elif format == "app":
            return {
                "headline": protection.safety_signal.headline,
                "summary": protection.safety_signal.summary,
                "what_we_noticed": protection.safety_signal.what_we_noticed,
                "what_you_can_do": protection.safety_signal.what_you_can_do,
                "actions": [
                    {
                        "type": a.action_type.value,
                        "title": a.title,
                        "description": a.description,
                        "button_text": a.button_text,
                    }
                    for a in protection.recommended_actions
                ],
            }
        
        else:  # "all"
            return {
                "transaction_id": transaction_id,
                "safety_level": protection.safety_level.value,
                "signal": {
                    "headline": protection.safety_signal.headline,
                    "summary": protection.safety_signal.summary,
                    "what_we_noticed": protection.safety_signal.what_we_noticed,
                    "why_it_matters": protection.safety_signal.why_it_matters,
                    "what_you_can_do": protection.safety_signal.what_you_can_do,
                },
                "voice": {
                    "short_message": protection.voice_explanation.short_message,
                    "spoken_message": protection.voice_explanation.spoken_message,
                    "tone": protection.voice_explanation.suggested_tone,
                },
                "actions": [
                    {
                        "type": a.action_type.value,
                        "title": a.title,
                        "description": a.description,
                        "button_text": a.button_text,
                        "requires_confirmation": a.requires_confirmation,
                    }
                    for a in protection.recommended_actions
                ],
                "response_deadline": (
                    protection.response_deadline.isoformat()
                    if protection.response_deadline
                    else None
                ),
            }
    
    async def execute_action(
        self,
        transaction_id: str,
        action_type: SafetyActionType,
        user_context: Optional[UserSafetyContext] = None,
    ) -> Dict[str, Any]:
        """Execute a specific action for a transaction."""
        protection = self._active_protections.get(transaction_id)
        
        if not protection:
            return {"success": False, "error": "No active protection"}
        
        # Find the action
        action = None
        for a in protection.recommended_actions:
            if a.action_type == action_type:
                action = a
                break
        
        if not action:
            action = SafetyAction(
                action_type=action_type,
                title=action_type.value.replace("_", " ").title(),
                description="Action executed",
            )
        
        result = await self.action_manager.execute_action(
            transaction_id=transaction_id,
            action=action,
            user_context=user_context,
        )
        
        return result
    
    async def get_protection_metrics(
        self,
        period_hours: int = 24,
    ) -> ProtectionMetrics:
        """Get user protection metrics."""
        return await self.outcome_tracker.get_metrics(period_hours=period_hours)
    
    async def get_real_time_stats(self) -> Dict[str, Any]:
        """Get real-time protection statistics."""
        return await self.outcome_tracker.get_real_time_stats()
    
    async def get_impact_report(
        self,
        period_days: int = 30,
    ) -> Dict[str, Any]:
        """Get a human-readable impact report."""
        return await self.outcome_tracker.generate_impact_report(period_days)
    
    async def get_scam_education(
        self,
        scam_type: ScamType,
        literacy_level: LiteracyLevel = LiteracyLevel.STANDARD,
    ) -> Dict[str, Any]:
        """Get educational content about a scam type."""
        return self.explainer.get_scam_education_content(
            scam_type=scam_type,
            literacy_level=literacy_level,
        )
    
    async def confirm_ground_truth(
        self,
        transaction_id: str,
        was_fraud: bool,
        confirmed_by: str,
    ) -> Dict[str, Any]:
        """Confirm whether a transaction was actually fraud."""
        return await self.outcome_tracker.update_ground_truth(
            transaction_id=transaction_id,
            was_fraud=was_fraud,
            confirmed_by=confirmed_by,
        )
    
    async def record_feedback(
        self,
        transaction_id: str,
        feedback_score: int,
        feedback_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record user feedback on protection experience."""
        return await self.outcome_tracker.record_user_feedback(
            transaction_id=transaction_id,
            feedback_score=feedback_score,
            feedback_text=feedback_text,
        )


# Convenience function for creating orchestrator
def create_user_protection_orchestrator(
    **kwargs: Any,
) -> UserProtectionOrchestrator:
    """Create a configured user protection orchestrator."""
    return UserProtectionOrchestrator(**kwargs)
