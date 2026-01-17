"""
User Response Handler.

Processes user responses to safety guidance and triggers appropriate
follow-up actions. This closes the loop between fraud detection and
user outcomes.

The system now reacts to:
- Transactions (original)
- User responses (new)
- User decisions over time (new)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

from paycrypt.core.logging import get_logger
from paycrypt.user_protection.models import (
    CommunicationChannel,
    SafetyActionType,
    SafetyLevel,
    ScamType,
    UserDecision,
    UserOutcome,
    UserOutcomeType,
    UserResponse,
    UserSafetyContext,
)

logger = get_logger(__name__)


class ResponseTrigger(str, Enum):
    """Triggers that can activate follow-up actions."""
    
    IMMEDIATE = "immediate"          # Handle right away
    DELAYED = "delayed"              # Handle after delay
    SCHEDULED = "scheduled"          # Handle at specific time
    CONDITIONAL = "conditional"      # Handle if condition met
    RECURRING = "recurring"          # Handle periodically


@dataclass
class ResponseAction:
    """Action to take based on user response."""
    
    action_type: SafetyActionType
    trigger: ResponseTrigger
    delay_seconds: int = 0
    condition: Optional[str] = None
    priority: int = 5
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResponseRule:
    """Rule for handling a specific user response."""
    
    decision: UserDecision
    safety_level: SafetyLevel
    actions: List[ResponseAction] = field(default_factory=list)
    update_user_profile: bool = False
    notify_fraud_team: bool = False
    trigger_model_feedback: bool = False


class UserResponseHandler:
    """
    Handles user responses to safety guidance.
    
    Features:
    - Process user decisions (proceed, cancel, report, etc.)
    - Trigger appropriate follow-up actions
    - Update user profiles based on behavior
    - Feed outcomes back to fraud models
    - Schedule follow-up communications
    """
    
    # Response handling rules
    DEFAULT_RULES: List[ResponseRule] = [
        # User cancels transaction after warning - great outcome
        ResponseRule(
            decision=UserDecision.CANCEL,
            safety_level=SafetyLevel.WARNING,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.EDUCATE,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
            trigger_model_feedback=True,
        ),
        
        # User cancels after danger warning - fraud prevented
        ResponseRule(
            decision=UserDecision.CANCEL,
            safety_level=SafetyLevel.DANGER,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.REPORT,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.MONITOR,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
            notify_fraud_team=True,
            trigger_model_feedback=True,
        ),
        
        # User proceeds despite warning - monitor closely
        ResponseRule(
            decision=UserDecision.PROCEED_ANYWAY,
            safety_level=SafetyLevel.WARNING,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.MONITOR,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.FOLLOW_UP,
                    trigger=ResponseTrigger.DELAYED,
                    delay_seconds=3600,  # 1 hour later
                ),
            ],
            update_user_profile=True,
        ),
        
        # User proceeds despite danger warning - high alert
        ResponseRule(
            decision=UserDecision.PROCEED_ANYWAY,
            safety_level=SafetyLevel.DANGER,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.VERIFY_IDENTITY,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.MONITOR,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.FOLLOW_UP,
                    trigger=ResponseTrigger.DELAYED,
                    delay_seconds=1800,  # 30 minutes later
                ),
            ],
            notify_fraud_team=True,
            update_user_profile=True,
        ),
        
        # User reports fraud - escalate
        ResponseRule(
            decision=UserDecision.REPORT_FRAUD,
            safety_level=SafetyLevel.WARNING,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.BLOCK,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.ESCALATE,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.REPORT,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
            notify_fraud_team=True,
            trigger_model_feedback=True,
        ),
        
        # User confirms legitimate - update model
        ResponseRule(
            decision=UserDecision.CONFIRM_LEGITIMATE,
            safety_level=SafetyLevel.WARNING,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.PROCEED,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
            trigger_model_feedback=True,
        ),
        
        # User needs help - escalate to human
        ResponseRule(
            decision=UserDecision.NEED_HELP,
            safety_level=SafetyLevel.CAUTION,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.ESCALATE,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
        ),
        ResponseRule(
            decision=UserDecision.NEED_HELP,
            safety_level=SafetyLevel.WARNING,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.ESCALATE,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.DELAY,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
        ),
        
        # User delays decision - schedule follow-up
        ResponseRule(
            decision=UserDecision.DELAY,
            safety_level=SafetyLevel.WARNING,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.DELAY,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.FOLLOW_UP,
                    trigger=ResponseTrigger.DELAYED,
                    delay_seconds=7200,  # 2 hours
                ),
            ],
        ),
        
        # User is not sure - provide education
        ResponseRule(
            decision=UserDecision.NOT_SURE,
            safety_level=SafetyLevel.CAUTION,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.EDUCATE,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.DELAY,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
        ),
        ResponseRule(
            decision=UserDecision.NOT_SURE,
            safety_level=SafetyLevel.WARNING,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.EDUCATE,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.DELAY,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
                ResponseAction(
                    action_type=SafetyActionType.ESCALATE,
                    trigger=ResponseTrigger.CONDITIONAL,
                    condition="user_still_unsure_after_5_minutes",
                ),
            ],
        ),
        
        # User modifies transaction - good sign
        ResponseRule(
            decision=UserDecision.MODIFY,
            safety_level=SafetyLevel.CAUTION,
            actions=[
                ResponseAction(
                    action_type=SafetyActionType.CONFIRM,
                    trigger=ResponseTrigger.IMMEDIATE,
                ),
            ],
            trigger_model_feedback=True,
        ),
    ]
    
    def __init__(
        self,
        custom_rules: Optional[List[ResponseRule]] = None,
        enable_notifications: bool = True,
        fraud_team_webhook: Optional[str] = None,
    ) -> None:
        """Initialize the response handler."""
        self.rules = custom_rules or self.DEFAULT_RULES.copy()
        self.enable_notifications = enable_notifications
        self.fraud_team_webhook = fraud_team_webhook
        
        # Response tracking
        self._responses: Dict[str, UserResponse] = {}
        self._pending_actions: Dict[str, List[ResponseAction]] = {}
        self._scheduled_followups: Dict[str, datetime] = {}
        
        # Callbacks
        self._action_callbacks: Dict[SafetyActionType, Callable] = {}
        self._outcome_callback: Optional[Callable] = None
        
        logger.info(
            "response_handler_initialized",
            num_rules=len(self.rules),
            notifications_enabled=enable_notifications,
        )
    
    async def handle_response(
        self,
        response: UserResponse,
        safety_level: SafetyLevel,
        user_context: Optional[UserSafetyContext] = None,
        scam_type: Optional[ScamType] = None,
    ) -> Dict[str, Any]:
        """
        Handle a user's response to safety guidance.
        
        Returns a summary of actions taken.
        """
        logger.info(
            "handling_user_response",
            transaction_id=response.transaction_id,
            decision=response.decision.value,
            safety_level=safety_level.value,
        )
        
        # Store response
        self._responses[response.transaction_id] = response
        
        # Find matching rules
        matching_rules = self._find_matching_rules(
            decision=response.decision,
            safety_level=safety_level,
        )
        
        result = {
            "response_id": response.response_id,
            "transaction_id": response.transaction_id,
            "decision": response.decision.value,
            "processed_at": datetime.utcnow().isoformat(),
            "actions_triggered": [],
            "follow_ups_scheduled": [],
            "notifications_sent": [],
        }
        
        # Process each matching rule
        for rule in matching_rules:
            rule_result = await self._process_rule(
                rule=rule,
                response=response,
                user_context=user_context,
                scam_type=scam_type,
            )
            
            result["actions_triggered"].extend(rule_result.get("actions", []))
            result["follow_ups_scheduled"].extend(rule_result.get("follow_ups", []))
            result["notifications_sent"].extend(rule_result.get("notifications", []))
        
        # Determine outcome type
        outcome_type = self._determine_outcome_type(
            decision=response.decision,
            safety_level=safety_level,
        )
        
        # Create outcome record
        outcome = await self._create_outcome(
            response=response,
            safety_level=safety_level,
            outcome_type=outcome_type,
        )
        
        result["outcome"] = {
            "outcome_id": outcome.outcome_id,
            "outcome_type": outcome.outcome_type.value,
        }
        
        logger.info(
            "response_handled",
            transaction_id=response.transaction_id,
            outcome_type=outcome_type.value,
            actions_count=len(result["actions_triggered"]),
        )
        
        return result
    
    def _find_matching_rules(
        self,
        decision: UserDecision,
        safety_level: SafetyLevel,
    ) -> List[ResponseRule]:
        """Find rules that match the decision and safety level."""
        matching = []
        
        for rule in self.rules:
            if rule.decision == decision and rule.safety_level == safety_level:
                matching.append(rule)
        
        # If no exact match, find rules for the decision with any safety level
        if not matching:
            for rule in self.rules:
                if rule.decision == decision:
                    matching.append(rule)
                    break
        
        return matching
    
    async def _process_rule(
        self,
        rule: ResponseRule,
        response: UserResponse,
        user_context: Optional[UserSafetyContext],
        scam_type: Optional[ScamType],
    ) -> Dict[str, Any]:
        """Process a single response rule."""
        result = {
            "actions": [],
            "follow_ups": [],
            "notifications": [],
        }
        
        # Execute actions
        for action in rule.actions:
            if action.trigger == ResponseTrigger.IMMEDIATE:
                await self._execute_action(
                    action=action,
                    transaction_id=response.transaction_id,
                    user_context=user_context,
                )
                result["actions"].append(action.action_type.value)
            
            elif action.trigger == ResponseTrigger.DELAYED:
                follow_up_time = datetime.utcnow() + timedelta(seconds=action.delay_seconds)
                self._scheduled_followups[response.transaction_id] = follow_up_time
                result["follow_ups"].append({
                    "action": action.action_type.value,
                    "scheduled_for": follow_up_time.isoformat(),
                })
        
        # Update user profile if needed
        if rule.update_user_profile and user_context:
            await self._update_user_profile(
                user_context=user_context,
                decision=response.decision,
            )
        
        # Notify fraud team if needed
        if rule.notify_fraud_team and self.enable_notifications:
            notification = await self._notify_fraud_team(
                response=response,
                scam_type=scam_type,
            )
            result["notifications"].append(notification)
        
        # Trigger model feedback if needed
        if rule.trigger_model_feedback:
            await self._send_model_feedback(
                response=response,
                scam_type=scam_type,
            )
        
        return result
    
    async def _execute_action(
        self,
        action: ResponseAction,
        transaction_id: str,
        user_context: Optional[UserSafetyContext],
    ) -> None:
        """Execute a follow-up action."""
        logger.info(
            "executing_follow_up_action",
            transaction_id=transaction_id,
            action_type=action.action_type.value,
        )
        
        # Call registered callback if available
        if action.action_type in self._action_callbacks:
            callback = self._action_callbacks[action.action_type]
            await callback(transaction_id, action, user_context)
    
    async def _update_user_profile(
        self,
        user_context: UserSafetyContext,
        decision: UserDecision,
    ) -> None:
        """Update user profile based on their decision."""
        # Track if user ignores warnings
        if decision == UserDecision.PROCEED_ANYWAY:
            # Could update a risk tolerance score
            logger.info(
                "user_ignored_warning",
                user_id=user_context.user_id,
            )
        
        # Track if user is cautious
        elif decision in [UserDecision.CANCEL, UserDecision.DELAY]:
            logger.info(
                "user_was_cautious",
                user_id=user_context.user_id,
            )
    
    async def _notify_fraud_team(
        self,
        response: UserResponse,
        scam_type: Optional[ScamType],
    ) -> Dict[str, Any]:
        """Notify the fraud team about a significant response."""
        notification = {
            "type": "fraud_team_alert",
            "transaction_id": response.transaction_id,
            "user_decision": response.decision.value,
            "timestamp": datetime.utcnow().isoformat(),
            "scam_type": scam_type.value if scam_type else None,
        }
        
        logger.info(
            "fraud_team_notified",
            transaction_id=response.transaction_id,
            decision=response.decision.value,
        )
        
        return notification
    
    async def _send_model_feedback(
        self,
        response: UserResponse,
        scam_type: Optional[ScamType],
    ) -> None:
        """Send feedback to the fraud model for continuous learning."""
        feedback = {
            "transaction_id": response.transaction_id,
            "user_decision": response.decision.value,
            "scam_type": scam_type.value if scam_type else None,
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        # Determine ground truth label based on user response
        if response.decision == UserDecision.REPORT_FRAUD:
            feedback["label"] = "fraud"
            feedback["confidence"] = 0.95  # User confirmed fraud
        elif response.decision == UserDecision.CONFIRM_LEGITIMATE:
            feedback["label"] = "legitimate"
            feedback["confidence"] = 0.8  # User claims legitimate
        
        logger.info(
            "model_feedback_sent",
            transaction_id=response.transaction_id,
            label=feedback.get("label", "unknown"),
        )
        
        # Call outcome callback if registered
        if self._outcome_callback:
            await self._outcome_callback(feedback)
    
    def _determine_outcome_type(
        self,
        decision: UserDecision,
        safety_level: SafetyLevel,
    ) -> UserOutcomeType:
        """Determine the outcome type based on user decision."""
        # User heeded warning and cancelled
        if decision == UserDecision.CANCEL:
            if safety_level in [SafetyLevel.DANGER, SafetyLevel.BLOCKED]:
                return UserOutcomeType.FRAUD_PREVENTED
            elif safety_level == SafetyLevel.WARNING:
                return UserOutcomeType.PROTECTED
            else:
                return UserOutcomeType.WARNED
        
        # User reported fraud
        if decision == UserDecision.REPORT_FRAUD:
            return UserOutcomeType.FRAUD_PREVENTED
        
        # User confirmed legitimate (possible false positive)
        if decision == UserDecision.CONFIRM_LEGITIMATE:
            return UserOutcomeType.FALSE_POSITIVE
        
        # User proceeded despite warning
        if decision == UserDecision.PROCEED_ANYWAY:
            return UserOutcomeType.IGNORED_WARNING
        
        # User was educated
        if decision in [UserDecision.DELAY, UserDecision.NOT_SURE]:
            return UserOutcomeType.USER_EDUCATED
        
        return UserOutcomeType.WARNED
    
    async def _create_outcome(
        self,
        response: UserResponse,
        safety_level: SafetyLevel,
        outcome_type: UserOutcomeType,
    ) -> UserOutcome:
        """Create an outcome record."""
        outcome = UserOutcome(
            outcome_id=str(uuid4()),
            transaction_id=response.transaction_id,
            user_id=response.user_id,
            outcome_type=outcome_type,
            initial_safety_level=safety_level,
            user_decision=response.decision,
        )
        
        return outcome
    
    def register_action_callback(
        self,
        action_type: SafetyActionType,
        callback: Callable,
    ) -> None:
        """Register a callback for a specific action type."""
        self._action_callbacks[action_type] = callback
    
    def register_outcome_callback(
        self,
        callback: Callable,
    ) -> None:
        """Register a callback for outcome processing."""
        self._outcome_callback = callback
    
    async def get_pending_followups(
        self,
        transaction_id: str,
    ) -> Optional[datetime]:
        """Get scheduled follow-up time for a transaction."""
        return self._scheduled_followups.get(transaction_id)
    
    async def process_scheduled_followups(self) -> List[str]:
        """Process any scheduled follow-ups that are due."""
        now = datetime.utcnow()
        processed = []
        
        for transaction_id, scheduled_time in list(self._scheduled_followups.items()):
            if scheduled_time <= now:
                logger.info(
                    "processing_scheduled_followup",
                    transaction_id=transaction_id,
                )
                # Trigger follow-up action
                await self._execute_action(
                    action=ResponseAction(
                        action_type=SafetyActionType.FOLLOW_UP,
                        trigger=ResponseTrigger.SCHEDULED,
                    ),
                    transaction_id=transaction_id,
                    user_context=None,
                )
                processed.append(transaction_id)
                del self._scheduled_followups[transaction_id]
        
        return processed
    
    async def analyze_response_patterns(
        self,
        user_id: str,
        lookback_days: int = 30,
    ) -> Dict[str, Any]:
        """Analyze a user's response patterns for personalization."""
        user_responses = [
            r for r in self._responses.values()
            if r.user_id == user_id
        ]
        
        if not user_responses:
            return {"pattern": "no_data", "recommendations": []}
        
        # Analyze decision patterns
        decisions = [r.decision for r in user_responses]
        cancellation_rate = decisions.count(UserDecision.CANCEL) / len(decisions)
        proceed_anyway_rate = decisions.count(UserDecision.PROCEED_ANYWAY) / len(decisions)
        
        # Analyze response times
        response_times = [r.time_spent_seconds for r in user_responses]
        avg_response_time = sum(response_times) / len(response_times) if response_times else 0
        
        pattern = {
            "total_warnings": len(user_responses),
            "cancellation_rate": cancellation_rate,
            "proceed_anyway_rate": proceed_anyway_rate,
            "average_response_time_seconds": avg_response_time,
            "pattern_type": "cautious" if cancellation_rate > 0.5 else "risk_taker",
        }
        
        # Generate recommendations
        recommendations = []
        if proceed_anyway_rate > 0.3:
            recommendations.append(
                "User often ignores warnings - consider stronger interventions"
            )
        if avg_response_time < 5:
            recommendations.append(
                "User responds very quickly - may not be reading warnings fully"
            )
        
        pattern["recommendations"] = recommendations
        
        return pattern
