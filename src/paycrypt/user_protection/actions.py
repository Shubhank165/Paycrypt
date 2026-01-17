"""
Safety Action Manager.

Manages user-facing safety actions including confirm, delay, block, 
report, and follow-up. Determines appropriate actions based on risk
level and user context.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from uuid import uuid4

from paycrypt.core.logging import get_logger
from paycrypt.user_protection.models import (
    CommunicationChannel,
    LiteracyLevel,
    SafetyAction,
    SafetyActionType,
    SafetyLevel,
    ScamType,
    UserSafetyContext,
)

logger = get_logger(__name__)


@dataclass
class ActionRule:
    """Rule for determining when to apply an action."""
    
    action_type: SafetyActionType
    min_risk_score: float = 0.0
    max_risk_score: float = 1.0
    required_safety_level: Optional[SafetyLevel] = None
    scam_types: List[ScamType] = field(default_factory=list)
    min_amount: float = 0.0
    requires_new_recipient: bool = False
    priority: int = 5


class SafetyActionManager:
    """
    Manages safety actions for user protection.
    
    Determines appropriate actions based on:
    - Risk score and safety level
    - Transaction characteristics
    - User context and preferences
    - Scam type patterns
    """
    
    # Action templates for different scenarios
    ACTION_TEMPLATES: Dict[SafetyActionType, Dict[str, Any]] = {
        SafetyActionType.PROCEED: {
            "title": "Continue with Payment",
            "description": "This payment looks safe. You can proceed.",
            "button_text": "Continue",
            "requires_confirmation": False,
        },
        SafetyActionType.CONFIRM: {
            "title": "Please Confirm",
            "description": "We want to make sure this payment is from you.",
            "button_text": "Yes, It's Me",
            "requires_confirmation": True,
        },
        SafetyActionType.DELAY: {
            "title": "Take a Moment",
            "description": "For your safety, we're holding this payment briefly. This gives you time to be sure.",
            "button_text": "I Understand",
            "requires_confirmation": True,
            "timeout_seconds": 300,  # 5 minutes
        },
        SafetyActionType.BLOCK: {
            "title": "Payment Stopped",
            "description": "We've stopped this payment to protect you. We noticed signs of a possible scam.",
            "button_text": "View Details",
            "requires_confirmation": False,
            "is_reversible": False,
        },
        SafetyActionType.EDUCATE: {
            "title": "Learn About This Scam",
            "description": "This looks similar to a common scam. Tap to learn how to protect yourself.",
            "button_text": "Learn More",
            "requires_confirmation": False,
        },
        SafetyActionType.WARN: {
            "title": "⚠️ Warning",
            "description": "We've noticed something concerning about this payment.",
            "button_text": "I Understand the Risk",
            "requires_confirmation": True,
        },
        SafetyActionType.VERIFY_IDENTITY: {
            "title": "Confirm Your Identity",
            "description": "For your protection, please verify it's really you.",
            "button_text": "Verify Now",
            "requires_confirmation": True,
        },
        SafetyActionType.VERIFY_RECIPIENT: {
            "title": "Verify Recipient",
            "description": "Please confirm you know and trust the person you're sending money to.",
            "button_text": "I Know This Person",
            "requires_confirmation": True,
        },
        SafetyActionType.REPORT: {
            "title": "Report This",
            "description": "If this was a scam attempt, reporting helps protect others.",
            "button_text": "Report Scam",
            "requires_confirmation": False,
        },
        SafetyActionType.FOLLOW_UP: {
            "title": "We'll Check In",
            "description": "We'll contact you soon to make sure everything is okay.",
            "button_text": "Okay",
            "requires_confirmation": False,
        },
        SafetyActionType.ESCALATE: {
            "title": "Talk to Someone",
            "description": "A real person is available to help you right now.",
            "button_text": "Get Help Now",
            "requires_confirmation": False,
        },
        SafetyActionType.MONITOR: {
            "title": "Extra Protection Added",
            "description": "We're keeping a closer eye on your account for the next few days.",
            "button_text": "Got It",
            "requires_confirmation": False,
        },
    }
    
    # Default action rules based on safety levels
    DEFAULT_RULES: List[ActionRule] = [
        # Safe transactions
        ActionRule(
            action_type=SafetyActionType.PROCEED,
            max_risk_score=0.3,
            required_safety_level=SafetyLevel.SAFE,
            priority=1,
        ),
        # Check level - simple confirmation
        ActionRule(
            action_type=SafetyActionType.CONFIRM,
            min_risk_score=0.3,
            max_risk_score=0.5,
            required_safety_level=SafetyLevel.CHECK,
            priority=2,
        ),
        # Caution level - verify recipient for new recipients
        ActionRule(
            action_type=SafetyActionType.VERIFY_RECIPIENT,
            min_risk_score=0.4,
            max_risk_score=0.6,
            requires_new_recipient=True,
            priority=2,
        ),
        # Warning level - delay + education
        ActionRule(
            action_type=SafetyActionType.DELAY,
            min_risk_score=0.6,
            max_risk_score=0.8,
            required_safety_level=SafetyLevel.WARNING,
            priority=1,
        ),
        ActionRule(
            action_type=SafetyActionType.WARN,
            min_risk_score=0.6,
            max_risk_score=0.8,
            priority=2,
        ),
        ActionRule(
            action_type=SafetyActionType.EDUCATE,
            min_risk_score=0.5,
            max_risk_score=0.8,
            scam_types=[
                ScamType.ROMANCE_SCAM,
                ScamType.INVESTMENT_SCAM,
                ScamType.IMPERSONATION_SCAM,
            ],
            priority=3,
        ),
        # Danger level - block + escalate
        ActionRule(
            action_type=SafetyActionType.BLOCK,
            min_risk_score=0.8,
            required_safety_level=SafetyLevel.DANGER,
            priority=1,
        ),
        ActionRule(
            action_type=SafetyActionType.ESCALATE,
            min_risk_score=0.85,
            priority=2,
        ),
        # Large amounts - extra verification
        ActionRule(
            action_type=SafetyActionType.VERIFY_IDENTITY,
            min_risk_score=0.5,
            min_amount=5000,
            priority=2,
        ),
        # Follow-up for concerning patterns
        ActionRule(
            action_type=SafetyActionType.FOLLOW_UP,
            min_risk_score=0.6,
            max_risk_score=0.8,
            priority=4,
        ),
        # Monitoring for medium risk
        ActionRule(
            action_type=SafetyActionType.MONITOR,
            min_risk_score=0.5,
            max_risk_score=0.7,
            priority=5,
        ),
    ]
    
    def __init__(
        self,
        custom_rules: Optional[List[ActionRule]] = None,
        enable_auto_block: bool = True,
        block_threshold: float = 0.9,
    ) -> None:
        """Initialize the safety action manager."""
        self.rules = custom_rules or self.DEFAULT_RULES.copy()
        self.enable_auto_block = enable_auto_block
        self.block_threshold = block_threshold
        
        # Action execution tracking
        self._pending_actions: Dict[str, List[SafetyAction]] = {}
        self._executed_actions: Dict[str, List[SafetyAction]] = {}
        
        logger.info(
            "safety_action_manager_initialized",
            num_rules=len(self.rules),
            auto_block=enable_auto_block,
            block_threshold=block_threshold,
        )
    
    async def determine_actions(
        self,
        transaction_id: str,
        risk_score: float,
        safety_level: SafetyLevel,
        amount: float,
        user_context: Optional[UserSafetyContext] = None,
        scam_type: Optional[ScamType] = None,
        is_new_recipient: bool = False,
    ) -> List[SafetyAction]:
        """
        Determine appropriate safety actions for a transaction.
        
        Returns a prioritized list of actions to take.
        """
        applicable_actions: List[SafetyAction] = []
        
        for rule in self.rules:
            if self._rule_matches(
                rule=rule,
                risk_score=risk_score,
                safety_level=safety_level,
                amount=amount,
                scam_type=scam_type,
                is_new_recipient=is_new_recipient,
            ):
                action = self._create_action(
                    action_type=rule.action_type,
                    priority=rule.priority,
                    user_context=user_context,
                    scam_type=scam_type,
                    amount=amount,
                )
                applicable_actions.append(action)
        
        # Sort by priority (lower number = higher priority)
        applicable_actions.sort(key=lambda a: a.priority)
        
        # Remove duplicates (keep highest priority)
        seen_types = set()
        unique_actions = []
        for action in applicable_actions:
            if action.action_type not in seen_types:
                seen_types.add(action.action_type)
                unique_actions.append(action)
        
        # Apply user preferences
        if user_context:
            unique_actions = self._apply_user_preferences(
                actions=unique_actions,
                user_context=user_context,
                amount=amount,
            )
        
        # Store pending actions
        self._pending_actions[transaction_id] = unique_actions
        
        logger.info(
            "actions_determined",
            transaction_id=transaction_id,
            num_actions=len(unique_actions),
            primary_action=unique_actions[0].action_type.value if unique_actions else None,
        )
        
        return unique_actions
    
    def _rule_matches(
        self,
        rule: ActionRule,
        risk_score: float,
        safety_level: SafetyLevel,
        amount: float,
        scam_type: Optional[ScamType],
        is_new_recipient: bool,
    ) -> bool:
        """Check if a rule matches the current context."""
        # Check risk score range
        if not (rule.min_risk_score <= risk_score <= rule.max_risk_score):
            return False
        
        # Check safety level if required
        if rule.required_safety_level and safety_level != rule.required_safety_level:
            return False
        
        # Check scam type if specified
        if rule.scam_types and scam_type not in rule.scam_types:
            return False
        
        # Check amount threshold
        if rule.min_amount > 0 and amount < rule.min_amount:
            return False
        
        # Check new recipient requirement
        if rule.requires_new_recipient and not is_new_recipient:
            return False
        
        return True
    
    def _create_action(
        self,
        action_type: SafetyActionType,
        priority: int,
        user_context: Optional[UserSafetyContext] = None,
        scam_type: Optional[ScamType] = None,
        amount: float = 0.0,
    ) -> SafetyAction:
        """Create a safety action with appropriate content."""
        template = self.ACTION_TEMPLATES.get(action_type, {})
        
        # Get literacy-appropriate content
        title = template.get("title", action_type.value.replace("_", " ").title())
        description = template.get("description", "")
        
        # Customize based on context
        if user_context and user_context.literacy_level == LiteracyLevel.BASIC:
            description = self._simplify_text(description)
        
        # Add scam-specific context
        if scam_type and action_type == SafetyActionType.EDUCATE:
            description = self._get_scam_description(scam_type)
        
        # Create action
        return SafetyAction(
            action_id=str(uuid4()),
            action_type=action_type,
            priority=priority,
            title=title,
            description=description,
            button_text=template.get("button_text", "Continue"),
            is_reversible=template.get("is_reversible", True),
            requires_confirmation=template.get("requires_confirmation", False),
            timeout_seconds=template.get("timeout_seconds"),
            metadata={
                "scam_type": scam_type.value if scam_type else None,
                "amount": amount,
            },
        )
    
    def _apply_user_preferences(
        self,
        actions: List[SafetyAction],
        user_context: UserSafetyContext,
        amount: float,
    ) -> List[SafetyAction]:
        """Modify actions based on user preferences."""
        filtered = []
        
        for action in actions:
            # Skip delay if user disabled it for smaller amounts
            if action.action_type == SafetyActionType.DELAY:
                if not user_context.enable_delay_for_large_transactions:
                    continue
                if amount < user_context.large_transaction_threshold:
                    continue
            
            # Skip proactive warnings if user disabled them
            if action.action_type == SafetyActionType.WARN:
                if not user_context.enable_proactive_warnings:
                    continue
            
            filtered.append(action)
        
        return filtered if filtered else actions[:1]  # Always return at least one action
    
    def _simplify_text(self, text: str) -> str:
        """Simplify text for basic literacy level."""
        # Simple word replacements
        replacements = {
            "transaction": "payment",
            "recipient": "person you're paying",
            "verification": "check",
            "fraudulent": "fake",
            "suspicious": "strange",
            "concerning": "worrying",
            "unauthorized": "not allowed",
        }
        
        result = text.lower()
        for complex_word, simple_word in replacements.items():
            result = result.replace(complex_word, simple_word)
        
        return result.capitalize()
    
    def _get_scam_description(self, scam_type: ScamType) -> str:
        """Get user-friendly description of scam type."""
        descriptions = {
            ScamType.ROMANCE_SCAM: (
                "Someone you met online might be trying to trick you into "
                "sending money. Real love doesn't ask for money."
            ),
            ScamType.INVESTMENT_SCAM: (
                "This might be a fake investment. If it sounds too good "
                "to be true, it probably is."
            ),
            ScamType.TECH_SUPPORT_SCAM: (
                "Someone pretending to be tech support might be trying to "
                "steal from you. Real companies don't call you first."
            ),
            ScamType.IMPERSONATION_SCAM: (
                "Someone might be pretending to be a person or company you trust. "
                "Always verify by calling them directly."
            ),
            ScamType.LOTTERY_SCAM: (
                "You can't win a lottery you didn't enter. "
                "This is likely a scam to steal your money."
            ),
            ScamType.ADVANCE_FEE_SCAM: (
                "If you have to pay money to get money, it's probably a scam. "
                "Don't pay fees upfront."
            ),
            ScamType.PHISHING: (
                "Someone might be trying to steal your login information. "
                "Never share passwords or codes."
            ),
            ScamType.MONEY_MULE: (
                "You might be unknowingly helping criminals move stolen money. "
                "This is illegal and could get you in trouble."
            ),
            ScamType.PURCHASE_SCAM: (
                "The item you're buying might not exist. "
                "Only buy from trusted sellers."
            ),
            ScamType.JOB_SCAM: (
                "This job offer might be fake. Real jobs don't ask you to "
                "pay money or share bank details upfront."
            ),
        }
        
        return descriptions.get(
            scam_type,
            "This payment has signs of a possible scam. Please be careful."
        )
    
    async def execute_action(
        self,
        transaction_id: str,
        action: SafetyAction,
        user_context: Optional[UserSafetyContext] = None,
    ) -> Dict[str, Any]:
        """Execute a safety action."""
        logger.info(
            "executing_action",
            transaction_id=transaction_id,
            action_type=action.action_type.value,
        )
        
        result = {
            "action_id": action.action_id,
            "action_type": action.action_type.value,
            "executed_at": datetime.utcnow().isoformat(),
            "success": True,
        }
        
        # Track executed action
        if transaction_id not in self._executed_actions:
            self._executed_actions[transaction_id] = []
        self._executed_actions[transaction_id].append(action)
        
        # Action-specific execution
        if action.action_type == SafetyActionType.BLOCK:
            result["blocked"] = True
            result["can_appeal"] = action.is_reversible
        
        elif action.action_type == SafetyActionType.DELAY:
            result["delayed_until"] = (
                datetime.utcnow() + timedelta(seconds=action.timeout_seconds or 300)
            ).isoformat()
        
        elif action.action_type == SafetyActionType.FOLLOW_UP:
            result["follow_up_scheduled"] = True
            result["follow_up_time"] = (
                datetime.utcnow() + timedelta(hours=24)
            ).isoformat()
            result["channel"] = (
                user_context.preferred_channel.value 
                if user_context 
                else CommunicationChannel.IN_APP.value
            )
        
        elif action.action_type == SafetyActionType.ESCALATE:
            result["escalated"] = True
            result["agent_available"] = True
            result["estimated_wait_minutes"] = 2
        
        return result
    
    async def get_pending_actions(
        self,
        transaction_id: str,
    ) -> List[SafetyAction]:
        """Get pending actions for a transaction."""
        return self._pending_actions.get(transaction_id, [])
    
    async def get_executed_actions(
        self,
        transaction_id: str,
    ) -> List[SafetyAction]:
        """Get executed actions for a transaction."""
        return self._executed_actions.get(transaction_id, [])
    
    def get_primary_action(
        self,
        actions: List[SafetyAction],
    ) -> Optional[SafetyActionType]:
        """Get the highest priority action type."""
        if not actions:
            return None
        return actions[0].action_type
