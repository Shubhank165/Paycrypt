"""
Voice-Grade Explainer.

Generates explanations optimized for voice delivery and low-literacy users.
Creates simple, clear messages that can be spoken aloud or read easily.

Principles:
- Use simple words (grade 6 reading level or lower)
- Keep sentences short (under 15 words)
- Be conversational, not technical
- Focus on what matters to the user
- Provide clear next steps
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from paycrypt.core.logging import get_logger
from paycrypt.user_protection.models import (
    LiteracyLevel,
    SafetyActionType,
    SafetyLevel,
    ScamType,
    VoiceExplanation,
)

logger = get_logger(__name__)


@dataclass
class ExplanationTemplate:
    """Template for generating explanations."""
    
    safety_level: SafetyLevel
    short_templates: List[str] = field(default_factory=list)
    spoken_templates: List[str] = field(default_factory=list)
    detailed_templates: List[str] = field(default_factory=list)


class VoiceGradeExplainer:
    """
    Generates voice-grade, low-literacy-safe explanations.
    
    Features:
    - Multiple reading levels (basic, standard, detailed)
    - Voice-optimized phrasing with pause points
    - Scam-type-specific explanations
    - Personalized based on user context
    - Multi-language ready
    """
    
    # Reading level targets
    READING_LEVELS = {
        LiteracyLevel.BASIC: "grade_3",      # ~8 years old
        LiteracyLevel.STANDARD: "grade_6",   # ~11 years old
        LiteracyLevel.DETAILED: "grade_9",   # ~14 years old
    }
    
    # Maximum word counts
    MAX_WORDS = {
        "short": 20,
        "spoken": 60,
        "detailed": 150,
    }
    
    # Simple word replacements for low-literacy
    SIMPLE_WORDS = {
        "transaction": "payment",
        "fraudulent": "fake",
        "suspicious": "strange",
        "unauthorized": "not allowed",
        "verification": "check",
        "recipient": "person",
        "merchant": "store",
        "authentication": "login check",
        "credentials": "password",
        "malicious": "harmful",
        "compromise": "steal",
        "legitimate": "real",
        "terminate": "stop",
        "immediately": "now",
        "subsequently": "then",
        "approximately": "about",
        "insufficient": "not enough",
        "discrepancy": "problem",
        "anomaly": "something unusual",
        "deviation": "change",
        "threshold": "limit",
        "velocity": "speed",
        "geolocation": "location",
        "jurisdiction": "area",
        "regulatory": "rule",
        "compliance": "following rules",
    }
    
    # Safety level messages
    LEVEL_MESSAGES = {
        SafetyLevel.SAFE: {
            "headline": "Looks Good",
            "short": "This payment looks safe. You can continue.",
            "spoken": (
                "Good news. We checked this payment and it looks safe. "
                "You can go ahead with it."
            ),
            "tone": "friendly",
        },
        SafetyLevel.CHECK: {
            "headline": "Quick Check",
            "short": "We need to make sure this payment is from you.",
            "spoken": (
                "Before we continue, we just want to make sure this is really you. "
                "It only takes a moment."
            ),
            "tone": "calm",
        },
        SafetyLevel.CAUTION: {
            "headline": "Be Careful",
            "short": "Take a moment to check this payment is right.",
            "spoken": (
                "We want you to be careful here. Something about this payment "
                "seems a little unusual. Please take a moment to make sure "
                "everything is correct."
            ),
            "tone": "calm_concerned",
        },
        SafetyLevel.WARNING: {
            "headline": "Warning",
            "short": "We're worried about this payment. Please stop and read this.",
            "spoken": (
                "We need to warn you. This payment has signs of a possible scam. "
                "People have lost money to payments like this. Please stop and "
                "think carefully before you continue."
            ),
            "tone": "serious",
        },
        SafetyLevel.DANGER: {
            "headline": "High Risk",
            "short": "This payment is very risky. We strongly suggest you stop.",
            "spoken": (
                "We are very concerned about this payment. It matches patterns "
                "of scams that have hurt many people. We strongly suggest you "
                "do not continue. If someone is pressuring you to send this money, "
                "that is a sign of a scam."
            ),
            "tone": "urgent",
        },
        SafetyLevel.BLOCKED: {
            "headline": "Stopped",
            "short": "We stopped this payment to protect you.",
            "spoken": (
                "We have stopped this payment to keep you safe. We believe "
                "this is a scam. Your money is safe. If you believe this is "
                "a mistake, you can contact us for help."
            ),
            "tone": "calm_reassuring",
        },
    }
    
    # Scam-specific explanations
    SCAM_EXPLANATIONS = {
        ScamType.ROMANCE_SCAM: {
            "what_it_is": (
                "Romance scams happen when someone you met online asks for money. "
                "They pretend to love you but only want your money."
            ),
            "warning_signs": [
                "You've never met this person face to face",
                "They say they love you very quickly",
                "They always have a reason they can't video call",
                "They ask for money for emergencies or travel",
            ],
            "advice": "Real love doesn't ask for money. Never send money to someone you haven't met in person.",
        },
        ScamType.INVESTMENT_SCAM: {
            "what_it_is": (
                "Investment scams promise big returns with little risk. "
                "They might talk about crypto, forex, or secret investments."
            ),
            "warning_signs": [
                "They promise huge profits with no risk",
                "They pressure you to invest quickly",
                "You can't easily get your money back",
                "It's not registered with financial authorities",
            ],
            "advice": "If it sounds too good to be true, it is. Never invest money you can't afford to lose.",
        },
        ScamType.TECH_SUPPORT_SCAM: {
            "what_it_is": (
                "Tech support scams are when someone calls saying your computer "
                "has a problem and asks for money to fix it."
            ),
            "warning_signs": [
                "Someone calls you about computer problems",
                "They ask you to install software",
                "They ask for remote access to your computer",
                "They ask for payment in gift cards",
            ],
            "advice": "Real tech companies don't call you first. Hang up and call the company directly.",
        },
        ScamType.IMPERSONATION_SCAM: {
            "what_it_is": (
                "Impersonation scams are when someone pretends to be a person "
                "or company you trust, like your bank or the government."
            ),
            "warning_signs": [
                "They contact you out of the blue",
                "They create urgency or fear",
                "They ask you to pay in unusual ways",
                "The contact details don't match official ones",
            ],
            "advice": "Always verify by calling the official number yourself. Never use a number they give you.",
        },
        ScamType.MONEY_MULE: {
            "what_it_is": (
                "Money mule scams trick you into moving stolen money. "
                "This is illegal and you could go to jail."
            ),
            "warning_signs": [
                "A job asks you to receive and send money",
                "Someone wants to send money through your account",
                "You're asked to buy gift cards for someone else",
                "The money comes from unknown sources",
            ],
            "advice": "Never let others use your bank account. If it feels wrong, it probably is.",
        },
    }
    
    # Risk factor explanations (simple language)
    RISK_FACTOR_EXPLANATIONS = {
        "high_amount": "This is a lot of money - more than you usually send.",
        "new_recipient": "You've never sent money to this person before.",
        "unusual_time": "You don't usually make payments at this time.",
        "foreign_country": "This money is going to another country.",
        "unusual_device": "This payment is from a device we don't recognize.",
        "rapid_transactions": "You're making several payments very quickly.",
        "unusual_merchant": "You've never used this store before.",
        "high_risk_category": "This type of payment has higher risk.",
        "velocity_spike": "You're spending much faster than usual.",
        "pattern_match": "This looks similar to known scam patterns.",
    }
    
    def __init__(
        self,
        default_literacy_level: LiteracyLevel = LiteracyLevel.STANDARD,
        default_language: str = "en",
    ) -> None:
        """Initialize the voice-grade explainer."""
        self.default_literacy_level = default_literacy_level
        self.default_language = default_language
        
        logger.info(
            "voice_explainer_initialized",
            default_literacy_level=default_literacy_level.value,
        )
    
    async def generate_explanation(
        self,
        transaction_id: str,
        safety_level: SafetyLevel,
        risk_score: float,
        risk_factors: List[str],
        amount: float,
        scam_type: Optional[ScamType] = None,
        literacy_level: Optional[LiteracyLevel] = None,
        language: str = "en",
    ) -> VoiceExplanation:
        """
        Generate a voice-grade explanation for a transaction.
        
        Returns an explanation optimized for voice delivery and
        accessible to users with varying literacy levels.
        """
        literacy = literacy_level or self.default_literacy_level
        
        # Get base messages for this safety level
        level_msgs = self.LEVEL_MESSAGES.get(safety_level, self.LEVEL_MESSAGES[SafetyLevel.CAUTION])
        
        # Generate short message (SMS/voice greeting)
        short_message = self._generate_short_message(
            safety_level=safety_level,
            amount=amount,
            scam_type=scam_type,
            literacy_level=literacy,
        )
        
        # Generate spoken message (30-second voice explanation)
        spoken_message = self._generate_spoken_message(
            safety_level=safety_level,
            risk_factors=risk_factors,
            amount=amount,
            scam_type=scam_type,
            literacy_level=literacy,
        )
        
        # Generate detailed message (in-app display)
        detailed_message = self._generate_detailed_message(
            safety_level=safety_level,
            risk_factors=risk_factors,
            amount=amount,
            scam_type=scam_type,
            literacy_level=literacy,
        )
        
        # Determine recommended actions
        recommended_actions = self._get_recommended_actions(safety_level)
        
        # Calculate pause points for voice reading
        pause_points = self._calculate_pause_points(spoken_message)
        
        explanation = VoiceExplanation(
            explanation_id=str(uuid4()),
            transaction_id=transaction_id,
            short_message=short_message,
            spoken_message=spoken_message,
            detailed_message=detailed_message,
            reading_level=self.READING_LEVELS[literacy],
            languages_available=[language],
            suggested_tone=level_msgs.get("tone", "calm"),
            pause_points=pause_points,
            safety_level=safety_level,
            recommended_actions=recommended_actions,
        )
        
        logger.info(
            "explanation_generated",
            transaction_id=transaction_id,
            safety_level=safety_level.value,
            literacy_level=literacy.value,
            short_words=len(short_message.split()),
            spoken_words=len(spoken_message.split()),
        )
        
        return explanation
    
    def _generate_short_message(
        self,
        safety_level: SafetyLevel,
        amount: float,
        scam_type: Optional[ScamType],
        literacy_level: LiteracyLevel,
    ) -> str:
        """Generate a very short message (SMS/voice greeting)."""
        level_msgs = self.LEVEL_MESSAGES.get(safety_level, self.LEVEL_MESSAGES[SafetyLevel.CAUTION])
        base_message = level_msgs.get("short", "Please check this payment.")
        
        # Format amount in a friendly way
        if amount >= 1000:
            amount_str = f"${amount:,.0f}"
        else:
            amount_str = f"${amount:.2f}"
        
        # Add scam type context for high-risk
        if scam_type and safety_level in [SafetyLevel.WARNING, SafetyLevel.DANGER]:
            scam_name = scam_type.value.replace("_", " ").title()
            base_message = f"This looks like a {scam_name}. {base_message}"
        
        # Simplify for basic literacy
        if literacy_level == LiteracyLevel.BASIC:
            base_message = self._simplify_text(base_message)
        
        # Ensure we're under word limit
        words = base_message.split()
        if len(words) > self.MAX_WORDS["short"]:
            base_message = " ".join(words[:self.MAX_WORDS["short"]]) + "..."
        
        return base_message
    
    def _generate_spoken_message(
        self,
        safety_level: SafetyLevel,
        risk_factors: List[str],
        amount: float,
        scam_type: Optional[ScamType],
        literacy_level: LiteracyLevel,
    ) -> str:
        """Generate a message optimized for spoken delivery (~30 seconds)."""
        parts = []
        
        # Opening based on safety level
        level_msgs = self.LEVEL_MESSAGES.get(safety_level, self.LEVEL_MESSAGES[SafetyLevel.CAUTION])
        parts.append(level_msgs.get("spoken", ""))
        
        # Explain what we noticed (up to 3 factors)
        if risk_factors:
            parts.append("Here's what we noticed.")
            for factor in risk_factors[:3]:
                explanation = self.RISK_FACTOR_EXPLANATIONS.get(
                    factor,
                    f"We noticed something about {factor.replace('_', ' ')}."
                )
                parts.append(explanation)
        
        # Add scam-specific context
        if scam_type and scam_type in self.SCAM_EXPLANATIONS:
            advice = self.SCAM_EXPLANATIONS[scam_type].get("advice", "")
            if advice:
                parts.append(advice)
        
        # Closing with next step
        if safety_level == SafetyLevel.SAFE:
            parts.append("You can continue with your payment.")
        elif safety_level in [SafetyLevel.CHECK, SafetyLevel.CAUTION]:
            parts.append("Please take a moment to check everything is right.")
        elif safety_level == SafetyLevel.WARNING:
            parts.append("We suggest you stop and think carefully before continuing.")
        elif safety_level in [SafetyLevel.DANGER, SafetyLevel.BLOCKED]:
            parts.append("Please do not continue with this payment.")
        
        message = " ".join(parts)
        
        # Simplify for basic literacy
        if literacy_level == LiteracyLevel.BASIC:
            message = self._simplify_text(message)
        
        # Ensure we're under word limit
        words = message.split()
        if len(words) > self.MAX_WORDS["spoken"]:
            message = " ".join(words[:self.MAX_WORDS["spoken"]]) + "..."
        
        return message
    
    def _generate_detailed_message(
        self,
        safety_level: SafetyLevel,
        risk_factors: List[str],
        amount: float,
        scam_type: Optional[ScamType],
        literacy_level: LiteracyLevel,
    ) -> str:
        """Generate a detailed message for in-app display."""
        sections = []
        
        # Header
        level_msgs = self.LEVEL_MESSAGES.get(safety_level, self.LEVEL_MESSAGES[SafetyLevel.CAUTION])
        sections.append(f"**{level_msgs.get('headline', 'Notice')}**")
        sections.append("")
        sections.append(level_msgs.get("spoken", ""))
        sections.append("")
        
        # What we noticed
        if risk_factors:
            sections.append("**What We Noticed:**")
            for factor in risk_factors:
                explanation = self.RISK_FACTOR_EXPLANATIONS.get(
                    factor,
                    f"• Something unusual about {factor.replace('_', ' ')}"
                )
                sections.append(f"• {explanation}")
            sections.append("")
        
        # Scam information
        if scam_type and scam_type in self.SCAM_EXPLANATIONS:
            scam_info = self.SCAM_EXPLANATIONS[scam_type]
            scam_name = scam_type.value.replace("_", " ").title()
            
            sections.append(f"**About {scam_name}s:**")
            sections.append(scam_info.get("what_it_is", ""))
            sections.append("")
            
            if "warning_signs" in scam_info:
                sections.append("**Warning Signs:**")
                for sign in scam_info["warning_signs"]:
                    sections.append(f"• {sign}")
                sections.append("")
            
            if "advice" in scam_info:
                sections.append("**Our Advice:**")
                sections.append(scam_info["advice"])
                sections.append("")
        
        # What to do next
        sections.append("**What You Can Do:**")
        if safety_level == SafetyLevel.SAFE:
            sections.append("• Continue with your payment")
        elif safety_level in [SafetyLevel.CHECK, SafetyLevel.CAUTION]:
            sections.append("• Double-check the payment details")
            sections.append("• Make sure you know who you're paying")
            sections.append("• Contact us if something seems wrong")
        elif safety_level == SafetyLevel.WARNING:
            sections.append("• Stop and think before continuing")
            sections.append("• Talk to someone you trust about this")
            sections.append("• Call us if you need help")
        else:
            sections.append("• Do not continue with this payment")
            sections.append("• If someone is pressuring you, that's a warning sign")
            sections.append("• Contact us immediately if you need help")
        
        message = "\n".join(sections)
        
        # Simplify for basic literacy
        if literacy_level == LiteracyLevel.BASIC:
            message = self._simplify_text(message)
        
        return message
    
    def _simplify_text(self, text: str) -> str:
        """Simplify text for low-literacy users."""
        result = text
        
        # Replace complex words with simple ones
        for complex_word, simple_word in self.SIMPLE_WORDS.items():
            # Case-insensitive replacement
            pattern = re.compile(re.escape(complex_word), re.IGNORECASE)
            result = pattern.sub(simple_word, result)
        
        # Shorten very long sentences
        sentences = result.split(". ")
        simplified_sentences = []
        
        for sentence in sentences:
            words = sentence.split()
            if len(words) > 15:
                # Break into shorter chunks
                chunks = []
                current_chunk = []
                for word in words:
                    current_chunk.append(word)
                    if len(current_chunk) >= 12 and word.endswith((",", "and", "or", "but")):
                        chunks.append(" ".join(current_chunk))
                        current_chunk = []
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                simplified_sentences.extend(chunks)
            else:
                simplified_sentences.append(sentence)
        
        return ". ".join(simplified_sentences)
    
    def _get_recommended_actions(
        self,
        safety_level: SafetyLevel,
    ) -> List[SafetyActionType]:
        """Get recommended actions for a safety level."""
        actions_map = {
            SafetyLevel.SAFE: [SafetyActionType.PROCEED],
            SafetyLevel.CHECK: [SafetyActionType.CONFIRM],
            SafetyLevel.CAUTION: [
                SafetyActionType.CONFIRM,
                SafetyActionType.VERIFY_RECIPIENT,
            ],
            SafetyLevel.WARNING: [
                SafetyActionType.DELAY,
                SafetyActionType.WARN,
                SafetyActionType.EDUCATE,
            ],
            SafetyLevel.DANGER: [
                SafetyActionType.BLOCK,
                SafetyActionType.ESCALATE,
                SafetyActionType.REPORT,
            ],
            SafetyLevel.BLOCKED: [
                SafetyActionType.REPORT,
                SafetyActionType.ESCALATE,
            ],
        }
        
        return actions_map.get(safety_level, [SafetyActionType.CONFIRM])
    
    def _calculate_pause_points(self, text: str) -> List[int]:
        """Calculate optimal pause points for voice reading."""
        pause_points = []
        
        # Pause after periods
        for i, char in enumerate(text):
            if char in ".!?":
                pause_points.append(i)
            elif char == "," and i > 0:
                # Shorter pause after commas
                pause_points.append(i)
        
        return pause_points
    
    def get_scam_education_content(
        self,
        scam_type: ScamType,
        literacy_level: LiteracyLevel = LiteracyLevel.STANDARD,
    ) -> Dict[str, Any]:
        """Get educational content about a specific scam type."""
        if scam_type not in self.SCAM_EXPLANATIONS:
            return {
                "title": "About Scams",
                "content": "Be careful with payments to people you don't know well.",
                "tips": ["Never send money to strangers", "If it seems too good to be true, it is"],
            }
        
        scam_info = self.SCAM_EXPLANATIONS[scam_type]
        scam_name = scam_type.value.replace("_", " ").title()
        
        content = {
            "title": f"What is a {scam_name}?",
            "content": scam_info.get("what_it_is", ""),
            "warning_signs": scam_info.get("warning_signs", []),
            "advice": scam_info.get("advice", ""),
            "tips": [
                "Never feel rushed to send money",
                "Talk to someone you trust before sending large amounts",
                "If you're unsure, stop and contact your bank",
            ],
        }
        
        # Simplify for basic literacy
        if literacy_level == LiteracyLevel.BASIC:
            content["content"] = self._simplify_text(content["content"])
            content["advice"] = self._simplify_text(content["advice"])
        
        return content
