"""
Safety Signal Translator.

Translates technical fraud intelligence into human-understandable
safety signals. Bridges the gap between machine risk scores and
user-friendly safety guidance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from paycrypt.core.logging import get_logger
from paycrypt.user_protection.models import (
    LiteracyLevel,
    SafetyLevel,
    SafetySignal,
    ScamType,
    TransactionSafetyAnalysis,
)

logger = get_logger(__name__)


@dataclass
class RiskIndicator:
    """A single risk indicator with translation."""
    
    technical_name: str
    contribution_score: float
    user_friendly_name: str
    user_friendly_explanation: str
    severity: str  # low, medium, high, critical


class SafetySignalTranslator:
    """
    Translates fraud detection outputs to user-friendly safety signals.
    
    This component transforms:
    - Risk scores → Safety levels
    - Feature contributions → Human explanations  
    - Fraud patterns → Scam type identifications
    - Technical alerts → User-friendly warnings
    """
    
    # Risk score to safety level mapping
    SAFETY_THRESHOLDS = {
        SafetyLevel.SAFE: (0.0, 0.3),
        SafetyLevel.CHECK: (0.3, 0.45),
        SafetyLevel.CAUTION: (0.45, 0.6),
        SafetyLevel.WARNING: (0.6, 0.8),
        SafetyLevel.DANGER: (0.8, 0.95),
        SafetyLevel.BLOCKED: (0.95, 1.0),
    }
    
    # Headlines for each safety level
    HEADLINES = {
        SafetyLevel.SAFE: "All Good ✓",
        SafetyLevel.CHECK: "Quick Check",
        SafetyLevel.CAUTION: "Please Check",
        SafetyLevel.WARNING: "⚠️ Warning",
        SafetyLevel.DANGER: "🚨 High Risk",
        SafetyLevel.BLOCKED: "🛑 Stopped",
    }
    
    # Summaries for each safety level
    SUMMARIES = {
        SafetyLevel.SAFE: "This payment looks normal and safe.",
        SafetyLevel.CHECK: "We want to verify this is really you.",
        SafetyLevel.CAUTION: "Something about this payment needs attention.",
        SafetyLevel.WARNING: "This payment has signs of a possible scam.",
        SafetyLevel.DANGER: "This payment is very risky - we strongly advise against it.",
        SafetyLevel.BLOCKED: "We stopped this payment to protect you.",
    }
    
    # Feature name translations
    FEATURE_TRANSLATIONS: Dict[str, Dict[str, str]] = {
        "amount": {
            "name": "Payment Amount",
            "high": "This is much more than you usually send.",
            "explanation": "The amount is unusual for your typical payments.",
        },
        "merchant_id_hash": {
            "name": "Seller",
            "high": "You've never paid this seller before.",
            "explanation": "This is a new seller you haven't used before.",
        },
        "customer_avg_transaction_amount_7d": {
            "name": "Spending Pattern",
            "high": "This is way more than your average payment this week.",
            "explanation": "This amount is unusual compared to your recent spending.",
        },
        "velocity_last_hour": {
            "name": "Payment Speed",
            "high": "You're making many payments very quickly.",
            "explanation": "Multiple payments in a short time can be a fraud sign.",
        },
        "is_international": {
            "name": "Location",
            "high": "This money is going to another country.",
            "explanation": "International payments have higher fraud risk.",
        },
        "merchant_country": {
            "name": "Destination",
            "high": "The money is going to a high-risk country.",
            "explanation": "Some countries have higher rates of fraud.",
        },
        "hour_of_day": {
            "name": "Time",
            "high": "You don't usually make payments at this time.",
            "explanation": "Unusual payment times can indicate fraud.",
        },
        "is_weekend": {
            "name": "Day",
            "high": "Weekend payments need extra care.",
            "explanation": "Scammers sometimes target weekends when banks are closed.",
        },
        "device_fingerprint_hash": {
            "name": "Device",
            "high": "This payment is from a device we don't recognize.",
            "explanation": "We haven't seen this device before on your account.",
        },
        "customer_transaction_count_24h": {
            "name": "Daily Activity",
            "high": "You've made many payments today.",
            "explanation": "Unusually high payment activity in one day.",
        },
        "merchant_fraud_rate_30d": {
            "name": "Seller Risk",
            "high": "Other customers have reported problems with this seller.",
            "explanation": "This seller has a history of customer issues.",
        },
        "customer_unique_merchants_7d": {
            "name": "New Sellers",
            "high": "You're paying many new sellers this week.",
            "explanation": "Paying multiple new sellers can be a fraud pattern.",
        },
    }
    
    # Scam pattern signatures
    SCAM_PATTERNS: Dict[ScamType, List[str]] = {
        ScamType.ROMANCE_SCAM: [
            "new_recipient",
            "high_amount",
            "international",
            "increasing_amounts",
        ],
        ScamType.INVESTMENT_SCAM: [
            "new_merchant",
            "high_amount",
            "crypto_related",
            "rapid_succession",
        ],
        ScamType.TECH_SUPPORT_SCAM: [
            "unusual_time",
            "new_recipient",
            "gift_card_purchase",
            "remote_access_software",
        ],
        ScamType.IMPERSONATION_SCAM: [
            "urgent_request",
            "new_recipient",
            "familiar_name",
            "pressure_tactics",
        ],
        ScamType.MONEY_MULE: [
            "receive_and_send",
            "new_sender",
            "quick_turnaround",
            "multiple_recipients",
        ],
        ScamType.PURCHASE_SCAM: [
            "marketplace_payment",
            "new_merchant",
            "below_market_price",
            "pressure_to_pay_fast",
        ],
    }
    
    def __init__(
        self,
        custom_thresholds: Optional[Dict[SafetyLevel, Tuple[float, float]]] = None,
    ) -> None:
        """Initialize the safety signal translator."""
        self.thresholds = custom_thresholds or self.SAFETY_THRESHOLDS.copy()
        
        logger.info("safety_signal_translator_initialized")
    
    async def translate(
        self,
        analysis: TransactionSafetyAnalysis,
        amount: float,
        literacy_level: LiteracyLevel = LiteracyLevel.STANDARD,
        language: str = "en",
    ) -> SafetySignal:
        """
        Translate a technical analysis into a user-friendly safety signal.
        """
        # Determine safety level from risk score
        safety_level = self._risk_score_to_safety_level(analysis.risk_score)
        
        # Get headline and summary
        headline = self.HEADLINES.get(safety_level, "Notice")
        summary = self.SUMMARIES.get(safety_level, "Please check this payment.")
        
        # Translate risk factors to user-friendly explanations
        what_we_noticed = self._translate_risk_factors(
            risk_factors=analysis.risk_factors,
            feature_contributions=analysis.feature_contributions,
            literacy_level=literacy_level,
        )
        
        # Determine why it matters
        why_it_matters = self._generate_why_it_matters(
            safety_level=safety_level,
            scam_types=analysis.possible_scam_types,
            amount=amount,
        )
        
        # Generate action suggestions
        what_you_can_do = self._generate_action_suggestions(
            safety_level=safety_level,
            scam_types=analysis.possible_scam_types,
        )
        
        # Identify scam type
        possible_scam = (
            analysis.possible_scam_types[0] 
            if analysis.possible_scam_types 
            else None
        )
        
        # Generate voice message
        voice_message = self._generate_voice_message(
            safety_level=safety_level,
            what_we_noticed=what_we_noticed,
            literacy_level=literacy_level,
        )
        
        # Determine urgency
        urgency = self._determine_urgency(safety_level, analysis.risk_score)
        
        signal = SafetySignal(
            signal_id=str(uuid4()),
            level=safety_level,
            headline=headline,
            summary=summary,
            what_we_noticed=what_we_noticed,
            why_it_matters=why_it_matters,
            what_you_can_do=what_you_can_do,
            possible_scam_type=possible_scam,
            voice_message=voice_message,
            urgency=urgency,
            display_duration_seconds=self._get_display_duration(safety_level),
            requires_acknowledgment=safety_level in [
                SafetyLevel.WARNING,
                SafetyLevel.DANGER,
            ],
        )
        
        logger.info(
            "signal_translated",
            transaction_id=analysis.transaction_id,
            safety_level=safety_level.value,
            num_notices=len(what_we_noticed),
        )
        
        return signal
    
    def _risk_score_to_safety_level(self, risk_score: float) -> SafetyLevel:
        """Convert a risk score to a safety level."""
        for level, (min_score, max_score) in self.thresholds.items():
            if min_score <= risk_score < max_score:
                return level
        
        # Handle edge cases
        if risk_score >= 0.95:
            return SafetyLevel.BLOCKED
        return SafetyLevel.SAFE
    
    def _translate_risk_factors(
        self,
        risk_factors: List[Dict[str, Any]],
        feature_contributions: Dict[str, float],
        literacy_level: LiteracyLevel,
    ) -> List[str]:
        """Translate risk factors to user-friendly explanations."""
        explanations = []
        
        # Sort by contribution (highest first)
        sorted_features = sorted(
            feature_contributions.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        
        # Take top 3-4 contributors
        for feature_name, contribution in sorted_features[:4]:
            if abs(contribution) < 0.05:  # Skip negligible contributions
                continue
            
            translation = self.FEATURE_TRANSLATIONS.get(feature_name)
            
            if translation:
                if contribution > 0.1:
                    explanation = translation.get("high", translation.get("explanation", ""))
                else:
                    explanation = translation.get("explanation", "")
                
                if explanation:
                    explanations.append(explanation)
            else:
                # Generic translation for unknown features
                friendly_name = feature_name.replace("_", " ").title()
                explanations.append(f"Something unusual about {friendly_name.lower()}.")
        
        # Simplify for basic literacy
        if literacy_level == LiteracyLevel.BASIC:
            explanations = [self._simplify_text(e) for e in explanations]
        
        return explanations
    
    def _generate_why_it_matters(
        self,
        safety_level: SafetyLevel,
        scam_types: List[ScamType],
        amount: float,
    ) -> str:
        """Generate why this matters to the user."""
        if safety_level == SafetyLevel.SAFE:
            return "We're always watching to keep your money safe."
        
        if safety_level == SafetyLevel.CHECK:
            return "We just want to make sure it's really you making this payment."
        
        # For higher risk levels
        parts = []
        
        if amount >= 1000:
            parts.append(f"You could lose ${amount:,.0f}")
        elif amount > 0:
            parts.append(f"You could lose ${amount:.2f}")
        
        if scam_types:
            scam_name = scam_types[0].value.replace("_", " ").title()
            parts.append(f"This looks similar to {scam_name}s that have hurt many people")
        
        if safety_level == SafetyLevel.WARNING:
            parts.append("Once money is sent, it's very hard to get back")
        elif safety_level in [SafetyLevel.DANGER, SafetyLevel.BLOCKED]:
            parts.append("Scammers are very convincing - even smart people get tricked")
        
        if parts:
            return ". ".join(parts) + "."
        
        return "We want to make sure your money stays safe."
    
    def _generate_action_suggestions(
        self,
        safety_level: SafetyLevel,
        scam_types: List[ScamType],
    ) -> List[str]:
        """Generate action suggestions for the user."""
        suggestions = []
        
        if safety_level == SafetyLevel.SAFE:
            suggestions.append("You can continue with your payment")
        
        elif safety_level == SafetyLevel.CHECK:
            suggestions.append("Confirm this is your payment")
        
        elif safety_level == SafetyLevel.CAUTION:
            suggestions.extend([
                "Double-check the payment details",
                "Make sure you recognize who you're paying",
            ])
        
        elif safety_level == SafetyLevel.WARNING:
            suggestions.extend([
                "Stop and think before you pay",
                "Talk to someone you trust about this",
                "If you're being rushed, that's a warning sign",
                "Call us if you need help deciding",
            ])
        
        elif safety_level in [SafetyLevel.DANGER, SafetyLevel.BLOCKED]:
            suggestions.extend([
                "We strongly suggest not making this payment",
                "If someone is pressuring you, hang up and call us",
                "Talk to family or friends before deciding",
                "You can report this if it's a scam",
            ])
        
        # Add scam-specific suggestions
        if scam_types:
            scam_type = scam_types[0]
            if scam_type == ScamType.ROMANCE_SCAM:
                suggestions.append("Never send money to someone you haven't met in person")
            elif scam_type == ScamType.INVESTMENT_SCAM:
                suggestions.append("Check if this investment is registered with authorities")
            elif scam_type == ScamType.IMPERSONATION_SCAM:
                suggestions.append("Call the real company using their official number")
        
        return suggestions
    
    def _generate_voice_message(
        self,
        safety_level: SafetyLevel,
        what_we_noticed: List[str],
        literacy_level: LiteracyLevel,
    ) -> str:
        """Generate a message optimized for voice delivery."""
        parts = []
        
        # Opening
        if safety_level == SafetyLevel.SAFE:
            parts.append("Good news. This payment looks safe.")
        elif safety_level == SafetyLevel.CHECK:
            parts.append("Hi there. We just need to check this payment is from you.")
        elif safety_level == SafetyLevel.CAUTION:
            parts.append("Hello. We noticed something about your payment that needs attention.")
        elif safety_level == SafetyLevel.WARNING:
            parts.append("This is an important message about your payment. Please listen carefully.")
        elif safety_level in [SafetyLevel.DANGER, SafetyLevel.BLOCKED]:
            parts.append("We need to talk to you urgently about a payment that looks very risky.")
        
        # What we noticed (first 2 only for voice)
        if what_we_noticed and safety_level != SafetyLevel.SAFE:
            parts.append("Here's what we noticed.")
            for notice in what_we_noticed[:2]:
                parts.append(notice)
        
        # Closing with action
        if safety_level == SafetyLevel.SAFE:
            parts.append("You can go ahead with your payment.")
        elif safety_level == SafetyLevel.CHECK:
            parts.append("Please confirm it's you to continue.")
        elif safety_level == SafetyLevel.CAUTION:
            parts.append("Please check everything looks right before you continue.")
        elif safety_level == SafetyLevel.WARNING:
            parts.append("We suggest you stop and think carefully. If you're not sure, please call us.")
        else:
            parts.append("Please do not make this payment. If you need help, call us right away.")
        
        message = " ".join(parts)
        
        if literacy_level == LiteracyLevel.BASIC:
            message = self._simplify_text(message)
        
        return message
    
    def _determine_urgency(
        self,
        safety_level: SafetyLevel,
        risk_score: float,
    ) -> str:
        """Determine the urgency level for the signal."""
        if safety_level in [SafetyLevel.DANGER, SafetyLevel.BLOCKED]:
            return "critical"
        elif safety_level == SafetyLevel.WARNING:
            return "high"
        elif safety_level == SafetyLevel.CAUTION:
            return "normal"
        else:
            return "low"
    
    def _get_display_duration(self, safety_level: SafetyLevel) -> int:
        """Get recommended display duration in seconds."""
        durations = {
            SafetyLevel.SAFE: 5,
            SafetyLevel.CHECK: 15,
            SafetyLevel.CAUTION: 30,
            SafetyLevel.WARNING: 60,
            SafetyLevel.DANGER: 120,
            SafetyLevel.BLOCKED: 0,  # Stays until dismissed
        }
        return durations.get(safety_level, 30)
    
    def _simplify_text(self, text: str) -> str:
        """Simplify text for low-literacy users."""
        # Word replacements
        replacements = {
            "transaction": "payment",
            "recipient": "person you're paying",
            "merchant": "seller",
            "verify": "check",
            "suspicious": "strange",
            "unusual": "different",
            "immediately": "now",
            "continue": "go ahead",
            "confirm": "say yes",
        }
        
        result = text
        for complex_word, simple_word in replacements.items():
            result = result.replace(complex_word, simple_word)
            result = result.replace(complex_word.capitalize(), simple_word.capitalize())
        
        return result
    
    async def identify_scam_type(
        self,
        risk_factors: List[Dict[str, Any]],
        feature_contributions: Dict[str, float],
        transaction_context: Dict[str, Any],
    ) -> List[ScamType]:
        """Identify possible scam types from the analysis."""
        detected_scams = []
        
        # Extract factor names
        factor_names = set()
        for factor in risk_factors:
            if isinstance(factor, dict) and "name" in factor:
                factor_names.add(factor["name"])
            elif isinstance(factor, str):
                factor_names.add(factor)
        
        # Add context-based factors
        if transaction_context.get("is_international"):
            factor_names.add("international")
        if transaction_context.get("amount", 0) > 1000:
            factor_names.add("high_amount")
        if transaction_context.get("is_new_recipient"):
            factor_names.add("new_recipient")
        
        # Match against scam patterns
        for scam_type, pattern_factors in self.SCAM_PATTERNS.items():
            matches = sum(1 for pf in pattern_factors if pf in factor_names)
            match_rate = matches / len(pattern_factors) if pattern_factors else 0
            
            if match_rate >= 0.5:  # At least 50% match
                detected_scams.append(scam_type)
        
        # Sort by match confidence (would need more sophisticated scoring)
        return detected_scams[:2]  # Return top 2 most likely
    
    def translate_technical_alert(
        self,
        alert_type: str,
        alert_data: Dict[str, Any],
        literacy_level: LiteracyLevel = LiteracyLevel.STANDARD,
    ) -> Dict[str, str]:
        """Translate a technical alert to user-friendly language."""
        translations = {
            "velocity_alert": {
                "headline": "Lots of Payments",
                "message": "You're making many payments quickly. Let's make sure this is you.",
            },
            "device_alert": {
                "headline": "New Device",
                "message": "We don't recognize this device. Is it really you?",
            },
            "location_alert": {
                "headline": "Different Location",
                "message": "This payment is from somewhere different than usual.",
            },
            "amount_alert": {
                "headline": "Large Payment",
                "message": "This is more than you usually send. Let's double-check.",
            },
            "pattern_alert": {
                "headline": "Unusual Pattern",
                "message": "Something about this payment is different from your usual activity.",
            },
        }
        
        translation = translations.get(
            alert_type,
            {
                "headline": "Notice",
                "message": "Please check this payment carefully.",
            }
        )
        
        if literacy_level == LiteracyLevel.BASIC:
            translation["message"] = self._simplify_text(translation["message"])
        
        return translation
