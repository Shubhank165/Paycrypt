"""
User Outcome Tracker.

Tracks and measures user protection effectiveness.
Scale is now measured by users protected, not just institutions onboarded.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
from uuid import uuid4

from paycrypt.core.logging import get_logger
from paycrypt.user_protection.models import (
    ProtectionMetrics,
    SafetyLevel,
    ScamType,
    UserDecision,
    UserOutcome,
    UserOutcomeType,
)

logger = get_logger(__name__)


@dataclass
class UserProtectionStats:
    """Statistics for a single user's protection."""
    
    user_id: str
    total_warnings: int = 0
    warnings_heeded: int = 0
    fraud_prevented: int = 0
    amount_saved: float = 0.0
    false_positives: int = 0
    last_protected_at: Optional[datetime] = None


class UserOutcomeTracker:
    """
    Tracks user protection outcomes and effectiveness.
    
    Measures success by:
    - Users protected (not just transactions flagged)
    - Fraud prevented (actual user safety)
    - Amount saved (real financial impact)
    - User satisfaction (feedback scores)
    - Prevention rate (how often warnings work)
    """
    
    def __init__(self) -> None:
        """Initialize the outcome tracker."""
        # Outcome storage
        self._outcomes: Dict[str, UserOutcome] = {}
        self._user_outcomes: Dict[str, List[str]] = defaultdict(list)
        
        # Aggregated stats
        self._user_stats: Dict[str, UserProtectionStats] = {}
        self._scam_stats: Dict[ScamType, Dict[str, int]] = defaultdict(
            lambda: {"detected": 0, "prevented": 0}
        )
        
        # Real-time metrics
        self._total_protected: int = 0
        self._total_amount_saved: float = 0.0
        self._total_fraud_prevented: int = 0
        
        logger.info("outcome_tracker_initialized")
    
    async def record_outcome(
        self,
        outcome: UserOutcome,
        scam_type: Optional[ScamType] = None,
    ) -> Dict[str, Any]:
        """
        Record a user protection outcome.
        
        Returns a summary of the recorded outcome.
        """
        # Store outcome
        self._outcomes[outcome.outcome_id] = outcome
        self._user_outcomes[outcome.user_id].append(outcome.outcome_id)
        
        # Update user stats
        await self._update_user_stats(outcome)
        
        # Update scam stats
        if scam_type:
            await self._update_scam_stats(scam_type, outcome)
        
        # Update global metrics
        await self._update_global_metrics(outcome)
        
        summary = {
            "outcome_id": outcome.outcome_id,
            "user_id": outcome.user_id,
            "outcome_type": outcome.outcome_type.value,
            "amount_at_risk": outcome.amount_at_risk,
            "amount_saved": outcome.amount_saved,
            "timestamp": outcome.outcome_timestamp.isoformat(),
        }
        
        logger.info(
            "outcome_recorded",
            outcome_id=outcome.outcome_id,
            outcome_type=outcome.outcome_type.value,
            amount_saved=outcome.amount_saved,
        )
        
        return summary
    
    async def _update_user_stats(self, outcome: UserOutcome) -> None:
        """Update statistics for a user."""
        user_id = outcome.user_id
        
        if user_id not in self._user_stats:
            self._user_stats[user_id] = UserProtectionStats(user_id=user_id)
        
        stats = self._user_stats[user_id]
        
        # Update warning counts
        if outcome.initial_safety_level in [
            SafetyLevel.WARNING,
            SafetyLevel.DANGER,
            SafetyLevel.BLOCKED,
        ]:
            stats.total_warnings += 1
        
        # Update based on outcome type
        if outcome.outcome_type in [
            UserOutcomeType.PROTECTED,
            UserOutcomeType.FRAUD_PREVENTED,
        ]:
            stats.warnings_heeded += 1
            stats.fraud_prevented += 1
            stats.amount_saved += outcome.amount_saved
            stats.last_protected_at = outcome.outcome_timestamp
        
        elif outcome.outcome_type == UserOutcomeType.FALSE_POSITIVE:
            stats.false_positives += 1
    
    async def _update_scam_stats(
        self,
        scam_type: ScamType,
        outcome: UserOutcome,
    ) -> None:
        """Update statistics for a scam type."""
        self._scam_stats[scam_type]["detected"] += 1
        
        if outcome.outcome_type in [
            UserOutcomeType.PROTECTED,
            UserOutcomeType.FRAUD_PREVENTED,
        ]:
            self._scam_stats[scam_type]["prevented"] += 1
    
    async def _update_global_metrics(self, outcome: UserOutcome) -> None:
        """Update global protection metrics."""
        if outcome.outcome_type in [
            UserOutcomeType.PROTECTED,
            UserOutcomeType.FRAUD_PREVENTED,
        ]:
            self._total_protected += 1
            self._total_amount_saved += outcome.amount_saved
        
        if outcome.outcome_type == UserOutcomeType.FRAUD_PREVENTED:
            self._total_fraud_prevented += 1
    
    async def get_metrics(
        self,
        period_hours: int = 24,
    ) -> ProtectionMetrics:
        """
        Get protection metrics for a time period.
        
        Returns comprehensive metrics on user protection effectiveness.
        """
        now = datetime.utcnow()
        period_start = now - timedelta(hours=period_hours)
        
        # Filter outcomes in period
        period_outcomes = [
            o for o in self._outcomes.values()
            if o.outcome_timestamp >= period_start
        ]
        
        # Count outcome types
        true_positives = sum(
            1 for o in period_outcomes
            if o.outcome_type in [
                UserOutcomeType.PROTECTED,
                UserOutcomeType.FRAUD_PREVENTED,
            ] and o.was_actually_fraud is True
        )
        
        true_negatives = sum(
            1 for o in period_outcomes
            if o.initial_safety_level == SafetyLevel.SAFE
            and o.was_actually_fraud is False
        )
        
        false_positives = sum(
            1 for o in period_outcomes
            if o.outcome_type == UserOutcomeType.FALSE_POSITIVE
        )
        
        false_negatives = sum(
            1 for o in period_outcomes
            if o.outcome_type == UserOutcomeType.FRAUD_OCCURRED
        )
        
        # Calculate other metrics
        users_protected = sum(
            1 for o in period_outcomes
            if o.outcome_type in [
                UserOutcomeType.PROTECTED,
                UserOutcomeType.FRAUD_PREVENTED,
                UserOutcomeType.WARNED,
            ]
        )
        
        fraud_blocked = sum(
            1 for o in period_outcomes
            if o.outcome_type == UserOutcomeType.FRAUD_PREVENTED
        )
        
        total_saved = sum(
            o.amount_saved for o in period_outcomes
        )
        
        # User satisfaction
        feedback_scores = [
            o.user_feedback_score
            for o in period_outcomes
            if o.user_feedback_score is not None
        ]
        avg_satisfaction = (
            sum(feedback_scores) / len(feedback_scores)
            if feedback_scores else 0.0
        )
        
        # Scam prevention breakdown
        scam_prevented = {}
        for scam_type, stats in self._scam_stats.items():
            scam_prevented[scam_type.value] = stats["prevented"]
        
        metrics = ProtectionMetrics(
            period_start=period_start,
            period_end=now,
            users_protected=users_protected,
            fraud_attempts_blocked=fraud_blocked,
            total_amount_saved=total_saved,
            true_positives=true_positives,
            true_negatives=true_negatives,
            false_positives=false_positives,
            false_negatives=false_negatives,
            user_satisfaction_score=avg_satisfaction,
            scam_types_prevented=scam_prevented,
        )
        
        logger.info(
            "metrics_calculated",
            period_hours=period_hours,
            users_protected=users_protected,
            amount_saved=total_saved,
        )
        
        return metrics
    
    async def get_user_protection_summary(
        self,
        user_id: str,
    ) -> Dict[str, Any]:
        """Get protection summary for a specific user."""
        stats = self._user_stats.get(user_id)
        
        if not stats:
            return {
                "user_id": user_id,
                "protected": False,
                "total_warnings": 0,
                "fraud_prevented": 0,
                "amount_saved": 0.0,
            }
        
        heed_rate = (
            stats.warnings_heeded / stats.total_warnings
            if stats.total_warnings > 0 else 1.0
        )
        
        return {
            "user_id": user_id,
            "protected": stats.fraud_prevented > 0,
            "total_warnings": stats.total_warnings,
            "warnings_heeded": stats.warnings_heeded,
            "heed_rate": heed_rate,
            "fraud_prevented": stats.fraud_prevented,
            "amount_saved": stats.amount_saved,
            "false_positives": stats.false_positives,
            "last_protected_at": (
                stats.last_protected_at.isoformat()
                if stats.last_protected_at else None
            ),
        }
    
    async def get_real_time_stats(self) -> Dict[str, Any]:
        """Get real-time protection statistics."""
        return {
            "total_users_protected": self._total_protected,
            "total_fraud_prevented": self._total_fraud_prevented,
            "total_amount_saved": self._total_amount_saved,
            "total_outcomes_tracked": len(self._outcomes),
            "unique_users_protected": len(
                [s for s in self._user_stats.values() if s.fraud_prevented > 0]
            ),
        }
    
    async def get_scam_prevention_leaderboard(self) -> List[Dict[str, Any]]:
        """Get leaderboard of scam types prevented."""
        leaderboard = []
        
        for scam_type, stats in sorted(
            self._scam_stats.items(),
            key=lambda x: x[1]["prevented"],
            reverse=True,
        ):
            prevention_rate = (
                stats["prevented"] / stats["detected"]
                if stats["detected"] > 0 else 0.0
            )
            
            leaderboard.append({
                "scam_type": scam_type.value,
                "scam_name": scam_type.value.replace("_", " ").title(),
                "detected": stats["detected"],
                "prevented": stats["prevented"],
                "prevention_rate": prevention_rate,
            })
        
        return leaderboard
    
    async def update_ground_truth(
        self,
        transaction_id: str,
        was_fraud: bool,
        confirmed_by: str,
    ) -> Dict[str, Any]:
        """
        Update the ground truth for an outcome.
        
        This is called when we later confirm whether a transaction
        was actually fraud or not.
        """
        # Find outcome by transaction_id
        outcome = None
        for o in self._outcomes.values():
            if o.transaction_id == transaction_id:
                outcome = o
                break
        
        if not outcome:
            return {"updated": False, "reason": "outcome_not_found"}
        
        # Update ground truth
        outcome.was_actually_fraud = was_fraud
        outcome.fraud_confirmed_by = confirmed_by
        outcome.fraud_confirmed_at = datetime.utcnow()
        
        # Update outcome type if needed
        if was_fraud and outcome.outcome_type == UserOutcomeType.IGNORED_WARNING:
            outcome.outcome_type = UserOutcomeType.FRAUD_OCCURRED
        elif not was_fraud and outcome.outcome_type == UserOutcomeType.PROTECTED:
            outcome.outcome_type = UserOutcomeType.FALSE_POSITIVE
        
        # Mark for model feedback
        outcome.contributed_to_model_update = True
        
        logger.info(
            "ground_truth_updated",
            transaction_id=transaction_id,
            was_fraud=was_fraud,
            outcome_type=outcome.outcome_type.value,
        )
        
        return {
            "updated": True,
            "outcome_id": outcome.outcome_id,
            "outcome_type": outcome.outcome_type.value,
            "contributes_to_model": True,
        }
    
    async def record_user_feedback(
        self,
        transaction_id: str,
        feedback_score: int,
        feedback_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record user feedback on a protection experience."""
        # Find outcome
        outcome = None
        for o in self._outcomes.values():
            if o.transaction_id == transaction_id:
                outcome = o
                break
        
        if not outcome:
            return {"recorded": False, "reason": "outcome_not_found"}
        
        outcome.user_feedback_score = feedback_score
        outcome.user_feedback_text = feedback_text
        
        logger.info(
            "user_feedback_recorded",
            transaction_id=transaction_id,
            score=feedback_score,
        )
        
        return {
            "recorded": True,
            "outcome_id": outcome.outcome_id,
            "feedback_score": feedback_score,
        }
    
    async def generate_impact_report(
        self,
        period_days: int = 30,
    ) -> Dict[str, Any]:
        """
        Generate a human-readable impact report.
        
        This shows the real-world impact of fraud prevention
        on actual users - not just technical metrics.
        """
        metrics = await self.get_metrics(period_hours=period_days * 24)
        scam_leaderboard = await self.get_scam_prevention_leaderboard()
        
        # Calculate key impact numbers
        total_protected = metrics.users_protected
        fraud_stopped = metrics.fraud_attempts_blocked
        money_saved = metrics.total_amount_saved
        
        # Success rate
        total_interventions = (
            metrics.true_positives +
            metrics.false_positives +
            metrics.false_negatives
        )
        success_rate = (
            metrics.true_positives / total_interventions
            if total_interventions > 0 else 0.0
        )
        
        report = {
            "period": f"Last {period_days} days",
            "generated_at": datetime.utcnow().isoformat(),
            
            # Headlines (for demo/presentation)
            "headline_stats": {
                "people_protected": total_protected,
                "fraud_stopped": fraud_stopped,
                "money_saved": f"${money_saved:,.2f}",
                "success_rate": f"{success_rate * 100:.1f}%",
            },
            
            # Detailed metrics
            "detailed_metrics": {
                "true_positives": metrics.true_positives,
                "true_negatives": metrics.true_negatives,
                "false_positives": metrics.false_positives,
                "false_negatives": metrics.false_negatives,
                "user_satisfaction": f"{metrics.user_satisfaction_score:.1f}/5.0",
            },
            
            # Scam breakdown
            "scams_prevented": scam_leaderboard[:5],
            
            # User stories (anonymized examples)
            "example_stories": [
                {
                    "title": "Romance Scam Prevented",
                    "summary": f"We protected {metrics.scam_types_prevented.get('romance_scam', 0)} people from romance scams",
                },
                {
                    "title": "Investment Fraud Stopped",
                    "summary": f"We blocked {metrics.scam_types_prevented.get('investment_scam', 0)} investment scam attempts",
                },
            ],
        }
        
        return report
