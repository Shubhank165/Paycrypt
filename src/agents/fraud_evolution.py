"""
Fraud Evolution Agent

Autonomous agent that:
- Uses generative model to create new fraud scenarios
- Stress-tests detection model with synthetic attacks
- Feeds hard samples back into training
- Tracks emerging fraud patterns
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

import torch
import numpy as np

from src.agents.base import (
    AgentMessage,
    AgentState,
    AgentTool,
    BaseAgent,
)
from src.core.config import get_settings
from src.core.logging import get_logger
from src.core.types import EventType, SyntheticTransaction

logger = get_logger(__name__)


class FraudEvolutionAgent(BaseAgent):
    """
    Fraud evolution and adversarial testing agent.
    
    Continuously generates synthetic fraud scenarios to
    stress-test the detection model and identify weaknesses.
    """
    
    @property
    def name(self) -> str:
        return "FraudEvolutionAgent"
    
    @property
    def subscribed_events(self) -> list[str]:
        return [
            EventType.MODEL_UPDATED.value,
            EventType.FRAUD_DETECTED.value,
        ]
    
    def __init__(
        self,
        agent_id: Optional[str] = None,
        event_bus: Optional[Any] = None,
        fraud_gan: Optional[Any] = None,
        detection_model: Optional[Any] = None,
    ) -> None:
        """
        Initialize the fraud evolution agent.
        
        Args:
            agent_id: Unique agent identifier.
            event_bus: Event bus for communication.
            fraud_gan: Conditional GAN for fraud generation.
            detection_model: Model to stress test.
        """
        super().__init__(agent_id, event_bus)
        
        self.fraud_gan = fraud_gan
        self.detection_model = detection_model
        
        # Fraud types to simulate
        self.fraud_types = [
            "card_not_present",
            "account_takeover",
            "synthetic_identity",
            "first_party",
            "friendly_fraud",
            "merchant_fraud",
        ]
        
        # Hard samples buffer (samples that evade detection)
        self._hard_samples: list[SyntheticTransaction] = []
        self._max_hard_samples = 1000
        
        # Stress test results
        self._test_results: list[dict[str, Any]] = []
        
        # Setup tools
        self._setup_tools()
    
    def _setup_handlers(self) -> None:
        """Set up event handlers."""
        self._handlers = {
            EventType.MODEL_UPDATED.value: self._handle_model_update,
            EventType.FRAUD_DETECTED.value: self._handle_fraud_detected,
        }
    
    def _setup_tools(self) -> None:
        """Set up agent tools."""
        self.tools = {
            "generate_fraud": AgentTool(
                name="generate_fraud",
                description="Generate synthetic fraud transactions",
                func=self._generate_synthetic_fraud,
            ),
            "stress_test": AgentTool(
                name="stress_test",
                description="Run stress test against detection model",
                func=self._run_stress_test,
            ),
            "find_evasions": AgentTool(
                name="find_evasions",
                description="Find synthetic fraud that evades detection",
                func=self._find_evasion_samples,
            ),
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """
        Main processing logic.
        
        Args:
            state: Current agent state.
            
        Returns:
            Updated state.
        """
        try:
            message_data = state.get("current_message", {})
            event_type = message_data.get("event_type", "")
            
            if event_type == EventType.MODEL_UPDATED.value:
                # New model deployed, run comprehensive stress test
                test_results = await self._run_comprehensive_stress_test()
                
                state["results"].append({
                    "action": "stress_test_completed",
                    "results": test_results,
                })
                
                # If model is vulnerable, send alert
                if test_results["evasion_rate"] > 0.1:
                    state["messages_to_send"].append({
                        "event_type": "model.vulnerability_detected",
                        "payload": {
                            "evasion_rate": test_results["evasion_rate"],
                            "vulnerable_fraud_types": test_results["vulnerable_types"],
                        },
                    })
            
            state["should_continue"] = False
            
        except Exception as e:
            logger.error("Error in fraud evolution", error=str(e))
            state["error"] = str(e)
        
        return state
    
    async def _handle_model_update(
        self,
        message: AgentMessage,
    ) -> Optional[AgentMessage]:
        """Handle model update events."""
        state = self.create_initial_state(message)
        state = await self.process(state)
        
        # Send any alerts
        for msg_data in state.get("messages_to_send", []):
            await self.send_message(
                event_type=msg_data["event_type"],
                payload=msg_data["payload"],
            )
        
        return None
    
    async def _handle_fraud_detected(
        self,
        message: AgentMessage,
    ) -> Optional[AgentMessage]:
        """Handle real fraud detection for pattern learning."""
        payload = message.payload
        
        # Extract fraud patterns from real detections
        # This could be used to guide the GAN's generation
        
        return None
    
    async def _generate_synthetic_fraud(
        self,
        fraud_type: str,
        num_samples: int = 100,
        severity: float = 0.7,
    ) -> list[SyntheticTransaction]:
        """
        Generate synthetic fraud transactions.
        
        Args:
            fraud_type: Type of fraud to generate.
            num_samples: Number of samples to generate.
            severity: Fraud severity level.
            
        Returns:
            List of synthetic transactions.
        """
        if self.fraud_gan is None:
            logger.warning("No fraud GAN available, returning empty list")
            return []
        
        transactions = self.fraud_gan.generate(
            fraud_type=fraud_type,
            num_samples=num_samples,
            severity=severity,
        )
        
        logger.info(
            "Generated synthetic fraud",
            fraud_type=fraud_type,
            num_samples=len(transactions),
        )
        
        return transactions
    
    async def _run_stress_test(
        self,
        fraud_type: str,
        num_samples: int = 100,
    ) -> dict[str, Any]:
        """
        Run stress test for a specific fraud type.
        
        Args:
            fraud_type: Type of fraud to test.
            num_samples: Number of samples to generate.
            
        Returns:
            Test results dictionary.
        """
        if self.detection_model is None or self.fraud_gan is None:
            return {"status": "unavailable"}
        
        # Generate synthetic fraud
        transactions = await self._generate_synthetic_fraud(
            fraud_type=fraud_type,
            num_samples=num_samples,
        )
        
        if not transactions:
            return {"status": "no_samples"}
        
        # Score each synthetic transaction
        detected = 0
        evaded = 0
        evasion_samples = []
        
        for txn in transactions:
            features = torch.tensor(
                txn.feature_vector,
                dtype=torch.float32,
            ).unsqueeze(0)
            
            with torch.no_grad():
                prob, _ = self.detection_model.predict(features)
            
            score = prob.item() if prob.dim() == 0 else prob[0].item()
            
            if score >= 0.5:
                detected += 1
            else:
                evaded += 1
                txn.discriminator_score = score
                evasion_samples.append(txn)
        
        # Store hard samples
        self._hard_samples.extend(evasion_samples)
        if len(self._hard_samples) > self._max_hard_samples:
            self._hard_samples = self._hard_samples[-self._max_hard_samples:]
        
        results = {
            "fraud_type": fraud_type,
            "total_samples": num_samples,
            "detected": detected,
            "evaded": evaded,
            "detection_rate": detected / num_samples if num_samples > 0 else 0,
            "evasion_rate": evaded / num_samples if num_samples > 0 else 0,
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        self._test_results.append(results)
        
        logger.info(
            "Stress test completed",
            fraud_type=fraud_type,
            detection_rate=results["detection_rate"],
            evasion_rate=results["evasion_rate"],
        )
        
        return results
    
    async def _run_comprehensive_stress_test(
        self,
        samples_per_type: int = 100,
    ) -> dict[str, Any]:
        """
        Run stress test across all fraud types.
        
        Args:
            samples_per_type: Samples to generate per fraud type.
            
        Returns:
            Comprehensive test results.
        """
        all_results = []
        vulnerable_types = []
        
        for fraud_type in self.fraud_types:
            result = await self._run_stress_test(
                fraud_type=fraud_type,
                num_samples=samples_per_type,
            )
            all_results.append(result)
            
            if result.get("evasion_rate", 0) > 0.2:
                vulnerable_types.append(fraud_type)
        
        # Aggregate results
        total_samples = sum(r.get("total_samples", 0) for r in all_results)
        total_detected = sum(r.get("detected", 0) for r in all_results)
        total_evaded = sum(r.get("evaded", 0) for r in all_results)
        
        return {
            "total_samples": total_samples,
            "overall_detection_rate": total_detected / total_samples if total_samples > 0 else 0,
            "evasion_rate": total_evaded / total_samples if total_samples > 0 else 0,
            "vulnerable_types": vulnerable_types,
            "results_by_type": all_results,
            "timestamp": datetime.utcnow().isoformat(),
        }
    
    async def _find_evasion_samples(
        self,
        num_iterations: int = 10,
        samples_per_iteration: int = 100,
    ) -> list[SyntheticTransaction]:
        """
        Actively search for samples that evade detection.
        
        Uses an iterative approach to find adversarial examples.
        
        Args:
            num_iterations: Number of search iterations.
            samples_per_iteration: Samples per iteration.
            
        Returns:
            List of evasion samples.
        """
        if self.detection_model is None or self.fraud_gan is None:
            return []
        
        all_evasions = []
        
        for iteration in range(num_iterations):
            # Vary severity to explore different fraud intensities
            severity = 0.3 + (iteration / num_iterations) * 0.6
            
            for fraud_type in self.fraud_types:
                transactions = await self._generate_synthetic_fraud(
                    fraud_type=fraud_type,
                    num_samples=samples_per_iteration // len(self.fraud_types),
                    severity=severity,
                )
                
                for txn in transactions:
                    features = torch.tensor(
                        txn.feature_vector,
                        dtype=torch.float32,
                    ).unsqueeze(0)
                    
                    with torch.no_grad():
                        prob, _ = self.detection_model.predict(features)
                    
                    score = prob.item() if prob.dim() == 0 else prob[0].item()
                    
                    # Found evasion
                    if score < 0.5:
                        txn.discriminator_score = score
                        txn.novelty_score = 1.0 - score  # Higher = more evasive
                        all_evasions.append(txn)
        
        logger.info(
            "Evasion search completed",
            iterations=num_iterations,
            evasions_found=len(all_evasions),
        )
        
        return all_evasions
    
    def get_hard_samples(self) -> list[SyntheticTransaction]:
        """Get accumulated hard samples for training."""
        return self._hard_samples
    
    def get_hard_samples_tensor(self) -> Optional[torch.Tensor]:
        """Get hard samples as a tensor for training."""
        if not self._hard_samples:
            return None
        
        features = [txn.feature_vector for txn in self._hard_samples]
        return torch.tensor(features, dtype=torch.float32)
    
    def clear_hard_samples(self) -> None:
        """Clear the hard samples buffer."""
        self._hard_samples = []
        logger.info("Hard samples buffer cleared")
    
    def get_vulnerability_report(self) -> dict[str, Any]:
        """Get a summary of model vulnerabilities."""
        if not self._test_results:
            return {"status": "no_tests_run"}
        
        # Get latest results per fraud type
        latest_by_type = {}
        for result in reversed(self._test_results):
            fraud_type = result.get("fraud_type")
            if fraud_type and fraud_type not in latest_by_type:
                latest_by_type[fraud_type] = result
        
        # Identify vulnerabilities
        vulnerabilities = []
        for fraud_type, result in latest_by_type.items():
            evasion_rate = result.get("evasion_rate", 0)
            if evasion_rate > 0.1:
                vulnerabilities.append({
                    "fraud_type": fraud_type,
                    "evasion_rate": evasion_rate,
                    "severity": "high" if evasion_rate > 0.3 else "medium",
                })
        
        return {
            "total_fraud_types_tested": len(latest_by_type),
            "vulnerable_types": len(vulnerabilities),
            "vulnerabilities": vulnerabilities,
            "hard_samples_collected": len(self._hard_samples),
            "last_test_time": self._test_results[-1].get("timestamp") if self._test_results else None,
        }
