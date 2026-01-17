"""
Fraud Evolution Agent.

Uses generative models to create new fraud scenarios,
stress-tests detection models, and identifies vulnerabilities.
"""
from __future__ import annotations
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import StateGraph, END

from paycrypt.agents.base import BaseAgent, AgentState
from paycrypt.core.events import (
    ModelStressTestEvent,
    SyntheticFraudGeneratedEvent,
)
from paycrypt.core.interfaces import IEventBus, IFraudModel, IGenerativeModel
from paycrypt.core.logging import get_logger
from paycrypt.core.models import Transaction

logger = get_logger(__name__)


class FraudEvolutionState(AgentState):
    """State for fraud evolution agent."""

    generation_config: dict[str, Any]
    generated_samples: list[dict[str, Any]]
    test_results: dict[str, Any] | None
    vulnerabilities: list[str]
    hard_samples: list[dict[str, Any]]


class FraudEvolutionAgent(BaseAgent):
    """
    Agent for evolving fraud detection through adversarial testing.

    Workflow:
    1. Generate synthetic fraud patterns using generative model
    2. Test detection model against synthetic samples
    3. Identify vulnerabilities and hard cases
    4. Feed hard samples back for training augmentation
    """

    def __init__(
        self,
        event_bus: IEventBus,
        generative_model: IGenerativeModel,
        detection_model: IFraudModel,
    ) -> None:
        """
        Initialize fraud evolution agent.

        Args:
            event_bus: Event bus for communication.
            generative_model: Generative model for fraud synthesis.
            detection_model: Detection model to test.
        """
        self.generative_model = generative_model
        self.detection_model = detection_model

        super().__init__(name="FraudEvolutionAgent", event_bus=event_bus)

    def _build_graph(self) -> StateGraph:
        """Build the fraud evolution workflow graph."""
        graph = StateGraph(FraudEvolutionState)

        # Add nodes
        graph.add_node("configure", self._configure_generation)
        graph.add_node("generate", self._generate_fraud_samples)
        graph.add_node("test", self._stress_test_model)
        graph.add_node("analyze", self._analyze_vulnerabilities)
        graph.add_node("extract_hard", self._extract_hard_samples)
        graph.add_node("publish", self._publish_results)

        # Add edges
        graph.set_entry_point("configure")
        graph.add_edge("configure", "generate")
        graph.add_edge("generate", "test")
        graph.add_edge("test", "analyze")
        graph.add_edge("analyze", "extract_hard")
        graph.add_edge("extract_hard", "publish")
        graph.add_edge("publish", END)

        return graph

    async def _configure_generation(
        self,
        state: FraudEvolutionState,
    ) -> FraudEvolutionState:
        """Configure fraud generation parameters."""
        config = state.get("generation_config", {})

        # Default configuration
        default_config = {
            "num_samples": 100,
            "fraud_types": [
                "card_not_present",
                "account_takeover",
                "synthetic_identity",
                "transaction_laundering",
            ],
            "difficulty_levels": ["easy", "medium", "hard"],
            "include_edge_cases": True,
        }

        # Merge with provided config
        state["generation_config"] = {**default_config, **config}

        logger.info(
            "generation_configured",
            num_samples=state["generation_config"]["num_samples"],
        )

        return state

    async def _generate_fraud_samples(
        self,
        state: FraudEvolutionState,
    ) -> FraudEvolutionState:
        """Generate synthetic fraud samples."""
        config = state["generation_config"]
        num_samples = config.get("num_samples", 100)

        generated_samples = []

        for fraud_type in config.get("fraud_types", ["general"]):
            for difficulty in config.get("difficulty_levels", ["medium"]):
                # Generate samples for each combination
                samples_per_type = num_samples // (
                    len(config["fraud_types"]) * len(config["difficulty_levels"])
                )

                condition = {
                    "fraud_type": fraud_type,
                    "difficulty": difficulty,
                }

                try:
                    samples = self.generative_model.generate(
                        num_samples=max(1, samples_per_type),
                        condition=condition,
                    )

                    for sample in samples:
                        sample_dict = sample.model_dump() if isinstance(sample, Transaction) else sample
                        sample_dict["generation_metadata"] = {
                            "fraud_type": fraud_type,
                            "difficulty": difficulty,
                            "is_synthetic": True,
                        }
                        generated_samples.append(sample_dict)

                except Exception as e:
                    logger.error(
                        "sample_generation_failed",
                        fraud_type=fraud_type,
                        error=str(e),
                    )

        state["generated_samples"] = generated_samples

        # Publish generation event
        event = SyntheticFraudGeneratedEvent(
            source=self.name,
            num_samples=len(generated_samples),
            generator_version="v1.0",
            purpose="stress_test",
        )
        await self.publish_event(event)

        logger.info(
            "samples_generated",
            total_samples=len(generated_samples),
        )

        return state

    async def _stress_test_model(
        self,
        state: FraudEvolutionState,
    ) -> FraudEvolutionState:
        """Stress test detection model with generated samples."""
        samples = state["generated_samples"]

        if not samples:
            state["test_results"] = {"error": "No samples to test"}
            return state

        # Convert samples to transactions and get embeddings
        import torch
        from paycrypt.models.encoder import TransactionFeatureEncoder

        encoder = TransactionFeatureEncoder()
        
        predictions = []
        confidences = []

        for sample in samples:
            try:
                transaction = Transaction(**sample)
                features = encoder.encode(transaction).unsqueeze(0)

                pred, conf = self.detection_model.predict(features)
                predictions.append(pred.item())
                confidences.append(conf.item())

            except Exception as e:
                logger.debug(
                    "prediction_failed",
                    error=str(e),
                )
                predictions.append(0.0)
                confidences.append(0.0)

        # Calculate detection rates by difficulty
        detection_by_difficulty = {}
        for sample, pred in zip(samples, predictions):
            difficulty = sample.get("generation_metadata", {}).get("difficulty", "unknown")
            if difficulty not in detection_by_difficulty:
                detection_by_difficulty[difficulty] = {"detected": 0, "total": 0}
            
            detection_by_difficulty[difficulty]["total"] += 1
            if pred > 0.5:
                detection_by_difficulty[difficulty]["detected"] += 1

        # Calculate overall metrics
        detected = sum(1 for p in predictions if p > 0.5)
        detection_rate = detected / len(predictions) if predictions else 0.0

        # Calculate false positive rate (all samples are fraud, so no true negatives)
        false_positive_rate = 0.0  # N/A for this test

        state["test_results"] = {
            "total_samples": len(samples),
            "detected": detected,
            "detection_rate": detection_rate,
            "false_positive_rate": false_positive_rate,
            "by_difficulty": {
                diff: data["detected"] / data["total"] if data["total"] > 0 else 0.0
                for diff, data in detection_by_difficulty.items()
            },
            "avg_confidence": sum(confidences) / len(confidences) if confidences else 0.0,
        }

        logger.info(
            "stress_test_completed",
            detection_rate=detection_rate,
            by_difficulty=state["test_results"]["by_difficulty"],
        )

        return state

    async def _analyze_vulnerabilities(
        self,
        state: FraudEvolutionState,
    ) -> FraudEvolutionState:
        """Analyze test results for vulnerabilities."""
        results = state.get("test_results", {})
        vulnerabilities = []

        # Check overall detection rate
        detection_rate = results.get("detection_rate", 1.0)
        if detection_rate < 0.9:
            vulnerabilities.append(
                f"Low overall detection rate: {detection_rate:.2%}"
            )

        # Check by difficulty
        by_difficulty = results.get("by_difficulty", {})
        for difficulty, rate in by_difficulty.items():
            if rate < 0.8:
                vulnerabilities.append(
                    f"Weak detection for {difficulty} samples: {rate:.2%}"
                )

        # Check confidence levels
        avg_confidence = results.get("avg_confidence", 1.0)
        if avg_confidence < 0.7:
            vulnerabilities.append(
                f"Low confidence scores: {avg_confidence:.2%}"
            )

        state["vulnerabilities"] = vulnerabilities

        logger.info(
            "vulnerabilities_analyzed",
            num_vulnerabilities=len(vulnerabilities),
        )

        return state

    async def _extract_hard_samples(
        self,
        state: FraudEvolutionState,
    ) -> FraudEvolutionState:
        """Extract hard samples that evaded detection."""
        samples = state["generated_samples"]
        hard_samples = []

        # Get predictions again to identify hard cases
        import torch
        from paycrypt.models.encoder import TransactionFeatureEncoder

        encoder = TransactionFeatureEncoder()

        for sample in samples:
            try:
                transaction = Transaction(**sample)
                features = encoder.encode(transaction).unsqueeze(0)
                pred, conf = self.detection_model.predict(features)

                # Hard samples: missed fraud or low confidence
                if pred.item() < 0.5 or conf.item() < 0.6:
                    sample["detection_score"] = pred.item()
                    sample["detection_confidence"] = conf.item()
                    hard_samples.append(sample)

            except Exception:
                continue

        state["hard_samples"] = hard_samples

        logger.info(
            "hard_samples_extracted",
            num_hard_samples=len(hard_samples),
        )

        return state

    async def _publish_results(
        self,
        state: FraudEvolutionState,
    ) -> FraudEvolutionState:
        """Publish stress test results."""
        results = state.get("test_results", {})

        event = ModelStressTestEvent(
            source=self.name,
            model_version="current",  # Would get from registry
            test_type="synthetic_fraud",
            num_samples_tested=results.get("total_samples", 0),
            detection_rate=results.get("detection_rate", 0.0),
            false_positive_rate=results.get("false_positive_rate", 0.0),
            vulnerabilities_found=state.get("vulnerabilities", []),
        )

        await self.publish_event(event)

        state["status"] = "completed"
        state["result"] = {
            "test_results": results,
            "vulnerabilities": state.get("vulnerabilities", []),
            "hard_samples_count": len(state.get("hard_samples", [])),
        }

        return state

    async def process(
        self,
        generation_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Run fraud evolution cycle.

        Args:
            generation_config: Optional generation configuration.

        Returns:
            Evolution results with vulnerabilities.
        """
        initial_state = FraudEvolutionState(
            **self._create_initial_state(),
            generation_config=generation_config or {},
            generated_samples=[],
            test_results=None,
            vulnerabilities=[],
            hard_samples=[],
        )

        final_state = await self._run_graph(initial_state)
        return final_state.get("result", {})

    async def get_hard_samples(self) -> list[dict[str, Any]]:
        """
        Get hard samples from last evolution run.

        Returns:
            List of hard sample dictionaries.
        """
        # In production, this would retrieve from storage
        return []

    async def export_for_training(
        self,
        num_samples: int = 100,
    ) -> list[Transaction]:
        """
        Export synthetic samples for training augmentation.

        Args:
            num_samples: Number of samples to export.

        Returns:
            List of synthetic transactions.
        """
        samples = self.generative_model.generate(
            num_samples=num_samples,
            condition={"purpose": "training_augmentation"},
        )
        return samples
