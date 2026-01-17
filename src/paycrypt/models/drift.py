"""
Model Drift Detection.

Implements concept drift and data drift detection for
monitoring model performance degradation over time.
"""
from __future__ import annotations
from collections import deque
from datetime import datetime
from typing import Any

import numpy as np
import torch
from scipy import stats

from paycrypt.core.config import settings
from paycrypt.core.interfaces import IDriftDetector
from paycrypt.core.logging import get_logger
from paycrypt.core.models import DriftMetrics, RiskAssessment

logger = get_logger(__name__)


class DriftDetector(IDriftDetector):
    """
    Statistical drift detector for model predictions.

    Uses multiple statistical tests to detect:
    - Feature drift (data distribution changes)
    - Prediction drift (model output distribution changes)
    - Concept drift (relationship between features and labels changes)
    """

    def __init__(
        self,
        window_size: int | None = None,
        drift_threshold: float | None = None,
        reference_window_size: int = 5000,
    ) -> None:
        """
        Initialize drift detector.

        Args:
            window_size: Size of sliding window for detection.
            drift_threshold: Threshold for drift detection.
            reference_window_size: Size of reference distribution.
        """
        self.window_size = window_size or settings.agent.drift_detection_window
        self.drift_threshold = drift_threshold or settings.agent.drift_threshold
        self.reference_window_size = reference_window_size

        # Reference distributions
        self._reference_predictions: deque[float] = deque(maxlen=reference_window_size)
        self._reference_confidences: deque[float] = deque(maxlen=reference_window_size)
        self._reference_labels: deque[int] = deque(maxlen=reference_window_size)

        # Current window
        self._current_predictions: deque[float] = deque(maxlen=window_size)
        self._current_confidences: deque[float] = deque(maxlen=window_size)
        self._current_labels: deque[int] = deque(maxlen=window_size)

        # Tracking
        self._window_start: datetime | None = None
        self._window_end: datetime | None = None
        self._baseline_established = False

        logger.info(
            "drift_detector_initialized",
            window_size=self.window_size,
            threshold=self.drift_threshold,
        )

    def _ks_test(
        self,
        reference: list[float],
        current: list[float],
    ) -> float:
        """
        Perform Kolmogorov-Smirnov test.

        Returns p-value (lower = more drift).
        """
        if len(reference) < 10 or len(current) < 10:
            return 1.0

        statistic, p_value = stats.ks_2samp(reference, current)
        return 1.0 - p_value  # Convert to drift score

    def _psi(
        self,
        reference: list[float],
        current: list[float],
        bins: int = 10,
    ) -> float:
        """
        Calculate Population Stability Index.

        PSI > 0.1 indicates significant drift.
        PSI > 0.25 indicates major drift.
        """
        if len(reference) < bins or len(current) < bins:
            return 0.0

        # Create bins from reference distribution
        _, bin_edges = np.histogram(reference, bins=bins)

        # Calculate proportions for each bin
        ref_counts, _ = np.histogram(reference, bins=bin_edges)
        cur_counts, _ = np.histogram(current, bins=bin_edges)

        ref_props = (ref_counts + 1) / (len(reference) + bins)  # Laplace smoothing
        cur_props = (cur_counts + 1) / (len(current) + bins)

        # Calculate PSI
        psi = np.sum((cur_props - ref_props) * np.log(cur_props / ref_props))
        return float(psi)

    def _calculate_performance_drift(
        self,
        reference_preds: list[float],
        reference_labels: list[int],
        current_preds: list[float],
        current_labels: list[int],
    ) -> dict[str, float]:
        """Calculate performance-based drift metrics."""
        if not reference_labels or not current_labels:
            return {"fp_rate_change": 0.0, "fn_rate_change": 0.0}

        def calculate_rates(preds: list[float], labels: list[int]) -> tuple[float, float]:
            preds_arr = np.array(preds)
            labels_arr = np.array(labels)

            predicted_positive = preds_arr > 0.5
            actual_positive = labels_arr == 1

            # False positive rate
            true_negatives = ~actual_positive
            if true_negatives.sum() > 0:
                fp_rate = (predicted_positive & true_negatives).sum() / true_negatives.sum()
            else:
                fp_rate = 0.0

            # False negative rate
            if actual_positive.sum() > 0:
                fn_rate = (~predicted_positive & actual_positive).sum() / actual_positive.sum()
            else:
                fn_rate = 0.0

            return float(fp_rate), float(fn_rate)

        ref_fp, ref_fn = calculate_rates(reference_preds, reference_labels)
        cur_fp, cur_fn = calculate_rates(current_preds, current_labels)

        return {
            "fp_rate_change": cur_fp - ref_fp,
            "fn_rate_change": cur_fn - ref_fn,
        }

    async def detect(
        self,
        recent_predictions: list[RiskAssessment],
    ) -> DriftMetrics:
        """
        Detect model drift from recent predictions.

        Args:
            recent_predictions: Recent risk assessments.

        Returns:
            Drift metrics including drift scores.
        """
        if not recent_predictions:
            return DriftMetrics(
                model_version="unknown",
                window_start=datetime.utcnow(),
                window_end=datetime.utcnow(),
            )

        # Update current window
        for assessment in recent_predictions:
            self._current_predictions.append(assessment.risk_score)
            self._current_confidences.append(assessment.confidence)
            self._window_end = assessment.assessed_at

        if self._window_start is None:
            self._window_start = recent_predictions[0].assessed_at

        # Check if we have enough data
        if len(self._current_predictions) < self.window_size // 2:
            return DriftMetrics(
                model_version=recent_predictions[0].model_version,
                window_start=self._window_start,
                window_end=self._window_end or datetime.utcnow(),
                sample_count=len(self._current_predictions),
            )

        if not self._baseline_established:
            # Not enough reference data yet
            return DriftMetrics(
                model_version=recent_predictions[0].model_version,
                window_start=self._window_start,
                window_end=self._window_end or datetime.utcnow(),
                sample_count=len(self._current_predictions),
            )

        # Calculate drift scores
        prediction_drift = self._ks_test(
            list(self._reference_predictions),
            list(self._current_predictions),
        )

        confidence_psi = self._psi(
            list(self._reference_confidences),
            list(self._current_confidences),
        )

        # Performance drift (if we have labels)
        perf_drift = self._calculate_performance_drift(
            list(self._reference_predictions),
            list(self._reference_labels),
            list(self._current_predictions),
            list(self._current_labels),
        )

        # Overall concept drift score
        concept_drift = (prediction_drift + confidence_psi) / 2

        # Determine if drift is detected
        drift_detected = (
            prediction_drift > self.drift_threshold
            or confidence_psi > 0.1
        )

        requires_retraining = (
            prediction_drift > self.drift_threshold * 2
            or confidence_psi > 0.25
            or abs(perf_drift["fp_rate_change"]) > 0.1
            or abs(perf_drift["fn_rate_change"]) > 0.1
        )

        metrics = DriftMetrics(
            model_version=recent_predictions[0].model_version,
            feature_drift_score=0.0,  # Would need feature data to calculate
            prediction_drift_score=prediction_drift,
            concept_drift_score=concept_drift,
            false_positive_rate_change=perf_drift["fp_rate_change"],
            false_negative_rate_change=perf_drift["fn_rate_change"],
            window_start=self._window_start,
            window_end=self._window_end or datetime.utcnow(),
            sample_count=len(self._current_predictions),
            drift_detected=drift_detected,
            requires_retraining=requires_retraining,
        )

        logger.info(
            "drift_detection_completed",
            prediction_drift=prediction_drift,
            concept_drift=concept_drift,
            drift_detected=drift_detected,
            requires_retraining=requires_retraining,
        )

        return metrics

    def update_baseline(self, predictions: list[RiskAssessment]) -> None:
        """
        Update the baseline reference distribution.

        Args:
            predictions: Predictions to use as new baseline.
        """
        for assessment in predictions:
            self._reference_predictions.append(assessment.risk_score)
            self._reference_confidences.append(assessment.confidence)

        if len(self._reference_predictions) >= self.reference_window_size // 2:
            self._baseline_established = True
            logger.info(
                "baseline_updated",
                num_samples=len(self._reference_predictions),
            )

    def add_feedback(
        self,
        transaction_id: str,
        predicted_score: float,
        true_label: int,
    ) -> None:
        """
        Add ground truth feedback for performance tracking.

        Args:
            transaction_id: Transaction identifier.
            predicted_score: Model's predicted risk score.
            true_label: True fraud label (0 or 1).
        """
        self._current_labels.append(true_label)
        self._reference_labels.append(true_label)

    def reset(self) -> None:
        """Reset the detector state."""
        self._current_predictions.clear()
        self._current_confidences.clear()
        self._current_labels.clear()
        self._window_start = None
        self._window_end = None


class ConceptDriftDetector(DriftDetector):
    """
    Advanced concept drift detector using ADWIN algorithm.

    ADWIN (ADaptive WINdowing) automatically adjusts window size
    based on detected distribution changes.
    """

    def __init__(
        self,
        delta: float = 0.002,
        **kwargs: Any,
    ) -> None:
        """
        Initialize ADWIN-based detector.

        Args:
            delta: Confidence parameter for change detection.
            **kwargs: Arguments for base detector.
        """
        super().__init__(**kwargs)
        self.delta = delta
        self._buckets: list[list[float]] = [[]]
        self._bucket_totals: list[float] = [0.0]
        self._bucket_counts: list[int] = [0]
        self._total = 0.0
        self._count = 0

    def _add_element(self, value: float) -> bool:
        """
        Add element to ADWIN and check for drift.

        Returns True if drift is detected.
        """
        self._buckets[0].append(value)
        self._bucket_totals[0] += value
        self._bucket_counts[0] += 1
        self._total += value
        self._count += 1

        # Compress buckets
        self._compress_buckets()

        # Check for change
        return self._detect_change()

    def _compress_buckets(self) -> None:
        """Compress buckets when they get too large."""
        max_bucket_size = 32

        for i in range(len(self._buckets)):
            if len(self._buckets[i]) >= max_bucket_size:
                if i + 1 >= len(self._buckets):
                    self._buckets.append([])
                    self._bucket_totals.append(0.0)
                    self._bucket_counts.append(0)

                # Merge into next bucket
                merge_count = len(self._buckets[i]) // 2
                merge_values = self._buckets[i][:merge_count]
                merge_total = sum(merge_values)

                self._buckets[i] = self._buckets[i][merge_count:]
                self._bucket_totals[i] -= merge_total
                self._bucket_counts[i] -= merge_count

                self._buckets[i + 1].extend(merge_values)
                self._bucket_totals[i + 1] += merge_total
                self._bucket_counts[i + 1] += merge_count

    def _detect_change(self) -> bool:
        """Detect change using ADWIN algorithm."""
        if self._count < 10:
            return False

        # Check for change by comparing subwindows
        total_sum = self._total
        total_count = self._count

        running_sum = 0.0
        running_count = 0

        for i in range(len(self._buckets)):
            for value in self._buckets[i]:
                running_sum += value
                running_count += 1

                remaining_sum = total_sum - running_sum
                remaining_count = total_count - running_count

                if remaining_count == 0:
                    continue

                # Calculate means
                mean_left = running_sum / running_count
                mean_right = remaining_sum / remaining_count

                # Calculate cut threshold
                m = 1.0 / running_count + 1.0 / remaining_count
                eps = np.sqrt(2 * m * np.log(2 / self.delta))

                if abs(mean_left - mean_right) > eps:
                    # Drift detected, remove old data
                    self._remove_old_data(running_count)
                    return True

        return False

    def _remove_old_data(self, count: int) -> None:
        """Remove oldest data points."""
        removed = 0
        while removed < count and self._buckets:
            if not self._buckets[-1]:
                self._buckets.pop()
                self._bucket_totals.pop()
                self._bucket_counts.pop()
                continue

            value = self._buckets[-1].pop()
            self._bucket_totals[-1] -= value
            self._bucket_counts[-1] -= 1
            self._total -= value
            self._count -= 1
            removed += 1

    async def detect(
        self,
        recent_predictions: list[RiskAssessment],
    ) -> DriftMetrics:
        """
        Detect drift using ADWIN algorithm.

        Args:
            recent_predictions: Recent risk assessments.

        Returns:
            Drift metrics.
        """
        drift_events = 0

        for assessment in recent_predictions:
            if self._add_element(assessment.risk_score):
                drift_events += 1

        # Get base metrics
        metrics = await super().detect(recent_predictions)

        # Update with ADWIN-specific info
        if drift_events > 0:
            metrics.drift_detected = True
            metrics.concept_drift_score = max(
                metrics.concept_drift_score,
                drift_events / len(recent_predictions),
            )

        return metrics
