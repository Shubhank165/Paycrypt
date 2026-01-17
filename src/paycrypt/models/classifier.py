"""
Fraud Detection Classifiers.

Implements various fraud detection models including
Transformer-based and Gradient Boosted Decision Tree classifiers.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from paycrypt.core.interfaces import IFraudModel
from paycrypt.core.logging import get_logger

logger = get_logger(__name__)


class BaseFraudClassifier(nn.Module, IFraudModel, ABC):
    """Base class for fraud classifiers."""

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        """
        Initialize base classifier.

        Args:
            input_dim: Input feature dimension.
            hidden_dim: Hidden layer dimension.
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    @abstractmethod
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (logits, features)."""
        pass

    def predict(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Make fraud predictions.

        Args:
            features: Input feature tensor.

        Returns:
            Tuple of (probability scores, confidence scores).
        """
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(features)
            probabilities = torch.sigmoid(logits)
            # Confidence is distance from 0.5
            confidence = torch.abs(probabilities - 0.5) * 2
        return probabilities, confidence

    def get_state_dict(self) -> dict[str, Any]:
        """Get model state for serialization."""
        return {k: v.cpu() for k, v in self.state_dict().items()}

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> None:
        """Load model state from serialization."""
        super().load_state_dict(state_dict, strict=strict)

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance scores."""
        # Base implementation using gradient-based importance
        # Override in specific implementations
        return {}


class FraudClassifier(BaseFraudClassifier):
    """
    Multi-layer perceptron fraud classifier.

    A simple but effective baseline model.
    """

    def __init__(
        self,
        input_dim: int = 45,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.3,
    ) -> None:
        """
        Initialize MLP classifier.

        Args:
            input_dim: Input feature dimension.
            hidden_dim: Hidden layer dimension.
            num_layers: Number of hidden layers.
            dropout: Dropout probability.
        """
        super().__init__(input_dim, hidden_dim)
        self.num_layers = num_layers
        self.dropout = dropout

        # Build layers
        layers = []
        current_dim = input_dim

        for i in range(num_layers):
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            current_dim = hidden_dim

        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Xavier initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input features of shape (batch_size, input_dim).

        Returns:
            Tuple of (logits, hidden features).
        """
        features = self.encoder(x)
        logits = self.classifier(features)
        return logits, features


class TransformerFraudClassifier(BaseFraudClassifier):
    """
    Transformer-based fraud classifier.

    Uses self-attention to capture complex feature interactions.
    Can process single transactions or transaction sequences.
    """

    def __init__(
        self,
        input_dim: int = 45,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        sequence_mode: bool = False,
        max_sequence_length: int = 10,
    ) -> None:
        """
        Initialize Transformer classifier.

        Args:
            input_dim: Input feature dimension.
            hidden_dim: Hidden/embedding dimension.
            num_heads: Number of attention heads.
            num_layers: Number of transformer layers.
            dropout: Dropout probability.
            sequence_mode: Whether to process sequences.
            max_sequence_length: Maximum sequence length.
        """
        super().__init__(input_dim, hidden_dim)
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.sequence_mode = sequence_mode
        self.max_sequence_length = max_sequence_length

        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        # Positional encoding for sequence mode
        if sequence_mode:
            self.positional_encoding = nn.Parameter(
                torch.randn(1, max_sequence_length, hidden_dim) * 0.02
            )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Output layers
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input features.
               - Single mode: (batch_size, input_dim)
               - Sequence mode: (batch_size, seq_length, input_dim)

        Returns:
            Tuple of (logits, hidden features).
        """
        if self.sequence_mode:
            # x: (batch_size, seq_length, input_dim)
            batch_size, seq_len, _ = x.shape

            # Project to hidden dim
            x = self.input_projection(x)

            # Add positional encoding
            x = x + self.positional_encoding[:, :seq_len, :]

            # Apply transformer
            features = self.transformer(x)

            # Use last position for classification
            features = features[:, -1, :]
        else:
            # x: (batch_size, input_dim)
            # Treat each feature as a "token"
            x = self.input_projection(x)

            # Add sequence dimension
            x = x.unsqueeze(1)  # (batch_size, 1, hidden_dim)

            # Apply transformer
            features = self.transformer(x)
            features = features.squeeze(1)

        # Layer norm and classify
        features = self.layer_norm(features)
        logits = self.classifier(features)

        return logits, features

    def get_attention_weights(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Get attention weights for interpretability.

        Args:
            x: Input features.

        Returns:
            List of attention weight tensors per layer.
        """
        # This requires modifying the transformer to return attention weights
        # For now, return empty list
        return []


class GBDTFraudClassifier(IFraudModel):
    """
    Gradient Boosted Decision Tree fraud classifier.

    Wraps sklearn/lightgbm for GBDT-based fraud detection.
    Useful for tabular data with interpretable features.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        use_lightgbm: bool = True,
    ) -> None:
        """
        Initialize GBDT classifier.

        Args:
            n_estimators: Number of boosting rounds.
            max_depth: Maximum tree depth.
            learning_rate: Boosting learning rate.
            use_lightgbm: Whether to use LightGBM (faster) or sklearn.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.use_lightgbm = use_lightgbm
        self._model: Any = None
        self._feature_names: list[str] = []

        self._init_model()

    def _init_model(self) -> None:
        """Initialize the underlying GBDT model."""
        if self.use_lightgbm:
            try:
                import lightgbm as lgb
                self._model = lgb.LGBMClassifier(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    objective="binary",
                    boosting_type="gbdt",
                    verbose=-1,
                )
                logger.info("initialized_lightgbm_classifier")
            except ImportError:
                self.use_lightgbm = False

        if not self.use_lightgbm:
            from sklearn.ensemble import GradientBoostingClassifier
            self._model = GradientBoostingClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
            )
            logger.info("initialized_sklearn_gbdt_classifier")

    def fit(
        self,
        X: np.ndarray | torch.Tensor,
        y: np.ndarray | torch.Tensor,
        feature_names: list[str] | None = None,
    ) -> None:
        """
        Fit the GBDT model.

        Args:
            X: Training features.
            y: Training labels.
            feature_names: Optional feature names.
        """
        if isinstance(X, torch.Tensor):
            X = X.numpy()
        if isinstance(y, torch.Tensor):
            y = y.numpy()

        self._feature_names = feature_names or [f"feature_{i}" for i in range(X.shape[1])]
        self._model.fit(X, y)

        logger.info(
            "gbdt_model_trained",
            n_samples=len(y),
            n_features=X.shape[1],
        )

    def predict(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Make fraud predictions.

        Args:
            features: Input feature tensor.

        Returns:
            Tuple of (probability scores, confidence scores).
        """
        if self._model is None:
            raise ValueError("Model not fitted")

        X = features.numpy() if isinstance(features, torch.Tensor) else features
        probabilities = self._model.predict_proba(X)[:, 1]

        probs_tensor = torch.tensor(probabilities, dtype=torch.float32)
        confidence = torch.abs(probs_tensor - 0.5) * 2

        return probs_tensor, confidence

    def get_feature_importance(self) -> dict[str, float]:
        """Get feature importance scores."""
        if self._model is None:
            return {}

        importances = self._model.feature_importances_
        return {
            name: float(imp)
            for name, imp in zip(self._feature_names, importances)
        }

    def get_state_dict(self) -> dict[str, Any]:
        """Get model state for serialization."""
        import pickle
        return {
            "model_bytes": pickle.dumps(self._model),
            "feature_names": self._feature_names,
            "params": {
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "learning_rate": self.learning_rate,
                "use_lightgbm": self.use_lightgbm,
            },
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load model state from serialization."""
        import pickle
        self._model = pickle.loads(state_dict["model_bytes"])
        self._feature_names = state_dict["feature_names"]


class EnsembleFraudClassifier(IFraudModel):
    """
    Ensemble of fraud classifiers.

    Combines predictions from multiple models for robust fraud detection.
    """

    def __init__(
        self,
        models: list[IFraudModel],
        weights: list[float] | None = None,
        voting: str = "soft",
    ) -> None:
        """
        Initialize ensemble classifier.

        Args:
            models: List of fraud classifiers.
            weights: Optional weights for each model.
            voting: Voting strategy ('soft' or 'hard').
        """
        self.models = models
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.voting = voting

        if len(self.models) != len(self.weights):
            raise ValueError("Number of models must match number of weights")

    def predict(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Make ensemble predictions.

        Args:
            features: Input feature tensor.

        Returns:
            Tuple of (probability scores, confidence scores).
        """
        all_probs = []
        all_confidences = []

        for model, weight in zip(self.models, self.weights):
            probs, conf = model.predict(features)
            all_probs.append(probs * weight)
            all_confidences.append(conf * weight)

        if self.voting == "soft":
            # Weighted average of probabilities
            ensemble_probs = torch.stack(all_probs).sum(dim=0)
            ensemble_conf = torch.stack(all_confidences).sum(dim=0)
        else:
            # Hard voting
            predictions = torch.stack([p > 0.5 for p in all_probs])
            ensemble_probs = predictions.float().mean(dim=0)
            ensemble_conf = torch.abs(ensemble_probs - 0.5) * 2

        return ensemble_probs, ensemble_conf

    def get_feature_importance(self) -> dict[str, float]:
        """Get averaged feature importance across models."""
        importance_sums: dict[str, float] = {}
        count = 0

        for model, weight in zip(self.models, self.weights):
            model_importance = model.get_feature_importance()
            for name, value in model_importance.items():
                importance_sums[name] = importance_sums.get(name, 0.0) + value * weight
            if model_importance:
                count += 1

        if count == 0:
            return {}

        return {k: v / sum(self.weights) for k, v in importance_sums.items()}

    def get_state_dict(self) -> dict[str, Any]:
        """Get ensemble state for serialization."""
        return {
            "models": [m.get_state_dict() for m in self.models],
            "weights": self.weights,
            "voting": self.voting,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Load ensemble state."""
        for model, model_state in zip(self.models, state_dict["models"]):
            model.load_state_dict(model_state)
        self.weights = state_dict["weights"]
        self.voting = state_dict["voting"]
