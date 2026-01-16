"""
Fraud detection classifier models.

This module contains simple classifiers for fraud detection.
The architecture is intentionally simple for clarity and explainability.
"""

import torch
import torch.nn as nn


class FraudDetectionMLP(nn.Module):
    """
    Simple Multi-Layer Perceptron for fraud detection.
    
    Architecture: Input → Hidden → Output (Binary Classification)
    
    This is a straightforward model designed for clarity and interpretability.
    In production, more sophisticated architectures would be needed, but this
    demonstrates the core concept.
    """
    
    def __init__(self, num_features: int = 30, hidden_dim: int = 64):
        """
        Args:
            num_features: Number of input features (transaction features)
            hidden_dim: Size of hidden layers
        """
        super(FraudDetectionMLP, self).__init__()
        
        self.num_features = num_features
        
        # Simple 2-layer MLP
        self.network = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Dropout(0.2),
            
            # Output: binary classification (fraud or genuine)
            nn.Linear(hidden_dim // 2, 2)  # 2 classes
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify transactions as fraud or genuine.
        
        Args:
            x: Transaction features of shape (batch_size, num_features)
            
        Returns:
            Logits for 2 classes (genuine=0, fraud=1), shape (batch_size, 2)
        """
        return self.network(x)


class FraudDetectionLogisticRegression(nn.Module):
    """
    Simple Logistic Regression for fraud detection.
    
    This serves as a baseline model. Linear models are interpretable because
    we can examine feature weights directly.
    """
    
    def __init__(self, num_features: int = 30):
        """
        Args:
            num_features: Number of input features
        """
        super(FraudDetectionLogisticRegression, self).__init__()
        
        # Single linear layer with sigmoid for binary classification
        self.linear = nn.Linear(num_features, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify transactions using logistic regression.
        
        Args:
            x: Transaction features of shape (batch_size, num_features)
            
        Returns:
            Probability of fraud, shape (batch_size, 1)
        """
        return torch.sigmoid(self.linear(x))
