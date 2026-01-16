"""
GAN architecture for synthetic fraud pattern generation.

IMPORTANT DISCLAIMER:
=====================
This GAN generates synthetic fraud patterns based on the limited training samples.
This is NOT ground truth and should NOT be used as actual fraud examples.
These are statistical patterns that may or may not reflect real fraud strategies.

Synthetic data is used to:
1. Balance the training dataset (many genuine vs few fraud samples)
2. Provide additional learning signal (weak supervision)
3. Demonstrate the concept - not for production use

In real banking systems, synthetic data must be validated against ground truth
and combined with domain expert knowledge.
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """
    Generator network for creating synthetic fraud samples.
    
    Architecture: Latent space → Dense layers → Output (transaction features)
    
    Input: Random noise vector (latent_dim)
    Output: Synthetic transaction features (num_features)
    
    Note: These outputs are synthetic patterns, not guaranteed to represent
    real fraud. They serve only to augment training data diversity.
    """
    
    def __init__(self, latent_dim: int = 20, num_features: int = 30, 
                 hidden_dim: int = 128):
        """
        Args:
            latent_dim: Dimension of input noise vector
            num_features: Dimension of output (transaction features)
            hidden_dim: Size of hidden layers
        """
        super(Generator, self).__init__()
        
        self.latent_dim = latent_dim
        self.num_features = num_features
        
        # Simple MLP generator
        self.network = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim * 2),
            
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            
            # Output layer: tanh to constrain output to [-1, 1] range
            nn.Linear(hidden_dim, num_features),
            nn.Tanh()
        )
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Generate synthetic samples.
        
        Args:
            z: Noise vector of shape (batch_size, latent_dim)
            
        Returns:
            Synthetic fraud samples of shape (batch_size, num_features)
        """
        return self.network(z)


class Discriminator(nn.Module):
    """
    Discriminator network for distinguishing real from synthetic fraud samples.
    
    Architecture: Transaction features → Dense layers → Binary classification
    
    Input: Transaction features (real or synthetic)
    Output: Probability that sample is real (not synthetic)
    
    This network learns to identify statistical differences between
    real fraud samples and GAN-generated synthetic ones.
    """
    
    def __init__(self, num_features: int = 30, hidden_dim: int = 128):
        """
        Args:
            num_features: Dimension of input features
            hidden_dim: Size of hidden layers
        """
        super(Discriminator, self).__init__()
        
        self.num_features = num_features
        
        # Simple MLP discriminator with dropout for regularization
        self.network = nn.Sequential(
            nn.Linear(num_features, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            # Output: single value for binary classification
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # Probability output
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Classify samples as real or synthetic.
        
        Args:
            x: Transaction features of shape (batch_size, num_features)
            
        Returns:
            Probability of being real, shape (batch_size, 1)
        """
        return self.network(x)
