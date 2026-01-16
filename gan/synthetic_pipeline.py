"""
Pipeline for generating synthetic fraud samples and balancing the dataset.

CRITICAL NOTE:
==============
Synthetic data generation is used here to address class imbalance and provide
additional training signal. However, synthetic fraud samples are NOT ground truth.

In production systems:
- Synthetic data must be validated by domain experts
- Real fraud patterns continuously evolve (adversarial adaptation)
- Federated learning would be needed to learn from multiple banks without
  sharing sensitive transaction data
- Synthetic data should be treated as weak supervision, not reliable labels
"""

import numpy as np
import torch
from torch.utils.data import DataLoader


def generate_synthetic_fraud_samples(generator: torch.nn.Module,
                                    num_samples: int,
                                    latent_dim: int = 20,
                                    device: str = 'cpu') -> np.ndarray:
    """
    Generate synthetic fraud samples using the trained generator.
    
    Args:
        generator: Trained Generator network
        num_samples: Number of synthetic samples to generate
        latent_dim: Dimension of latent noise vector
        device: 'cpu' or 'cuda'
        
    Returns:
        Synthetic fraud samples as numpy array of shape (num_samples, num_features)
        
    WARNING:
        These samples are synthetic patterns learned from limited real fraud data.
        They should NOT be treated as actual fraud examples or used for 
        ground truth labeling in any context.
    """
    generator.eval()
    
    synthetic_samples = []
    
    with torch.no_grad():
        # Generate in batches to avoid memory issues
        batch_size = 256
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        for _ in range(num_batches):
            current_batch_size = min(batch_size, num_samples - len(synthetic_samples))
            
            # Sample random noise from standard normal distribution
            z = torch.randn(current_batch_size, latent_dim, device=device)
            
            # Generate synthetic samples
            fake_samples = generator(z)
            
            # Move to CPU and convert to numpy
            synthetic_samples.append(fake_samples.cpu().numpy())
    
    # Concatenate all batches and trim to exact number
    synthetic_data = np.vstack(synthetic_samples)[:num_samples]
    
    return synthetic_data


def create_balanced_dataset(genuine_samples: np.ndarray,
                           fraud_samples: np.ndarray,
                           generator: torch.nn.Module,
                           num_synthetic_fraud: int,
                           latent_dim: int = 20,
                           device: str = 'cpu') -> tuple:
    """
    Create a balanced training dataset by combining genuine, real fraud,
    and synthetic fraud samples.
    
    Args:
        genuine_samples: Real genuine transaction samples
        fraud_samples: Real fraudulent transaction samples
        generator: Trained Generator network
        num_synthetic_fraud: Number of synthetic fraud samples to generate
        latent_dim: Latent dimension for generator
        device: Device for computation
        
    Returns:
        Tuple of (X_balanced, y_balanced) where:
        - X_balanced: Balanced feature matrix
        - y_balanced: Corresponding labels (0=genuine, 1=real or synthetic fraud)
        
    Dataset composition:
        - All genuine samples (class 0)
        - All real fraud samples (class 1)
        - Generated synthetic fraud samples (class 1, but marked as synthetic)
        
    NOTE: The labels do not distinguish between real and synthetic fraud.
    Both are marked as class 1 for training purposes, but synthetic samples
    have WEAK SUPERVISION - they may not reflect true fraud patterns.
    """
    print("\n" + "="*70)
    print("SYNTHETIC DATA GENERATION PIPELINE")
    print("="*70)
    
    # Generate synthetic fraud samples
    print(f"\nGenerating {num_synthetic_fraud} synthetic fraud samples...")
    synthetic_fraud = generate_synthetic_fraud_samples(
        generator, num_synthetic_fraud, latent_dim, device
    )
    
    print(f"Synthetic fraud sample shape: {synthetic_fraud.shape}")
    print(f"Synthetic fraud value ranges:")
    print(f"  Min: {synthetic_fraud.min():.4f}, Max: {synthetic_fraud.max():.4f}")
    print(f"  Mean: {synthetic_fraud.mean():.4f}, Std: {synthetic_fraud.std():.4f}")
    
    # Combine all samples
    print("\nCombining real and synthetic data...")
    X_balanced = np.vstack([
        genuine_samples,           # All genuine
        fraud_samples,             # All real fraud
        synthetic_fraud            # Synthetic fraud (WEAK SUPERVISION)
    ])
    
    # Create labels
    y_balanced = np.concatenate([
        np.zeros(len(genuine_samples), dtype=np.int64),           # Genuine = 0
        np.ones(len(fraud_samples), dtype=np.int64),              # Real fraud = 1
        np.ones(len(synthetic_fraud), dtype=np.int64)             # Synthetic fraud = 1 (*)
    ])
    
    # Print final composition
    print("\nBalanced Dataset Composition:")
    print(f"  Total samples: {len(X_balanced)}")
    print(f"  Genuine (class 0): {(y_balanced == 0).sum()}")
    print(f"  Fraud (class 1): {(y_balanced == 1).sum()}")
    print(f"    - Real fraud: {len(fraud_samples)}")
    print(f"    - Synthetic fraud (*): {len(synthetic_fraud)}")
    print(f"  New class balance ratio: {(y_balanced == 0).sum() / (y_balanced == 1).sum():.2f}:1")
    
    print("\n(*) WARNING: Synthetic fraud samples are weak supervision.")
    print("    They are statistical patterns from limited data, NOT ground truth.")
    print("="*70 + "\n")
    
    return X_balanced, y_balanced


def shuffle_balanced_data(X_balanced: np.ndarray,
                         y_balanced: np.ndarray,
                         random_state: int = 42) -> tuple:
    """
    Shuffle the balanced dataset for training.
    
    Args:
        X_balanced: Balanced feature matrix
        y_balanced: Corresponding labels
        random_state: Seed for reproducibility
        
    Returns:
        Tuple of shuffled (X_balanced, y_balanced)
    """
    np.random.seed(random_state)
    indices = np.random.permutation(len(X_balanced))
    
    return X_balanced[indices], y_balanced[indices]
