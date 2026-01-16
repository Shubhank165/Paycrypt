"""
Main pipeline for GAN-based fraud detection with synthetic data generation.

This script orchestrates the entire workflow:
1. Load and preprocess credit card data from Kaggle dataset
2. Train GAN on real fraud samples to generate synthetic fraud
3. Create balanced training dataset (genuine + real + synthetic fraud)
4. Train fraud detection classifier
5. Evaluate on real held-out test set

CRITICAL DISCLAIMERS:
======================

1. SYNTHETIC DATA LIMITATIONS:
   - Generated samples are statistical patterns from limited fraud data
   - They are NOT ground truth and may not represent real fraud
   - Model learns both real and synthetic patterns without distinguishing

2. WEAK SUPERVISION:
   - Synthetic samples labeled as "fraud" are assigned by proxy (GAN)
   - Not validated against actual fraud patterns
   - May introduce bias or miss novel fraud types

3. NOT PRODUCTION-READY:
   - This is a demonstration codebase
   - Real banking systems need:
     * Expert validation of synthetic data
     * Continuous learning from new fraud patterns
     * Federated learning to share patterns across banks without exposing data
     * Adversarial robustness testing
     * Real-time monitoring and feedback loops

4. CLASS IMBALANCE NOTE:
   - Real fraud is extremely rare (~0.17% in original Kaggle dataset)
   - Synthetic data helps training signal but cannot guarantee accuracy
   - Test evaluation on real data shows true performance

This codebase demonstrates the concept. Production fraud detection requires
domain expertise, regulatory compliance, and continuous validation.

USAGE:
======
python main.py --data path/to/creditcard.csv [--device cpu|cuda] [--seed 42]
"""

import argparse
import sys
from pathlib import Path
import torch
import numpy as np

# Import modules
from utils.data_loader import (
    load_creditcard_data,
    preprocess_data,
    separate_fraud_and_genuine,
    create_torch_dataloader
)
from training.train_gan import train_gan, validate_gan_outputs
from gan.synthetic_pipeline import create_balanced_dataset, shuffle_balanced_data
from training.train_classifier import train_classifier, evaluate_on_test_set


def print_header():
    """Print project header."""
    print("\n" + "="*70)
    print("GAN-BASED FRAUD DETECTION WITH SYNTHETIC DATA GENERATION")
    print("="*70)
    print("Kaggle Credit Card Fraud Detection Dataset")
    print("\nDemonstration Codebase (Not Production-Ready)")
    print("="*70 + "\n")


def print_disclaimers():
    """Print critical disclaimers."""
    print("\n" + "!"*70)
    print("IMPORTANT DISCLAIMERS")
    print("!"*70)
    print("""
1. SYNTHETIC DATA: Generated samples are statistical patterns, NOT ground truth.
   They may not represent real fraud and should be validated by experts.

2. WEAK SUPERVISION: Synthetic fraud labels are assigned by the GAN, not actual
   fraud labels. The model treats synthetic and real fraud identically.

3. NOT PRODUCTION-READY: This codebase demonstrates the concept. Production
   systems require expert validation, federated learning, and continuous updates.

4. CLASS IMBALANCE: Even with synthetic data, fraud remains rare in the dataset.
   The test set uses real data only, showing true performance.

See README.md for detailed limitations and recommendations.
""")
    print("!"*70 + "\n")


def main(csv_path: str, device: str = 'cpu', seed: int = 42):
    """
    Run the complete fraud detection pipeline.
    
    Args:
        csv_path: Path to creditcard.csv
        device: 'cpu' or 'cuda'
        seed: Random seed for reproducibility
    """
    # Set random seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed(seed)
    
    print_header()
    print_disclaimers()
    
    # ========================================================================
    # STEP 1: LOAD AND PREPROCESS DATA
    # ========================================================================
    print("STEP 1: Loading and Preprocessing Data")
    print("-" * 70)
    
    # Check if file exists
    if not Path(csv_path).exists():
        print(f"ERROR: Dataset not found at {csv_path}")
        print("Please download from: https://www.kaggle.com/mlg-ulb/creditcardfraud")
        sys.exit(1)
    
    # Load data
    X, y = load_creditcard_data(csv_path)
    
    # Preprocess
    data_dict = preprocess_data(X, y)
    X_train = data_dict['X_train']
    X_test = data_dict['X_test']
    y_train = data_dict['y_train']
    y_test = data_dict['y_test']
    
    # Separate fraud and genuine
    genuine_train, fraud_train = separate_fraud_and_genuine(X_train, y_train)
    
    # ========================================================================
    # STEP 2: TRAIN GAN ON REAL FRAUD SAMPLES
    # ========================================================================
    print("\n\nSTEP 2: Training GAN on Real Fraud Samples")
    print("-" * 70)
    
    # Train GAN
    generator, discriminator = train_gan(
        fraud_train,
        num_epochs=100,
        batch_size=32,
        latent_dim=20,
        device=device
    )
    
    # Validate GAN outputs
    validate_gan_outputs(generator, num_samples=100, latent_dim=20, device=device)
    
    # ========================================================================
    # STEP 3: CREATE BALANCED DATASET WITH SYNTHETIC DATA
    # ========================================================================
    print("\n\nSTEP 3: Creating Balanced Dataset")
    print("-" * 70)
    
    # Generate synthetic fraud samples
    num_synthetic = len(fraud_train) * 3  # Create 3x synthetic fraud
    X_train_balanced, y_train_balanced = create_balanced_dataset(
        genuine_train,
        fraud_train,
        generator,
        num_synthetic_fraud=num_synthetic,
        latent_dim=20,
        device=device
    )
    
    # Shuffle balanced data
    X_train_balanced, y_train_balanced = shuffle_balanced_data(
        X_train_balanced, y_train_balanced
    )
    
    # ========================================================================
    # STEP 4: TRAIN FRAUD DETECTION CLASSIFIER
    # ========================================================================
    print("\n\nSTEP 4: Training Fraud Detection Classifier")
    print("-" * 70)
    
    classifier = train_classifier(
        X_train_balanced,
        y_train_balanced,
        X_test,
        y_test,
        num_epochs=50,
        batch_size=32,
        learning_rate=0.001,
        device=device
    )
    
    # ========================================================================
    # STEP 5: EVALUATE ON REAL TEST SET
    # ========================================================================
    print("\n\nSTEP 5: Evaluating on Real Held-Out Test Set")
    print("-" * 70)
    
    metrics = evaluate_on_test_set(classifier, X_test, y_test, device=device)
    
    # ========================================================================
    # FINAL REPORT
    # ========================================================================
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    print(f"""
Summary:
--------
✓ Loaded {X.shape[0]:,} transactions from Kaggle dataset
✓ Fraud prevalence: {(y == 1).sum() / len(y) * 100:.2f}%
✓ Trained GAN on {len(fraud_train)} real fraud samples
✓ Generated {num_synthetic} synthetic fraud samples
✓ Created balanced training set with {len(X_train_balanced):,} samples
✓ Trained classifier on balanced data
✓ Evaluated on {len(X_test):,} real test transactions

Test Set Performance:
  Accuracy:        {metrics['accuracy']:.4f}
  Fraud Recall:    {metrics['fraud_recall']:.4f}
  Fraud Precision: {metrics['fraud_precision']:.4f}
  
Important: This is a demonstration codebase. See README.md for limitations.
""")
    print("="*70 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='GAN-based Fraud Detection with Synthetic Data Generation'
    )
    parser.add_argument(
        '--data',
        required=True,
        help='Path to creditcard.csv from Kaggle dataset'
    )
    parser.add_argument(
        '--device',
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device for computation'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    try:
        main(args.data, device=args.device, seed=args.seed)
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
