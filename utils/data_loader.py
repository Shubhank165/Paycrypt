"""
Data loading and preprocessing utilities.

This module handles loading the Kaggle Credit Card Fraud Detection dataset
and applying basic preprocessing (scaling, train-test split).

Labels come directly from the 'Class' column in creditcard.csv:
- Class=0: Genuine transaction
- Class=1: Fraudulent transaction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path
import torch
from torch.utils.data import TensorDataset, DataLoader


def load_creditcard_data(csv_path: str) -> tuple:
    """
    Load the Kaggle credit card fraud detection dataset.
    
    Args:
        csv_path: Path to creditcard.csv
        
    Returns:
        Tuple of (features, labels) as numpy arrays
        
    Note:
        The dataset contains:
        - Time: seconds elapsed between this transaction and the first in the dataset
        - V1-V28: Features derived from PCA (anonymized for privacy)
        - Amount: Transaction amount
        - Class: Target label (0=genuine, 1=fraud)
    """
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Extract features and labels from dataset
    X = df.drop('Class', axis=1).values.astype(np.float32)
    y = df['Class'].values.astype(np.int64)
    
    print(f"Data loaded. Shape: {X.shape}")
    print(f"Class distribution - Genuine: {(y == 0).sum()}, Fraud: {(y == 1).sum()}")
    
    return X, y


def preprocess_data(X: np.ndarray, y: np.ndarray, 
                    test_size: float = 0.2, 
                    random_state: int = 42) -> dict:
    """
    Apply basic preprocessing: scaling and train-test split.
    
    Args:
        X: Feature matrix
        y: Label vector
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        
    Returns:
        Dictionary containing:
        - X_train, X_test, y_train, y_test
        - scaler: Fitted StandardScaler
        
    Note:
        Scaling is important for neural networks and helps them learn faster.
        We scale the entire feature set uniformly.
    """
    print("Applying preprocessing...")
    
    # Split before scaling to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Train set: {X_train_scaled.shape}, Test set: {X_test_scaled.shape}")
    print(f"Train - Genuine: {(y_train == 0).sum()}, Fraud: {(y_train == 1).sum()}")
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler
    }


def separate_fraud_and_genuine(X_train: np.ndarray, 
                               y_train: np.ndarray) -> tuple:
    """
    Separate fraud and genuine transactions for GAN training.
    
    Args:
        X_train: Training features
        y_train: Training labels
        
    Returns:
        Tuple of (genuine_samples, fraud_samples) as numpy arrays
        
    Note:
        GAN will be trained exclusively on fraud samples to learn
        patterns of fraudulent transactions. The imbalance means
        fraud samples are much rarer.
    """
    fraud_mask = y_train == 1
    genuine_mask = y_train == 0
    
    genuine_samples = X_train[genuine_mask]
    fraud_samples = X_train[fraud_mask]
    
    print(f"\nFraud/Genuine separation:")
    print(f"  Genuine: {genuine_samples.shape[0]} samples")
    print(f"  Fraud: {fraud_samples.shape[0]} samples")
    print(f"  Imbalance ratio: {genuine_samples.shape[0] / fraud_samples.shape[0]:.1f}:1")
    
    return genuine_samples, fraud_samples


def create_torch_dataloader(X: np.ndarray, y: np.ndarray = None, 
                           batch_size: int = 32, 
                           shuffle: bool = True) -> DataLoader:
    """
    Create PyTorch DataLoader from numpy arrays.
    
    Args:
        X: Feature matrix
        y: Optional labels
        batch_size: Batch size for training
        shuffle: Whether to shuffle data
        
    Returns:
        PyTorch DataLoader
    """
    X_tensor = torch.FloatTensor(X)
    
    if y is not None:
        y_tensor = torch.LongTensor(y)
        dataset = TensorDataset(X_tensor, y_tensor)
    else:
        dataset = TensorDataset(X_tensor)
    
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
