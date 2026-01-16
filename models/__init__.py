"""
Model utilities and training helpers.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, List
import numpy as np


def evaluate_classifier(model: nn.Module,
                       test_loader: DataLoader,
                       device: str = 'cpu') -> Dict[str, float]:
    """
    Evaluate classifier on test set.
    
    Args:
        model: Trained classifier model
        test_loader: DataLoader for test set
        device: 'cpu' or 'cuda'
        
    Returns:
        Dictionary with evaluation metrics:
        - accuracy: Proportion of correct predictions
        - fraud_recall: Proportion of actual frauds caught (TP / (TP + FN))
        - fraud_precision: Proportion of detected frauds that are actual (TP / (TP + FP))
        
    Note:
        In fraud detection, recall is often prioritized over precision because
        missing fraud (false negatives) is more costly than blocking genuine
        transactions (false positives).
    """
    model.eval()
    
    total_correct = 0
    total_samples = 0
    true_positives = 0  # Correctly identified fraud
    false_negatives = 0  # Missed fraud
    false_positives = 0  # Genuine flagged as fraud
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            # Forward pass
            outputs = model(batch_x)
            
            # Get predictions
            if outputs.shape[1] == 2:  # MLP with 2 output classes
                predictions = torch.argmax(outputs, dim=1)
            else:  # Logistic regression with 1 output
                predictions = (outputs.squeeze() > 0.5).long()
            
            # Count metrics
            correct = (predictions == batch_y).sum().item()
            total_correct += correct
            total_samples += batch_y.size(0)
            
            # Compute TP, FN, FP for fraud class (class 1)
            fraud_mask = batch_y == 1
            detected_fraud_mask = predictions == 1
            
            true_positives += ((fraud_mask) & (detected_fraud_mask)).sum().item()
            false_negatives += ((fraud_mask) & (~detected_fraud_mask)).sum().item()
            false_positives += ((~fraud_mask) & (detected_fraud_mask)).sum().item()
    
    # Calculate metrics
    accuracy = total_correct / total_samples if total_samples > 0 else 0
    
    # Recall: of all actual frauds, how many did we catch?
    fraud_recall = true_positives / (true_positives + false_negatives) \
        if (true_positives + false_negatives) > 0 else 0
    
    # Precision: of all predicted frauds, how many are actually fraud?
    fraud_precision = true_positives / (true_positives + false_positives) \
        if (true_positives + false_positives) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'fraud_recall': fraud_recall,
        'fraud_precision': fraud_precision,
        'true_positives': true_positives,
        'false_negatives': false_negatives,
        'false_positives': false_positives
    }


def print_evaluation_report(metrics: Dict[str, float]):
    """
    Print formatted evaluation report.
    
    Args:
        metrics: Dictionary of evaluation metrics
    """
    print("\n" + "="*70)
    print("FRAUD DETECTION MODEL EVALUATION")
    print("="*70)
    print(f"Accuracy:         {metrics['accuracy']:.4f}")
    print(f"Fraud Recall:     {metrics['fraud_recall']:.4f}")
    print(f"  (Proportion of actual frauds caught)")
    print(f"Fraud Precision:  {metrics['fraud_precision']:.4f}")
    print(f"  (Proportion of detected frauds that are actual)")
    print(f"\nDetailed Counts:")
    print(f"  True Positives (caught fraud):  {metrics['true_positives']}")
    print(f"  False Negatives (missed fraud): {metrics['false_negatives']}")
    print(f"  False Positives (genuine as fraud): {metrics['false_positives']}")
    print("="*70 + "\n")
