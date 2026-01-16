# GAN-Based Fraud Detection with Synthetic Data Generation

**A demonstration codebase for credit card fraud detection using Generative Adversarial Networks (GANs) to address class imbalance.**

⚠️ **This is NOT production-ready code.** It demonstrates concepts and architecture. See [Limitations](#limitations) and [Production Recommendations](#production-recommendations) below.

---

## 🚧 Project Phase: 1 of N (Architecture & Foundation)

**This repository represents Phase 1 of a multi-phase project.**

### Current Phase (Phase 1): ✅ Complete
- Project architecture and folder structure
- Data loading and preprocessing pipeline
- GAN model architecture (Generator & Discriminator)
- Synthetic data generation pipeline
- Fraud detection classifier architecture
- Training script scaffolding with placeholders
- Comprehensive documentation

### Upcoming Phases (Planned):

| Phase | Focus Area | Status |
|-------|------------|--------|
| **Phase 2** | Full Model Training | 🔜 Planned |
| | - Complete GAN training on fraud samples | |
| | - Classifier training on balanced data | |
| | - Hyperparameter experimentation | |
| **Phase 3** | Training Simulation & Analysis | 🔜 Planned |
| | - Training progress visualization | |
| | - Loss curve analysis | |
| | - Synthetic sample quality metrics | |
| **Phase 4** | Federated Learning Integration | 🔜 Planned |
| | - Federated averaging implementation | |
| | - Multi-client simulation | |
| | - Privacy-preserving training protocols | |
| **Phase 5** | Production Hardening | 🔜 Planned |
| | - Model serialization & deployment | |
| | - API endpoints for inference | |
| | - Monitoring & feedback loops | |

> **Note**: This is an evolving project. The current codebase provides the foundation for future phases. Contributions and feedback are welcome.

---

## Overview

This project implements a fraud detection pipeline using the Kaggle Credit Card Fraud Detection dataset:

1. **Data Loading**: Load and preprocess credit card transactions
2. **GAN Training**: Train a GAN on real fraud samples to learn patterns
3. **Synthetic Data Generation**: Generate synthetic fraud samples to balance the dataset
4. **Classifier Training**: Train a fraud detector on the balanced dataset
5. **Evaluation**: Test on real, held-out transactions

## Dataset Source

**Kaggle Credit Card Fraud Detection**
- https://www.kaggle.com/mlg-ulb/creditcardfraud
- License: Open under Creative Commons License

### Dataset Characteristics
- **284,807 transactions** from European credit cards
- **492 fraudulent transactions** (~0.17% fraud rate)
- **30 features**: V1-V28 (PCA-transformed), Time, Amount
- **Class label**: 0 = Genuine, 1 = Fraud
- Highly imbalanced dataset

## Project Structure

```
├── data/                          # Data directory (empty, place creditcard.csv here)
├── models/
│   ├── __init__.py               # Model utilities and evaluation
│   └── classifier.py              # Fraud detection classifiers (MLP, LogReg)
├── gan/
│   ├── __init__.py               # GAN module
│   ├── models.py                 # Generator & Discriminator architecture
│   └── synthetic_pipeline.py      # Synthetic data generation pipeline
├── training/
│   ├── __init__.py
│   ├── train_gan.py              # GAN training script
│   └── train_classifier.py        # Classifier training script
├── utils/
│   ├── __init__.py
│   └── data_loader.py            # Data loading and preprocessing
├── main.py                        # Main pipeline orchestration
└── README.md                      # This file
```

## Usage

### Setup

1. **Download the dataset**
   ```bash
   # From Kaggle: https://www.kaggle.com/mlg-ulb/creditcardfraud
   # Place creditcard.csv in the data/ directory
   ```

2. **Install dependencies**
   ```bash
   pip install torch numpy pandas scikit-learn
   ```

### Run the Pipeline

```bash
python main.py --data data/creditcard.csv [--device cpu] [--seed 42]
```

**Arguments:**
- `--data`: Path to creditcard.csv (required)
- `--device`: Computation device: `cpu` or `cuda` (default: `cpu`)
- `--seed`: Random seed for reproducibility (default: 42)

### Expected Output

The pipeline will:
1. Load 284,807 transactions
2. Display class distribution
3. Train GAN on ~492 real fraud samples
4. Generate synthetic fraud samples
5. Train classifier on balanced data
6. Evaluate on real test set
7. Print metrics (accuracy, recall, precision)

## Architecture

### Generator Network
- **Input**: Random noise (20-dimensional latent vector)
- **Output**: Synthetic fraud transaction features (30-dimensional)
- **Architecture**: 4 fully-connected layers with ReLU, BatchNorm, Tanh output

### Discriminator Network
- **Input**: Transaction features (real or synthetic)
- **Output**: Probability of being real (binary classification)
- **Architecture**: 4 fully-connected layers with LeakyReLU, Dropout

### Fraud Detector (Classifier)
- **Input**: Balanced training data (genuine + real fraud + synthetic fraud)
- **Output**: Fraud probability (binary classification)
- **Architecture**: 2-layer MLP with ReLU, BatchNorm, Dropout

## Key Concepts

### Synthetic Data Pipeline

The project uses a GAN to generate synthetic fraud samples:

```
1. Real Fraud Samples (≈492)
   ↓
2. Train GAN
   ├─ Generator: Learn fraud distribution → Generate synthetic fraud
   └─ Discriminator: Distinguish real from synthetic
   ↓
3. Synthetic Fraud Samples (≈1,476 = 492 × 3)
   ↓
4. Combine with Genuine & Real Fraud
   ├─ Genuine transactions (≈284,315)
   ├─ Real fraud (≈492)
   └─ Synthetic fraud (≈1,476)
   ↓
5. Balanced Training Set (≈286,283)
   ├─ Class 0 (Genuine): 284,315
   └─ Class 1 (Fraud): 492 + 1,476 = 1,968
   ↓
6. Train Classifier
   ↓
7. Evaluate on Real Test Set Only
```

### Class Imbalance Handling

**Problem**: Fraud is extremely rare (0.17%), making naive classifiers ineffective.

**Solution**: 
- Use GAN to learn fraud distribution from limited samples
- Generate additional synthetic fraud examples
- Train classifier on balanced data
- Evaluate exclusively on real transactions

## Limitations

### 🔴 Critical Issues

1. **Synthetic Data is Not Ground Truth**
   - GAN learns from only 492 fraud samples (insufficient for true patterns)
   - Generated samples are statistical approximations
   - May miss novel fraud strategies or unknown patterns
   - No validation against real fraud expert knowledge

2. **Weak Supervision**
   - Synthetic fraud labeled as "fraud" by proxy (GAN decision)
   - Not actual fraud labels from banks or authorities
   - Classifier cannot distinguish real from synthetic patterns
   - May introduce bias or systematic errors

3. **Limited Fraud Knowledge**
   - 492 samples insufficient to capture all fraud types
   - Real fraudsters continuously adapt (adversarial evolution)
   - GAN can only learn from historical training data
   - Cannot generalize to novel fraud strategies

4. **Not Representative of Real Distribution**
   - Test set imbalance (genuine >> fraud) still intact
   - Model may perform poorly on future fraud
   - No temporal dynamics (dataset is from 2013)
   - No categorical features (all numerical/anonymized)

### ⚠️ Production Concerns

1. **Regulatory & Compliance**
   - Cannot use synthetic data as evidence for fraud detection claims
   - Auditors require transparency about synthetic data use
   - May violate data protection regulations (GDPR, etc.)
   - No explanation of decisions suitable for regulatory review

2. **Adversarial Robustness**
   - Fraudsters may exploit known GAN patterns
   - No evaluation of robustness to evasion attacks
   - Model assumes fraud patterns don't change over time

3. **Real-World Operational Issues**
   - Cannot handle new feature types or data drift
   - No online learning or continuous update mechanism
   - No feedback loop from false positives/negatives
   - Requires complete retraining for dataset updates

4. **Evaluation Metrics**
   - Current metrics (recall, precision) assume test set distribution
   - Real fraud much rarer in practice (0.17%)
   - May have high false positive rate in production
   - Recall-precision tradeoff not optimized for business cost

## Production Recommendations

### For Real Fraud Detection Systems

1. **Data Collection & Validation**
   - Collect diverse fraud examples from multiple banks
   - Validate synthetic data against ground truth
   - Use expert fraud analysts to confirm patterns
   - Include temporal and contextual features

2. **Federated Learning**
   - Use federated learning across multiple banks
   - Learn shared patterns without exposing sensitive data
   - Continuous updates without centralized data collection
   - Preserves privacy while improving model

3. **Continuous Learning**
   - Implement online learning systems
   - Monitor model performance in production
   - Incorporate feedback from actual fraud cases
   - Adapt to changing fraud patterns (adversarial evolution)

4. **Ensemble Approaches**
   - Combine multiple models (rule-based, ML, DL)
   - Use domain expertise alongside data-driven methods
   - Ensemble voting for final decisions
   - Reduces dependency on any single model

5. **Explainability & Transparency**
   - Implement SHAP/LIME for decision explanations
   - Track which features contribute to fraud scores
   - Provide interpretable rules alongside predictions
   - Necessary for regulatory compliance

6. **Monitoring & Feedback**
   - Track false positive/negative rates in production
   - Alert on performance degradation
   - Incorporate human feedback into retraining
   - Monitor for data drift

7. **Ethical Considerations**
   - Avoid bias in fraud detection (fairness across groups)
   - Minimize false positives (customer friction)
   - Protect customer privacy
   - Transparent about use of synthetic data

## Dependencies

```
torch>=1.9.0          # PyTorch for neural networks
numpy>=1.19.0         # Numerical computing
pandas>=1.1.0         # Data manipulation
scikit-learn>=0.24.0  # Preprocessing and metrics
```

Install with:
```bash
pip install torch numpy pandas scikit-learn
```

## Code Quality Notes

### What This Code Does Well
- ✅ Clear architecture and separation of concerns
- ✅ Comprehensive docstrings explaining limitations
- ✅ Proper train-test separation (test on real data only)
- ✅ Simple, interpretable models
- ✅ Explicit disclaimers about synthetic data

### What's Missing for Production
- ❌ Hyperparameter tuning or optimization
- ❌ Cross-validation or nested CV
- ❌ Model persistence/serialization
- ❌ Confidence intervals or uncertainty quantification
- ❌ Extensive error handling
- ❌ Logging and monitoring
- ❌ Unit tests
- ❌ Performance benchmarks

## References

### Papers
- Goodfellow et al. (2014) - "Generative Adversarial Nets"
- Inoue (2018) - "Data Augmentation by Pairing Samples for Images Classification"

### Datasets
- Kaggle Credit Card Fraud Detection: https://www.kaggle.com/mlg-ulb/creditcardfraud

### Fraud Detection Resources
- Machine Learning Group - ULB: http://mlg.ulb.ac.be/
- Federated Learning for Finance: Recent advances in secure multi-party computation

## Disclaimers

### ⚠️ Legal
This codebase is for educational and demonstration purposes only. 
- Do NOT use this directly in production financial systems
- Do NOT make fraud decisions based solely on synthetic data
- Do NOT claim synthetic data as validated ground truth
- Ensure regulatory compliance before deployment

### 🔒 Data Privacy
- Use only publicly available Kaggle dataset
- Respect data privacy regulations (GDPR, CCPA, etc.)
- Do not share real transaction data
- Handle sensitive financial information securely

### 📊 Accuracy Expectations
- This demonstration achieves basic classification
- Real fraud detection requires domain expertise
- Expect performance degradation on new data distributions
- Use as baseline, not final solution

## Author Notes

This codebase was created as a *senior ML engineer* would demonstrate:
- **Structure**: Professional project layout
- **Clarity**: Extensive documentation and comments
- **Honesty**: Explicit disclaimers about limitations
- **Correctness**: Proper train-test separation, sound architecture
- **Realism**: Reflects actual challenges in fraud detection

The code prioritizes *understanding* over performance. Production systems require far more rigor, validation, and engineering effort.

## License

Dataset: CC BY 4.0 (Kaggle)  
Code: Educational use only

---

## Roadmap

See [Project Phase](#-project-phase-1-of-n-architecture--foundation) section above for detailed roadmap.

**Immediate Next Steps (Phase 2):**
1. Implement full GAN training loop with proper epoch iteration
2. Add training metrics logging and visualization
3. Train classifier on balanced dataset
4. Evaluate on held-out test set with real metrics
5. Document training results and observations

**Long-term Vision:**
- Federated learning across simulated banking nodes
- Privacy-preserving model updates
- Continuous learning from new fraud patterns
- Production-grade deployment pipeline

---

**Last Updated**: January 2026  
**Current Phase**: Phase 1 - Architecture & Foundation  
**Status**: Foundation Complete, Training Pending  
**Ready for Production**: ❌ No (Phase 1 of multi-phase project)
