"""
PROJECT STRUCTURE & QUICK REFERENCE

Folder Layout:
==============
Brainwave2k26/
├── README.md                      # Complete documentation with disclaimers
├── main.py                        # Main pipeline orchestration
├── requirements.txt               # Python dependencies
│
├── data/                          # Data directory (place creditcard.csv here)
│
├── gan/                           # GAN components
│   ├── __init__.py
│   ├── models.py                  # Generator & Discriminator networks
│   └── synthetic_pipeline.py      # Synthetic data generation & balancing
│
├── models/                        # Fraud detection classifiers
│   ├── __init__.py               # Utilities: evaluate_classifier(), etc.
│   └── classifier.py              # FraudDetectionMLP, LogisticRegression
│
├── training/                      # Training scripts
│   ├── __init__.py
│   ├── train_gan.py              # GAN training orchestration
│   └── train_classifier.py        # Classifier training & evaluation
│
└── utils/                         # Utilities
    ├── __init__.py
    └── data_loader.py             # Data loading, preprocessing, splitting


Key Components:
===============

1. DATA LOADING (utils/data_loader.py)
   - load_creditcard_data()          Load CSV, extract features & labels
   - preprocess_data()               Scaling, train-test split
   - separate_fraud_and_genuine()    Class separation
   - create_torch_dataloader()       Convert to PyTorch DataLoader

2. GAN ARCHITECTURE (gan/models.py)
   - Generator                       Generates synthetic fraud samples
   - Discriminator                   Classifies real vs synthetic

3. SYNTHETIC DATA PIPELINE (gan/synthetic_pipeline.py)
   - generate_synthetic_fraud_samples()  Create synthetic samples from generator
   - create_balanced_dataset()           Combine real + synthetic
   - shuffle_balanced_data()             Prepare for training

4. CLASSIFIERS (models/classifier.py)
   - FraudDetectionMLP               2-layer neural network (main model)
   - FraudDetectionLogisticRegression Linear baseline

5. TRAINING (training/train_gan.py, training/train_classifier.py)
   - train_gan()                     Train Generator & Discriminator
   - validate_gan_outputs()          Check synthetic sample quality
   - train_classifier()              Train fraud detector on balanced data
   - evaluate_on_test_set()          Evaluate on real data only

6. UTILITIES (models/__init__.py)
   - evaluate_classifier()           Compute metrics on test set
   - print_evaluation_report()       Format and display results

7. MAIN PIPELINE (main.py)
   - Orchestrates entire workflow: Load → Train GAN → Generate synthetic →
     Balance data → Train classifier → Evaluate


Data Flow:
==========

creditcard.csv (Kaggle)
    ↓
[Load & Preprocess]
    ├─→ X_train, y_train (split, scaled)
    ├─→ X_test, y_test (real data, for evaluation only)
    │
[Separate Classes]
    ├─→ genuine_train (284,315 samples)
    └─→ fraud_train (492 samples)
    │
[Train GAN]
    ├─→ Generator: learns fraud distribution
    ├─→ Discriminator: learns to distinguish
    │
[Generate Synthetic Fraud]
    └─→ synthetic_fraud (≈1,476 samples, 3x real fraud)
    │
[Create Balanced Dataset]
    ├─→ genuine_train (284,315)
    ├─→ fraud_train (492)
    ├─→ synthetic_fraud (1,476)
    └─→ X_train_balanced, y_train_balanced
    │
[Train Classifier]
    └─→ FraudDetectionMLP trained on balanced data
    │
[Evaluate]
    └─→ Test on real X_test, y_test only


Critical Disclaimers:
=====================
1. ⚠️  Synthetic data is NOT ground truth
   - Generated patterns may not reflect real fraud
   - Should be validated by domain experts
   
2. ⚠️  Weak supervision
   - Synthetic labels assigned by GAN, not real fraud labels
   - May introduce bias or miss novel patterns
   
3. ⚠️  NOT production-ready
   - For demonstration purposes only
   - Real systems need continuous learning & federated approaches
   - Requires regulatory validation & expert oversight

4. ⚠️  See README.md for full limitations


Running the Code:
=================
python main.py --data data/creditcard.csv [--device cpu] [--seed 42]

Requirements:
pip install torch numpy pandas scikit-learn


Files by Purpose:
=================

DEMONSTRATION ARCHITECTURE:
  gan/models.py                  → Generator & Discriminator
  models/classifier.py           → Simple MLP classifier
  main.py                        → Shows complete pipeline

DATA HANDLING:
  utils/data_loader.py           → All data operations
  
TRAINING:
  training/train_gan.py          → GAN orchestration
  training/train_classifier.py   → Classifier orchestration
  
UTILITIES:
  models/__init__.py             → Evaluation & reporting
  gan/synthetic_pipeline.py      → Data balancing

DOCUMENTATION:
  README.md                      → Comprehensive docs & disclaimers
  requirements.txt               → Dependencies
"""
