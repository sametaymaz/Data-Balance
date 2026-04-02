# From Linear to Nonlinear: A New Generation of Data Balancing Techniques for Medical AI

**Paper:** *From Linear to Nonlinear: A New Generation of Data Balancing Techniques for Medical AI*
**Journal:** Scientific Reports
**Status:** Under Review

## Overview

This repository contains the full implementation of a comparative study evaluating ten data balancing strategies for imbalanced medical tabular datasets. Four novel methods are proposed and benchmarked against six established baselines:

| Method | Type |
|--------|------|
| **LSTM-GAN** | Deep generative (proposed) |
| **GRU-GAN** | Deep generative (proposed) |
| **Cubic Interpolation** | Nonlinear oversampling (proposed) |
| **Quadratic Interpolation** | Nonlinear oversampling (proposed) |
| SMOTE | Linear oversampling (baseline) |
| Borderline-SMOTE | Linear oversampling (baseline) |
| ADASYN | Linear oversampling (baseline) |
| SMOTE + Tomek Links | Hybrid (baseline) |
| Tomek Links (Undersampling) | Undersampling (baseline) |
| No Balancing | Baseline |

## Datasets

Seven benchmark medical datasets from the UCI ML Repository:

| Dataset | Samples | Features | Minority % |
|---------|---------|----------|------------|
| Wisconsin Diagnostic Breast Cancer (WDBC) | 569 | 30 | 37.3% |
| Pima Indians Diabetes | 768 | 8 | 34.9% |
| Framingham Heart Study | 3,658 | 15 | 15.2% |
| Stroke Prediction | 4,909 | 10 | 4.3% |
| Chronic Kidney Disease (CKD) | 158 | 24 | 27.2% |
| Wisconsin Prognostic Breast Cancer (WPBC) | 198 | 32 | 23.7% |
| Z-Alizadeh Sani (CAD) | 302 | 54 | 28.8% |

Dataset files are in the `datasets/` directory.

## Repository Structure

```
databalance/
├── databalance.py                  # Core balancing methods: LSTM-GAN, GRU-GAN,
│                                   #   Cubic/Quadratic Interpolation, TLBO feature selector
├── opt.py                          # ML pipeline: data loaders, classifiers, optimizers
├── comprehensive_balancer_analysis.py  # Main comparative analysis (synthetic quality metrics)
├── compute_classifier_metrics.py   # Classification metrics: sensitivity, specificity, AUC, F1
├── ablation.py                     # Ablation study: GAN architecture, polynomial order,
│                                   #   classifier sensitivity, cross-fold stability
├── generate_statistical_tables.py  # Supplementary statistical tables (Wilcoxon tests)
├── generate_figure_s2.py           # Pairwise Wilcoxon heatmap figure
├── run_all_datasets.py             # Run full comparison across all 7 datasets
├── datasets/                       # CSV files for all 7 benchmark datasets
│   ├── wdbc.csv
│   ├── diabetes.csv
│   ├── framingham.csv
│   ├── stroke.csv
│   ├── kidney.csv
│   ├── wpbc.csv
│   └── SAni.csv                    # Z-Alizadeh Sani dataset
└── gan_results/                    # Output directory (auto-created)
```

## Installation

```bash
pip install numpy pandas scikit-learn imbalanced-learn tensorflow matplotlib scipy docx optuna
```

Tested on Python 3.10+, TensorFlow 2.x.

## Quick Start

### Run full comparison across all datasets
```bash
python run_all_datasets.py
```
This evaluates all 10 balancing methods across 7 datasets and saves results to `gan_results/`.

### Compute classification metrics (sensitivity, specificity, AUC)
```bash
python compute_classifier_metrics.py
```

### Run ablation study
```bash
python ablation.py
```

### Generate statistical tables (Wilcoxon tests)
```bash
python generate_statistical_tables.py
```

## Methods

### LSTM-GAN and GRU-GAN
Recurrent GAN architectures that use LSTM and GRU cells as the generator backbone. Unlike feedforward GANs (CTGAN, MLP-GAN), the recurrent units accumulate hidden state across the feature sequence, enabling the model to capture conditional inter-feature dependencies during synthesis.

### Cubic and Quadratic Interpolation
Minority-class samples are sorted along a principal axis and connected by a smooth polynomial curve. New synthetic samples are drawn from uniformly spaced positions along this curve. Cubic splines minimise the second-order energy functional; quadratic interpolation uses a lower-order approximation. Both are deterministic, require no adversarial training, and execute in under 1 second.

### TLBO Feature Selection
Teaching-Learning-Based Optimization (TLBO) is used for wrapper-based feature selection prior to balancing, reducing dimensionality without gradient computation.

## Evaluation Protocol

- **Cross-validation:** Stratified 5-fold CV; balancing applied only to training folds
- **Classifiers:** SVM, KNN, Logistic Regression (best selected per dataset–method pair)
- **Primary metric:** Weighted F1-score
- **Synthetic quality metrics:** KS similarity, Spearman correlation preservation, MMD score, coverage rate, intra-diversity ratio
- **Statistical testing:** Pairwise Wilcoxon signed-rank tests with Holm–Bonferroni correction

## Key Results

- **LSTM-GAN** achieves the highest mean F1-score across all 7 datasets (mean F1 = 0.860 on Framingham, 0.734 on Stroke)
- **Cubic Interpolation** provides the best efficiency–performance trade-off: comparable F1 to SMOTE at ~8× lower computational cost, with no adversarial training overhead
- **No Balancing** causes sensitivity collapse on severely imbalanced datasets (Framingham sensitivity = 8.3%, Stroke = 0.5%)
- Performance gains are largest on severely imbalanced datasets (Stroke 24.7:1, Framingham 6.6:1) and negligible on near-balanced datasets (WDBC 1.7:1)

## Citation

If you use this code, please cite:

```
[Citation will be added upon publication]
```

## License

MIT License — see `LICENSE` for details.
