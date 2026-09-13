# Credit Card Fraud Detection Using Support Vector Machines (SVM) & SMOTE

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red.svg)](https://imbalanced-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A high-performance anomaly detection and classification pipeline implementing **Linear Support Vector Machines (LinearSVC)** paired with **Synthetic Minority Over-sampling Technique (SMOTE)** to detect credit card fraud in extreme imbalanced scenarios (0.172% fraud prevalence), achieving a **90.82% fraud detection recall rate**.

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#key-highlights)
- [Workflow Architecture](#workflow-architecture)
- [The Extreme Imbalance Problem](#the-extreme-imbalance-problem)
- [SMOTE & Resampling Strategy](#smote--resampling-strategy)
- [Model Architecture & Training](#model-architecture--training)
- [Evaluation & Confusion Matrix](#evaluation--confusion-matrix)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Author](#author)

---

## Overview

Credit card fraud poses multi-billion dollar threats to global financial systems. Detecting fraudulent transactions presents an acute machine learning challenge: out of 284,807 transactions in the benchmark European cardholders dataset, only 492 are fraudulent (a 99.83% to 0.17% class ratio). A naive model predicting all transactions as legitimate would achieve 99.83% accuracy while failing 100% of fraud victims.

This project implements **SMOTE oversampling** on the training partition followed by a high-margin **Linear Support Vector Classifier (LinearSVC)**, prioritizing fraud interception and achieving over **90.8% sensitivity**.

---

## Key Highlights

- **Over 90.8% Fraud Detection**: Intercepted 89 out of 98 fraudulent transactions in an unseen stratified test set.
- **Handling Extreme Class Skew**: Applied SMOTE to balance the training representation without causing data leakage into the test set.
- **Support Vector Optimization**: Exploited maximum margin hyperplane separation via `LinearSVC` across 30 scaled features.
- **Rigorous Stratification**: Maintained identical class ratios across train and test partitions (`stratify=y`).
- **Comprehensive Evaluation**: Analyzed trade-offs between precision, recall, and false alarm rate under severe class imbalance.

---

## Workflow Architecture

```mermaid
flowchart TD
    A["Raw Transaction Dataset<br/>(284,807 transactions, 492 fraud)"] --> B["StandardScaler Normalization<br/>(Normalize Amount & V1-V28)"]
    B --> C["Stratified Train-Test Split<br/>(80% Train / 20% Test)"]
    C --> D["SMOTE Oversampling<br/>(Synthesize Fraud Samples in Train Set)"]
    D --> E["Support Vector Classifier<br/>(LinearSVC Training)"]
    E --> F["Inference on Unseen Test Partition<br/>(56,962 transactions)"]
    F --> G["Metric Computation<br/>(Recall: 90.82%, Acc: 97.73%)"]
    G --> H["Confusion Matrix Generation"]
```

---

## The Extreme Imbalance Problem

In the credit card fraud dataset:
- **Legitimate Transactions (Class 0)**: 284,315 (99.828%)
- **Fraudulent Transactions (Class 1)**: 492 (0.172%)

Features $V_1$ through $V_{28}$ are the result of Principal Component Analysis (PCA) transformations to protect user confidentiality, accompanied by `Time` and `Amount`.

---

## SMOTE & Resampling Strategy

**Synthetic Minority Over-sampling Technique (SMOTE)** overcomes minority underrepresentation by synthesizing new, non-identical instances along the line segments connecting minority $k$-nearest neighbors:

$$x_{new} = x_i + \lambda (x_{zi} - x_i), \quad \lambda \sim U(0, 1)$$

> [!IMPORTANT]
> SMOTE was strictly applied **only to the training partition** (`x_train`, `y_train`). The test partition (`x_test`, `y_test`) remained completely untouched in its authentic natural distribution to prevent data leakage.

---

## Model Architecture & Training

- **Classifier**: Linear Support Vector Classifier (`sklearn.svm.LinearSVC`)
- **Objective Function**: Maximizing the margin between fraud and legitimate transaction vectors:
  
$$\min_{w, b, \xi} \frac{1}{2} ||w||^2 + C \sum_{i=1}^n \xi_i$$

---

## Evaluation & Confusion Matrix

### Performance Metrics (Unseen Test Set: $N = 56,962$)

| Metric | Score | Practical Significance |
| :--- | :---: | :--- |
| **Fraud Recall (Sensitivity)** | **90.82%** | **Intercepted 89 out of 98 fraud attempts** |
| **Overall Accuracy** | **97.73%** | High baseline correctness across entire volume |
| **Precision** | **6.48%** | Controlled false alarm trade-off to capture 90%+ fraud |
| **False Negative Rate** | **9.18%** | Only 9 fraud cases missed out of 56,962 transactions |

### Confusion Matrix

| | Predicted Legitimate (0) | Predicted Fraud (1) |
| :--- | :---: | :---: |
| **Actual Legitimate (0)** | **55,579** (True Negative) | **1,285** (False Positive) |
| **Actual Fraud (1)** | **9** (False Negative) | **89** (True Positive) |

---

## Repository Structure

```plaintext
svm-credit-card-fraud-detection/
├── svm_credit_card_fraud_detection.pdf   # Complete project report & exported notebook
└── README.md                             # Project documentation
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Scikit-Learn
- Imbalanced-Learn (`imblearn`)
- Pandas
- NumPy

### Environment Setup

```bash
pip install pandas numpy scikit-learn imbalanced-learn
```

### Viewing Project Documentation

Inspect the complete experimental pipeline, code executions, and confusion matrices in [`svm_credit_card_fraud_detection.pdf`](./svm_credit_card_fraud_detection.pdf).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
