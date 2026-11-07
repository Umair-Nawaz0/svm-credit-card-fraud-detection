# Credit Card Fraud Detection Using Support Vector Machines (SVM) & SMOTE

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-SMOTE-red.svg)](https://imbalanced-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### The Problem It Solves
Credit card fraud costs financial institutions billions annually, yet fraudulent charges make up just 0.172% of all transactions. In such severe class imbalance (99.83% legitimate vs. 0.17% fraudulent), standard classifiers achieve 99.8% accuracy by labeling every transaction legitimate, letting 100% of fraud slip through undetected.

### How It Solves It
Applies Synthetic Minority Over-sampling Technique (SMOTE) exclusively on the training partition to balance fraud representation without data leakage, followed by a maximum-margin **Linear Support Vector Classifier (LinearSVC)** that reaches a **90.82% fraud detection recall rate**.

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Preprocessed 284,807 European cardholder transactions across 30 continuous features.
  - Mitigated acute class imbalance using SMOTE synthetic minority generation.
  - Trained a high-margin `LinearSVC` model, achieving **90.82% sensitivity** (intercepting 89 out of 98 fraudulent transactions in unseen test evaluations) with **97.73% overall accuracy**.
- **What It Does**:
  - Evaluates transaction vectors in real time against the learned optimal decision hyperplane.
  - Automatically flags high-probability fraudulent attempts for fraud analysts before fund transfer completion.

---

## Performance Summary & Confusion Matrix

| Metric | Score / Value | Financial Impact |
| :--- | :---: | :--- |
| **Fraud Recall (Sensitivity)** | **90.82%** | **Intercepted 89 of 98 fraud attempts** |
| **Overall Accuracy** | **97.73%** | High baseline correctness across entire volume |
| **False Negative Rate** | **9.18%** | Only 9 fraud cases missed out of 56,962 transactions |
| **Precision** | 6.48% | Controlled false alarm trade-off to capture 90%+ fraud |

```mermaid
flowchart LR
    Data["284,807 Transactions<br/>(Only 0.17% Fraud)"] --> SMOTE["SMOTE Oversampling<br/>(Balance Minority Fraud)"]
    SMOTE --> SVM["LinearSVC Hyperplane<br/>Classification"]
    SVM --> Result["90.82% Fraud Caught<br/>(89 / 98 Intercepted)"]
```

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/svm-credit-card-fraud-detection.git
cd svm-credit-card-fraud-detection

# Install dependencies
pip install pandas numpy scikit-learn imbalanced-learn
```

The complete report and confusion matrix diagrams are available in [`svm_credit_card_fraud_detection.pdf`](svm_credit_card_fraud_detection.pdf).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
