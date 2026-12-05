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
| **Precision** | 6.48% | 89 of the 1,374 flagged transactions were fraud |
| **F1 (fraud class)** | 0.121 | Low because of the many false alarms |
| **False Positives** | 1,285 | 2.26% of the 56,864 legitimate test transactions flagged for review |
| **False Negative Rate** | **9.18%** | Only 9 fraud cases missed out of 56,962 transactions |
| **Overall Accuracy** | 97.73% | Not informative on its own: predicting "legitimate" for everything scores 99.83% |

Confusion matrix on the 20% stratified test split (56,962 transactions, 98 frauds), from the analysis outputs:

| | Predicted legitimate | Predicted fraud |
| :--- | :---: | :---: |
| **Actual legitimate** | 55,579 | 1,285 |
| **Actual fraud** | 9 | 89 |

Recall, precision and accuracy are the values printed in the analysis; F1 and the false-positive rate are computed from this confusion matrix. With 0.17% fraud, recall, precision and F1 (or precision-recall AUC) are the metrics to judge the model by, not accuracy.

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
pip install -r requirements.txt
```

### Dataset

The analysis uses the [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset from Kaggle (`creditcard.csv`, 284,807 transactions, 492 frauds, features `Time`, `V1`-`V28`, `Amount` and the `Class` label). It is about 150 MB and is not included in this repository; download it from Kaggle and place it next to your notebook.

### Files

The repository contains the exported analysis, [`svm_credit_card_fraud_detection.pdf`](svm_credit_card_fraud_detection.pdf), with the full code and outputs. The source notebook itself is not included.

### Known limitations

- **Scaler leakage:** `StandardScaler` is fit on the full dataset before `train_test_split`, so test-set statistics leak into training. The scaler should be fit on the training split only (for example inside an `imblearn.pipeline.Pipeline` together with SMOTE and the SVM). With this many rows the effect on the scores is likely small, but the reported numbers have not been re-computed with the fix.
- **Reproducibility:** the split and SMOTE use `random_state=42`, but `LinearSVC()` is created without a `random_state`, so results can vary slightly between runs.
- **Fixed decision threshold:** the model uses LinearSVC's default threshold. Tuning it on the decision scores (via a precision-recall curve on validation data) would let you trade some recall for far fewer false alarms.

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
