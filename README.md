# Credit Card Fraud Detection — Linear SVM + SMOTE

A linear support-vector classifier for credit-card fraud, using SMOTE to
handle the extreme class imbalance (492 frauds in 284,807 transactions,
0.17%). The interesting result is not accuracy — predicting "legitimate" for
everything scores 99.83% — but the precision/recall trade-off, and how much
it improves when the decision threshold is tuned properly.

> **History note:** the original notebook/script in this repo were transcribed
> exactly from the author's PDF and are preserved in git history. This
> revision fixes methodology issues found on review (see *Methodology*); the
> numbers below are from re-running the fixed code end to end on the full
> dataset.

## Overview

- 284,807 transactions, 30 numeric features (`Time`, `V1`–`V28`, `Amount`),
  492 frauds (0.172%).
- Stratified 80/20 train–test split (`random_state=42`); the test set is used
  once, for final reporting.
- `StandardScaler` → SMOTE → `LinearSVC` in a single `imblearn` pipeline;
  decision threshold tuned on out-of-fold training scores.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(Kaggle, ULB). The raw `creditcard.csv` is ~150 MB — above GitHub's per-file
limit — so it is **not committed** and is git-ignored. To get it:

```bash
python scripts/download_data.py   # needs a free Kaggle account/API credentials
# or download the zip from Kaggle manually and extract creditcard.csv into data/
```

See [`data/README.md`](data/README.md).

## How to run

```bash
git clone https://github.com/Umair-Nawaz0/svm-credit-card-fraud-detection.git
cd svm-credit-card-fraud-detection
pip install -r requirements.txt
# place creditcard.csv in data/ (see above), then:
jupyter notebook svm-credit-card-fraud-detection.ipynb
# or, without Jupyter:
python svm-credit-card-fraud-detection.py
```

A full run on the complete dataset takes under a minute on a typical laptop.

## Methodology (including leakage fixes)

The original version had a real leakage bug, now fixed:

1. **Scaler leakage.** `StandardScaler` was fit on the full dataset *before*
   the train/test split, so test-set statistics influenced training. The
   split now happens first, and scaler + SMOTE + `LinearSVC` live in one
   `imblearn.pipeline.Pipeline`, so both scaling and resampling are fit on
   training rows only — including inside every cross-validation fold. SMOTE
   is applied only when fitting, never to validation/test rows.
2. **Untuned threshold.** The original used `LinearSVC`'s default threshold,
   producing 1,285 false alarms. The threshold is now chosen to maximise F1
   on 3-fold **out-of-fold scores from the training split only** (chosen
   threshold ≈ 2.35); the test set plays no part in the choice.
3. **Metrics.** PR-AUC (average precision) and a predict-all-legitimate
   baseline are reported alongside precision/recall/F1, and
   `LinearSVC(random_state=42)` makes runs reproducible.

## Results (held-out test set: 56,962 transactions, 98 frauds)

| Metric | Before (original, default threshold) | After: leakage-fixed, default threshold | After: + tuned threshold |
| :--- | :---: | :---: | :---: |
| Accuracy | 0.9773 | 0.9773 | 0.9991 |
| Precision (fraud) | 0.065 | 0.065 | **0.720** |
| Recall (fraud) | 0.908 | 0.908 | 0.786 |
| F1 (fraud) | 0.121 | 0.121 | **0.751** |
| PR-AUC | not reported | **0.730** (prevalence baseline 0.0017) | — |
| Confusion matrix [[TN, FP], [FN, TP]] | [[55,579, 1,285], [9, 89]] | [[55,579, 1,285], [9, 89]] | [[56,834, 30], [21, 77]] |

Read honestly:

- Fixing the scaler leakage barely moved the default-threshold numbers —
  expected with this many rows — but the original numbers were still not
  trustworthy as reported, and the pipeline is now correct by construction.
- The big win is threshold tuning, done without touching the test set:
  false alarms drop from 1,285 to 30 and F1 rises from 0.121 to 0.751, at
  the cost of catching 77 instead of 89 of 98 frauds. Which operating point
  is right depends on the cost of a missed fraud vs. a manual review.
- The predict-all-legitimate baseline scores 0.9983 accuracy with 0 recall —
  a reminder that accuracy is meaningless here.

## Limitations

- Features `V1`–`V28` are anonymised PCA components from one European
  cardholder dataset (September 2013); performance will not transfer
  directly to other issuers or time periods, and there is no temporal
  (train-on-past, test-on-future) validation.
- SMOTE synthesises minority examples in PCA space; whether those synthetic
  points are realistic fraud patterns is debatable, and class weighting is a
  simpler alternative worth comparing.
- Threshold chosen to maximise F1, which weights precision and recall
  equally — a real deployment should optimise an explicit cost model.
- No probability calibration (`LinearSVC` scores are not probabilities).

## Files

- [`svm-credit-card-fraud-detection.ipynb`](svm-credit-card-fraud-detection.ipynb) — executed notebook.
- [`svm-credit-card-fraud-detection.py`](svm-credit-card-fraud-detection.py) — same code as a script.
- [`svm_credit_card_fraud_detection.pdf`](svm_credit_card_fraud_detection.pdf) — original rendered export (pre-fix).
- [`scripts/download_data.py`](scripts/download_data.py) — dataset download helper.
- [`data/README.md`](data/README.md) — dataset source details.

## License

[MIT](LICENSE) © Sardar Umair Nawaz Khan

## Author

**Sardar Umair Nawaz Khan** — GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
