# Credit card fraud detection — leakage-fixed revision.
# The original exact-PDF transcription is preserved in git history.
# Generated from the same cells as the .ipynb; keep the two in sync.

# %% [markdown]
# # Credit Card Fraud Detection — Linear SVM + SMOTE (leakage-fixed)
#
# The original version of this notebook was transcribed exactly from the
# author's PDF and is preserved in git history; this revision fixes methodology
# issues found on review:
#
# - **Scaler leakage removed.** The original fit `StandardScaler` on the full
#   dataset *before* the train/test split. Now the split happens first and the
#   scaler, SMOTE and `LinearSVC` live in one `imblearn` `Pipeline`, so scaling
#   and resampling are fit on training rows only — including inside every
#   cross-validation fold.
# - **SMOTE only ever sees training data** (it is a pipeline step, so CV folds
#   resample their training part only; validation/test rows are never resampled).
# - **Decision threshold tuned without the test set**: out-of-fold scores on the
#   training split pick the threshold that maximises F1. The test set is used
#   once, for final reporting of both the default and tuned thresholds.
# - **PR-AUC (average precision) added**, plus a predict-all-legitimate
#   baseline, because accuracy is meaningless at 0.17% fraud.
# - `LinearSVC(random_state=42)` for reproducibility.

# %% [markdown]
# # Importing libraries

# %%
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn import svm
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.preprocessing import StandardScaler

# %% [markdown]
# # Loading data

# %%
# Kaggle "Credit Card Fraud Detection" (mlg-ulb/creditcardfraud), ~150 MB.
# Download it into data/ (see README / scripts/download_data.py); the raw
# file is intentionally not committed to this repo.
df = pd.read_csv("data/creditcard.csv")
print(df.shape)
print(df["Class"].value_counts())
print("Missing values (total):", int(df.isnull().sum().sum()))

# %% [markdown]
# # Separating input/output and splitting FIRST (before any fitting)

# %%
y = df["Class"]
x = df.drop("Class", axis=1)
# Split before scaling/resampling so no test statistics leak into training.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y)
print("Train:", x_train.shape, "frauds:", int(y_train.sum()))
print("Test: ", x_test.shape, "frauds:", int(y_test.sum()))

# %% [markdown]
# # Pipeline: scaler → SMOTE → LinearSVC
#
# `imblearn`'s Pipeline applies SMOTE only when fitting, never when predicting,
# so validation/test data is scored as-is.

# %%
def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=42)),
        ("svc", svm.LinearSVC(random_state=42)),
    ])

# %% [markdown]
# # Tuning the decision threshold on out-of-fold training scores
#
# `LinearSVC`'s default threshold (score ≥ 0) gives high recall but floods
# analysts with false alarms. We choose the threshold that maximises F1 using
# 3-fold out-of-fold decision scores computed **on the training split only** —
# the test set plays no part in this choice.

# %%
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
oof_scores = cross_val_predict(make_model(), x_train, y_train, cv=cv,
                               method="decision_function")
print(f"Out-of-fold PR-AUC (train): "
      f"{average_precision_score(y_train, oof_scores):.3f}")

precisions, recalls, thresholds = precision_recall_curve(y_train, oof_scores)
f1s = 2 * precisions * recalls / (precisions + recalls + 1e-12)
best = int(np.argmax(f1s[:-1]))
best_threshold = float(thresholds[best])
print(f"Best F1 threshold (from train OOF): {best_threshold:.3f} "
      f"(OOF precision {precisions[best]:.3f}, recall {recalls[best]:.3f}, "
      f"F1 {f1s[best]:.3f})")

# %% [markdown]
# # Fitting the final model on the full training split

# %%
model = make_model()
model.fit(x_train, y_train)
test_scores = model.decision_function(x_test)
print(f"Test PR-AUC: {average_precision_score(y_test, test_scores):.3f} "
      f"(baseline = prevalence = {y_test.mean():.4f})")

# %% [markdown]
# # Final evaluation on the held-out test set (used once)

# %%
def report(name, y_pred):
    print(f"\n{name}")
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"  Recall:    {recall_score(y_test, y_pred):.3f}")
    print(f"  F1:        {f1_score(y_test, y_pred):.3f}")
    print(f"  Confusion matrix [[TN, FP], [FN, TP]]: "
          f"{confusion_matrix(y_test, y_pred).tolist()}")

report("Default threshold (score >= 0), as in the original:",
       (test_scores >= 0).astype(int))
report("Tuned threshold (chosen on training OOF scores only):",
       (test_scores >= best_threshold).astype(int))
report("Baseline: predict all legitimate:",
       np.zeros(len(y_test), dtype=int))
print()
print(classification_report(y_test, (test_scores >= best_threshold).astype(int),
                            target_names=["Legitimate", "Fraud"]))

# %% [markdown]
# The tuned threshold trades some recall for a very large precision gain:
# far fewer false alarms for a modest drop in frauds caught. Which operating
# point is right depends on the relative cost of a missed fraud vs. a manual
# review — the point here is that the choice was made on training data, not by
# peeking at the test set.
