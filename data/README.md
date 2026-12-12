# Dataset

**Credit Card Fraud Detection** (ULB) — Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- Expected file: `creditcard.csv` (284,807 rows, 31 columns: `Time`, `V1`-`V28`,
  `Amount`, target `Class`; 492 frauds).
- The raw file is about 150 MB (150,828,752 bytes), which exceeds GitHub's 100 MB
  per-file limit, so it is **not committed** to this repository.
- Run `python scripts/download_data.py` to download it into this `data/` directory
  (requires a free Kaggle account and API credentials), or download the zip manually
  from the Kaggle page above and extract `creditcard.csv` here.
