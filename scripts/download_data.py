"""Download the Credit Card Fraud Detection dataset into data/.

Source: Kaggle mlg-ulb/creditcardfraud (creditcard.csv, ~150 MB).
The file exceeds GitHub's 100 MB per-file limit, so it is not committed.

Requires a free Kaggle account. Either:
  pip install kagglehub   (then run this script), or
  pip install kaggle and place kaggle.json in ~/.kaggle/
"""
import shutil
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TARGET = DATA_DIR / "creditcard.csv"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"Already present: {TARGET}")
        return
    try:
        import kagglehub
    except ImportError:
        raise SystemExit(
            "Install kagglehub first: pip install kagglehub\n"
            "Or download manually from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and extract creditcard.csv into data/."
        )
    path = Path(kagglehub.dataset_download("mlg-ulb/creditcardfraud"))
    src = path / "creditcard.csv"
    shutil.copyfile(src, TARGET)
    print(f"Saved {TARGET} ({TARGET.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
