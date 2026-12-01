import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.eda import load_unsw, run_eda
from src.data.preprocessing import run_preprocessing


TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "unsw_train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "raw" / "unsw_test.csv"
EDA_DIR = PROJECT_ROOT / "experiments" / "eda"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    combined = load_unsw(TRAIN_PATH, TEST_PATH)
    eda = run_eda(combined, EDA_DIR)
    preprocessing = run_preprocessing(combined, PROCESSED_DIR, seed=42)
    print(f"EDA rows: {len(combined):,}")
    print(f"EDA report: {EDA_DIR / 'eda_report.md'}")
    print(f"Processed arrays: {PROCESSED_DIR / 'preprocessed_arrays.npz'}")
    print(f"Split shapes: {preprocessing['split_shape']}")
    print(f"Transformed feature count: {preprocessing['transformed_feature_count']}")


if __name__ == "__main__":
    main()

