# Context-Aware DP-FL for Zero Trust Architecture

This workspace implements the data-understanding and preprocessing stages of the
research plan using UNSW-NB15.

## Implemented stages

1. **EDA and data-quality analysis**
   - 257,673 combined network-flow records
   - Missing, infinite, duplicate, target, category, correlation, and heavy-tail analysis
   - Leakage decisions for `id`, `label`, and `attack_cat`
   - Repeated-feature-vector investigation
2. **Leakage-aware feature engineering and preprocessing**
   - 70/15/15 group-aware train/validation/test split
   - Mixed-label repeated-vector groups excluded
   - Median imputation and robust scaling for numeric features
   - Most-frequent imputation and unknown-safe one-hot encoding for categoricals
   - Engineered packet, byte, ratio, balance, and log1p features

## Run

```powershell
python scripts/run_data_pipeline.py
python scripts/generate_stage_notebooks.py
```

## Outputs

- `experiments/eda/eda_report.md`
- `experiments/eda/eda_report.json`
- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/processed/test.csv`
- `data/processed/preprocessing_pipeline.joblib`
- `data/processed/preprocessed_arrays.npz`
- `data/processed/preprocessing_report.json`
- `notebooks/01_data_understanding_EDA.ipynb`
- `notebooks/02_preprocessing_feature_engineering.ipynb`
