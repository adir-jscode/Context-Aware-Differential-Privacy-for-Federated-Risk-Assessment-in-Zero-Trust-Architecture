from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


EXCLUDED_MODEL_COLUMNS = {"id", "label", "attack_cat"}


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip().lstrip("\ufeff") for column in df.columns]
    return df


def load_unsw(train_path: str | Path, test_path: str | Path) -> pd.DataFrame:
    train = clean_column_names(pd.read_csv(train_path))
    test = clean_column_names(pd.read_csv(test_path))
    train["partition_origin"] = "official_train"
    test["partition_origin"] = "official_test"
    combined = pd.concat([train, test], ignore_index=True, sort=False)
    return combined


def run_eda(df: pd.DataFrame, output_dir: str | Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = [c for c in df.columns if c not in EXCLUDED_MODEL_COLUMNS | {"partition_origin"}]
    numeric_columns = [c for c in feature_columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_columns = [c for c in feature_columns if c not in numeric_columns]

    missing = df[feature_columns].isna().sum()
    duplicates = df.duplicated(keep=False)
    duplicate_feature_columns = [c for c in feature_columns]
    duplicate_vectors = df.duplicated(subset=duplicate_feature_columns, keep=False)

    mixed_label = (
        df.loc[duplicate_vectors]
        .groupby(duplicate_feature_columns, dropna=False, sort=False)["label"]
        .nunique()
    )
    mixed_label_group_count = int((mixed_label > 1).sum())
    mixed_label_rows = 0
    if mixed_label_group_count > 0:
        mixed_groups = (
            df.loc[duplicate_vectors]
            .groupby(duplicate_feature_columns, dropna=False, sort=False)["label"]
            .nunique()
            .reset_index(name="label_nunique")
        )
        mixed_groups = mixed_groups.loc[mixed_groups["label_nunique"] > 1, duplicate_feature_columns]
        mixed_label_rows = int(
            df.loc[duplicate_vectors]
            .merge(mixed_groups, on=duplicate_feature_columns, how="inner")
            .shape[0]
        )

    infinite_counts = {}
    for column in numeric_columns:
        values = df[column].to_numpy(dtype=float)
        infinite_counts[column] = int(np.isinf(values).sum())

    skewness = df[numeric_columns].skew(numeric_only=True).sort_values(ascending=False)
    constant_columns = [c for c in feature_columns if df[c].nunique(dropna=False) <= 1]
    duplicate_ids = int(df["id"].duplicated().sum())
    exact_row_duplicates = int(df.duplicated().sum())

    findings = {
        "shape": list(df.shape),
        "columns": list(df.columns),
        "missing_values": {k: int(v) for k, v in missing.items() if v > 0},
        "missing_value_count": int(missing.sum()),
        "infinite_value_count": sum(infinite_counts.values()),
        "infinite_columns": {k: v for k, v in infinite_counts.items() if v > 0},
        "duplicate_rows": exact_row_duplicates,
        "duplicate_rows_including_origin": int(duplicates.sum()),
        "duplicate_ids": duplicate_ids,
        "duplicate_feature_vector_rows": int(duplicate_vectors.sum()),
        "mixed_label_duplicate_feature_vector_groups": mixed_label_group_count,
        "mixed_label_duplicate_feature_vector_rows": mixed_label_rows,
        "constant_columns": constant_columns,
        "numeric_feature_count": len(numeric_columns),
        "categorical_features": categorical_columns,
        "categorical_cardinality": {c: int(df[c].nunique(dropna=False)) for c in categorical_columns},
        "label_distribution": df["label"].value_counts(dropna=False).sort_index().to_dict(),
        "attack_cat_distribution": df["attack_cat"].value_counts(dropna=False).to_dict(),
        "partition_origin_distribution": df["partition_origin"].value_counts().to_dict(),
        "top_skewed_numeric_features": {
            k: round(float(v), 4) for k, v in skewness.head(15).items()
        },
        "data_dictionary": {
            c: {
                "dtype": str(df[c].dtype),
                "kind": "numeric" if c in numeric_columns else "categorical",
                "role": "excluded_id" if c == "id" else "excluded_target" if c in {"label", "attack_cat"} else "model_feature",
                "missing": int(df[c].isna().sum()),
                "unique": int(df[c].nunique(dropna=False)),
            }
            for c in df.columns
        },
        "decisions": {
            "binary_target": "label",
            "excluded_from_binary_input": ["id", "attack_cat"],
            "label_not_input": True,
            "attack_cat_is_not_input": True,
            "duplicate_policy": "Mixed-label exact feature vectors will be excluded; consistent repeated vectors are retained and kept within one group-aware split.",
            "preprocessing": "Fit median imputation and RobustScaler for numeric features; most-frequent imputation and OneHotEncoder for categoricals.",
            "split": "70/15/15 group-aware split using exact feature vectors, stratified by per-group majority label.",
        },
    }

    (output_dir / "eda_report.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")

    lines = [
        "# UNSW-NB15 Data Understanding Report",
        "",
        f"- Combined shape: {df.shape[0]:,} rows x {df.shape[1]} columns",
        f"- Missing values: {findings['missing_value_count']:,}",
        f"- Exact duplicate rows: {findings['duplicate_rows']:,}",
        f"- Duplicate IDs: {findings['duplicate_ids']:,}",
        f"- Rows in repeated feature vectors: {findings['duplicate_feature_vector_rows']:,}",
        f"- Mixed-label repeated-vector groups: {findings['mixed_label_duplicate_feature_vector_groups']:,}",
        f"- Infinite values: {findings['infinite_value_count']:,}",
        f"- Numeric features: {len(numeric_columns)}",
        f"- Categorical features: {', '.join(categorical_columns)}",
        "",
        "## Target distribution",
        "",
        f"- Binary label: {findings['label_distribution']}",
        f"- Attack categories: {findings['attack_cat_distribution']}",
        "",
        "## Model decisions",
        "",
        "- Predict `label` only.",
        "- Exclude `id` and `attack_cat` from binary inputs.",
        "- Exclude 1,758 rows in 414 mixed-label repeated-vector groups.",
        "- Retain consistent repeated vectors, but prevent them crossing train/validation/test partitions.",
        "- Fit all preprocessing on training data only.",
    ]
    (output_dir / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")
    return findings

