from __future__ import annotations

import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.model_selection import train_test_split


EXCLUDED_COLUMNS = ["id", "label", "attack_cat", "partition_origin"]


def engineer_network_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    spkts = result["spkts"].clip(lower=0)
    dpkts = result["dpkts"].clip(lower=0)
    sbytes = result["sbytes"].clip(lower=0)
    dbytes = result["dbytes"].clip(lower=0)

    result["total_packets"] = spkts + dpkts
    result["total_bytes"] = sbytes + dbytes
    result["packet_ratio"] = spkts / (dpkts + 1.0)
    result["byte_ratio"] = sbytes / (dbytes + 1.0)
    result["source_bytes_per_packet"] = sbytes / (spkts + 1.0)
    result["destination_bytes_per_packet"] = dbytes / (dpkts + 1.0)
    result["source_destination_byte_balance"] = (sbytes - dbytes) / (sbytes + dbytes + 1.0)

    for column in ["dur", "total_packets", "total_bytes", "sbytes", "dbytes", "rate", "sload", "dload"]:
        if column in result:
            result[f"log1p_{column}"] = np.log1p(result[column].clip(lower=0))
    return result


def _feature_signature(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    signatures = []
    for values in df[feature_columns].itertuples(index=False, name=None):
        text = "\x1f".join("" if pd.isna(v) else str(v) for v in values)
        signatures.append(hashlib.sha1(text.encode("utf-8")).hexdigest())
    return np.asarray(signatures)


def leakage_safe_split(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_columns = [c for c in df.columns if c not in EXCLUDED_COLUMNS]
    df = engineer_network_features(df)
    feature_columns = [c for c in df.columns if c not in EXCLUDED_COLUMNS]
    df["_feature_signature"] = _feature_signature(df, feature_columns)

    signature_table = df.groupby("_feature_signature", sort=False)["label"].agg(["nunique", "size"])
    ambiguous = signature_table.index[signature_table["nunique"] > 1]
    df = df.loc[~df["_feature_signature"].isin(ambiguous)].copy()

    group_frame = (
        df.groupby("_feature_signature", sort=False)
        .agg(group_label=("label", lambda values: int(values.mode().iloc[0])), group_size=("label", "size"))
        .reset_index()
    )

    remaining, test_groups = train_test_split(
        group_frame,
        test_size=0.15,
        random_state=seed,
        stratify=group_frame["group_label"],
    )
    train_groups, validation_groups = train_test_split(
        remaining,
        test_size=0.1764705882,
        random_state=seed,
        stratify=remaining["group_label"],
    )

    def select(groups: pd.DataFrame) -> pd.DataFrame:
        selected = df["_feature_signature"].isin(groups["_feature_signature"])
        return df.loc[selected].drop(columns="_feature_signature").copy()

    train = select(train_groups)
    validation = select(validation_groups)
    test = select(test_groups)

    return train, validation, test


def build_preprocessing_pipeline(
    df: pd.DataFrame,
) -> tuple[ColumnTransformer, list[str], list[str], list[str]]:
    feature_columns = [c for c in df.columns if c not in EXCLUDED_COLUMNS]
    numeric_columns = [c for c in feature_columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_columns = [c for c in feature_columns if c not in numeric_columns]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    pipeline = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])
    return pipeline, feature_columns, numeric_columns, categorical_columns


def run_preprocessing(
    df: pd.DataFrame,
    output_dir: str | Path,
    seed: int = 42,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train, validation, test = leakage_safe_split(df, seed)
    pipeline, feature_columns, numeric_columns, categorical_columns = build_preprocessing_pipeline(train)

    X_train = pipeline.fit_transform(train[feature_columns])
    X_validation = pipeline.transform(validation[feature_columns])
    X_test = pipeline.transform(test[feature_columns])

    y_train = train["label"].to_numpy(dtype=np.int64)
    y_validation = validation["label"].to_numpy(dtype=np.int64)
    y_test = test["label"].to_numpy(dtype=np.int64)

    joblib.dump(pipeline, output_dir / "preprocessing_pipeline.joblib")
    np.savez_compressed(
        output_dir / "preprocessed_arrays.npz",
        X_train=X_train,
        X_validation=X_validation,
        X_test=X_test,
        y_train=y_train,
        y_validation=y_validation,
        y_test=y_test,
    )

    train.to_csv(output_dir / "train.csv", index=False)
    validation.to_csv(output_dir / "validation.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    feature_names = pipeline.get_feature_names_out().tolist()
    summary = {
        "seed": seed,
        "excluded_columns": EXCLUDED_COLUMNS,
        "feature_count_before_transform": len(feature_columns),
        "numeric_feature_count": len(numeric_columns),
        "categorical_feature_count": len(categorical_columns),
        "engineered_features": [
            "total_packets", "total_bytes", "packet_ratio", "byte_ratio",
            "source_bytes_per_packet", "destination_bytes_per_packet",
            "source_destination_byte_balance",
        ],
        "log_features_applied": [
            "log1p_dur", "log1p_total_packets", "log1p_total_bytes",
            "log1p_sbytes", "log1p_dbytes", "log1p_rate", "log1p_sload", "log1p_dload",
        ],
        "numeric_features": numeric_columns,
        "categorical_features": categorical_columns,
        "transformed_feature_count": len(feature_names),
        "feature_names": feature_names,
        "split_shape": {
            "train": list(train.shape),
            "validation": list(validation.shape),
            "test": list(test.shape),
        },
        "label_distribution": {
            "train": train["label"].value_counts().sort_index().to_dict(),
            "validation": validation["label"].value_counts().sort_index().to_dict(),
            "test": test["label"].value_counts().sort_index().to_dict(),
        },
    }
    (output_dir / "preprocessing_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

