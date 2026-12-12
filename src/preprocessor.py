"""Clinical CSV cleaning and leakage-safe model preparation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


MISSING_TOKENS = {"", "?", "na", "n/a", "null", "none", "\t?"}
TARGET_CANDIDATES = (
    "stage",
    "ckd_stage",
    "progression",
    "progression_stage",
    "classification",
    "class",
    "target",
    "label",
)


@dataclass
class PreparedData:
    """Raw split data plus fitted-schema metadata for the model pipeline."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]
    feature_transformer: ColumnTransformer
    class_names: list[str]
    label_mapping: dict[str, str]
    target_column: str
    summary: dict[str, Any]


def _clean_cell(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value.strip().lower()
        return np.nan if cleaned in MISSING_TOKENS else cleaned
    return value


def _find_target(columns: list[str]) -> str:
    for candidate in TARGET_CANDIDATES:
        if candidate in columns:
            return candidate
    for column in columns:
        if any(token in column for token in ("stage", "class", "target", "progress")):
            return column
    raise ValueError(
        "Could not identify the outcome column. Expected a column named "
        "stage, ckd_stage, progression, classification, class, target, or label."
    )


def _class_order(value: str) -> tuple[int, int | str]:
    stage_match = re.search(r"(?:stage\s*)?([1-5])", value)
    if stage_match and ("stage" in value or value.isdigit()):
        return (0, int(stage_match.group(1)))
    if any(token in value for token in ("notckd", "no ckd", "healthy", "normal", "no disease")):
        return (1, 0)
    risk_order = {"low": 1, "mild": 1, "moderate": 2, "medium": 2, "high": 3, "severe": 4}
    for token, rank in risk_order.items():
        if token in value:
            return (2, rank)
    if "ckd" in value:
        return (3, value)
    return (4, value)


def _display_class(value: str) -> str:
    stage_match = re.search(r"(?:stage\s*)?([1-5])", value)
    if stage_match and ("stage" in value or value.isdigit()):
        return f"Stage {stage_match.group(1)}"
    if any(token in value for token in ("notckd", "no ckd", "healthy", "normal", "no disease")):
        return "No CKD"
    if value == "ckd":
        return "CKD present (stage not recorded)"
    for token, label in (
        ("low", "Low risk"),
        ("mild", "Mild risk"),
        ("moderate", "Moderate risk"),
        ("medium", "Moderate risk"),
        ("high", "High risk"),
        ("severe", "Severe risk"),
    ):
        if token in value:
            return label
    return value.replace("_", " ").title()


def make_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    missing_strategy: str,
) -> ColumnTransformer:
    """Create the feature transformer; numeric NaNs may route natively."""
    if missing_strategy not in {"Native NaN Split", "Median/Mode Imputation"}:
        raise ValueError(f"Unknown missing-value strategy: {missing_strategy}")

    if missing_strategy == "Median/Mode Imputation":
        numeric_transformer: Any = Pipeline(
            [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
        )
    else:
        numeric_transformer = "passthrough"

    categorical_transformer = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(("numeric", numeric_transformer, numeric_features))
    if categorical_features:
        transformers.append(
            ("categorical", categorical_transformer, categorical_features)
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def prepare_dataset(
    raw_data: pd.DataFrame,
    missing_strategy: str = "Native NaN Split",
    target_column: str | None = None,
) -> PreparedData:
    """Clean a clinical dataset and produce a stratified 80/20 data split."""
    if raw_data.empty:
        raise ValueError("The uploaded dataset has no rows.")

    before_rows = len(raw_data)
    frame = raw_data.copy()
    frame.columns = [
        re.sub(r"\s+", "_", str(column).strip().lower()) for column in frame.columns
    ]
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError("Column names must be unique after whitespace normalization.")
    frame = frame.apply(lambda column: column.map(_clean_cell))

    detected_target = target_column or _find_target(list(frame.columns))
    if detected_target not in frame.columns:
        raise ValueError(f"Target column '{detected_target}' was not found.")

    id_columns = [
        column
        for column in frame.columns
        if column != detected_target
        and (
            column in {"id", "record_id", "patient_id", "unnamed:_0"}
            or column.endswith("_id")
        )
    ]
    frame = frame.drop(columns=id_columns)
    frame = frame.dropna(subset=[detected_target]).copy()
    if frame.empty:
        raise ValueError("No rows have a usable outcome label.")

    raw_labels = frame[detected_target].astype(str)
    ordered_labels = sorted(raw_labels.unique().tolist(), key=_class_order)
    label_mapping = {value: _display_class(value) for value in ordered_labels}
    if len(set(label_mapping.values())) != len(label_mapping):
        label_mapping = {value: value.replace("_", " ").title() for value in ordered_labels}
    class_names = [label_mapping[value] for value in ordered_labels]
    label_to_index = {value: index for index, value in enumerate(ordered_labels)}
    y = raw_labels.map(label_to_index).astype(int).rename(detected_target)

    X = frame.drop(columns=[detected_target]).copy()
    numeric_features: list[str] = []
    categorical_features: list[str] = []
    for column in X.columns:
        original_nonmissing = X[column].notna()
        numeric_values = pd.to_numeric(X[column], errors="coerce")
        convertible = int(numeric_values.notna().sum())
        original_count = int(original_nonmissing.sum())
        conversion_ratio = convertible / original_count if original_count else 0
        if pd.api.types.is_numeric_dtype(X[column]) or conversion_ratio >= 0.8:
            X[column] = numeric_values.astype(float)
            numeric_features.append(column)
        else:
            X[column] = X[column].astype("object")
            categorical_features.append(column)

    if not numeric_features and not categorical_features:
        raise ValueError("No usable predictor columns remain after cleaning.")
    if y.value_counts().min() < 2:
        raise ValueError("Each outcome class needs at least two rows for a stratified split.")

    missing_percentages = (X.isna().mean() * 100).round(2).to_dict()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    summary = {
        "rows_before": before_rows,
        "rows_after": len(frame),
        "rows_removed": before_rows - len(frame),
        "id_columns_dropped": id_columns,
        "missing_percentages": missing_percentages,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "missing_strategy": missing_strategy,
        "split": "80% training / 20% test; stratified",
        "target_column": detected_target,
        "preprocessing_steps": [
            "Normalized column names; trimmed and lowercased string values.",
            "Converted blank, ?, NA, null, none, and tab-question-mark tokens to missing values.",
            f"Dropped non-predictive ID columns: {id_columns or 'none detected'}.",
            f"Removed {before_rows - len(frame)} rows with missing outcome labels.",
            "Coerced predominantly numeric predictors to floating-point values.",
            "One-hot encoded categorical predictors; filled missing categories with the mode.",
            (
                "Passed numeric NaNs to Random Forest native routing."
                if missing_strategy == "Native NaN Split"
                else "Imputed numeric values with the median and categories with the mode."
            ),
            "Created an 80/20 stratified train/test split (random_state=42).",
        ],
        "class_counts": {
            label_mapping[value]: int((raw_labels == value).sum())
            for value in ordered_labels
        },
    }
    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        feature_transformer=make_preprocessor(
            numeric_features, categorical_features, missing_strategy
        ),
        class_names=class_names,
        label_mapping=label_mapping,
        target_column=detected_target,
        summary=summary,
    )
