"""Random Forest benchmarking, evaluation, and SHAP helpers."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import shap
import sklearn
from packaging.version import Version
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessor import PreparedData


@dataclass
class ModelBundle:
    """Trained model and benchmark results shared by both application pages."""

    model: Pipeline
    explainer: shap.TreeExplainer
    comparison: pd.DataFrame
    selected_criterion: str
    selection_reason: str
    test_metrics: dict[str, float]
    feature_names: list[str]
    cv_splits: int


def _make_pipeline(
    data: PreparedData,
    criterion: str,
    n_estimators: int,
    max_depth: int,
) -> Pipeline:
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        criterion=criterion,
        max_features="sqrt",
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(
        [
            ("preprocessor", data.feature_transformer),
            ("classifier", classifier),
        ]
    )


def _probability_auc(y_true: pd.Series, probabilities: np.ndarray) -> float:
    class_count = probabilities.shape[1]
    if class_count == 2:
        return float(roc_auc_score(y_true, probabilities[:, 1]))
    return float(
        roc_auc_score(
            y_true,
            probabilities,
            labels=np.arange(class_count),
            multi_class="ovr",
            average="macro",
        )
    )


def train_and_compare(
    data: PreparedData,
    criterion_mode: str = "Auto-Select Best (Gini vs. Entropy)",
    n_estimators: int = 100,
    max_depth: int = 6,
) -> ModelBundle:
    """Benchmark Gini and Entropy, train the selected model, and initialize SHAP."""
    if criterion_mode not in {
        "Auto-Select Best (Gini vs. Entropy)",
        "Force Gini",
        "Force Entropy",
    }:
        raise ValueError(f"Unknown criterion mode: {criterion_mode}")
    if data.summary["missing_strategy"] == "Native NaN Split":
        if Version(sklearn.__version__) < Version("1.4"):
            raise RuntimeError(
                "Native Random Forest NaN routing requires scikit-learn >= 1.4. "
                "Choose Median/Mode Imputation or upgrade scikit-learn."
            )

    smallest_class = int(data.y_train.value_counts().min())
    cv_splits = min(5, smallest_class)
    if cv_splits < 2:
        raise ValueError("At least two training examples per outcome class are required.")
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    auc_scorer = "roc_auc" if len(data.class_names) == 2 else "roc_auc_ovr"
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "precision": "precision_macro",
        "recall": "recall_macro",
        "roc_auc": auc_scorer,
    }

    records: list[dict[str, Any]] = []
    for criterion in ("gini", "entropy"):
        start = perf_counter()
        scores = cross_validate(
            _make_pipeline(data, criterion, n_estimators, max_depth),
            data.X_train,
            data.y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        elapsed = perf_counter() - start
        records.append(
            {
                "Criterion": criterion.title(),
                "Accuracy": float(np.mean(scores["test_accuracy"])),
                "Accuracy SD": float(np.std(scores["test_accuracy"])),
                "Macro F1": float(np.mean(scores["test_macro_f1"])),
                "Macro F1 SD": float(np.std(scores["test_macro_f1"])),
                "Precision": float(np.mean(scores["test_precision"])),
                "Precision SD": float(np.std(scores["test_precision"])),
                "Recall": float(np.mean(scores["test_recall"])),
                "Recall SD": float(np.std(scores["test_recall"])),
                "ROC-AUC": float(np.mean(scores["test_roc_auc"])),
                "ROC-AUC SD": float(np.std(scores["test_roc_auc"])),
                "Fit Time (s)": float(np.mean(scores["fit_time"])),
                "Benchmark Time (s)": elapsed,
            }
        )
    comparison = pd.DataFrame(records).set_index("Criterion")

    if criterion_mode == "Force Gini":
        selected = "Gini"
        reason = "Manual override: Gini was selected in the sidebar."
    elif criterion_mode == "Force Entropy":
        selected = "Entropy"
        reason = "Manual override: Entropy was selected in the sidebar."
    else:
        gini_f1 = comparison.loc["Gini", "Macro F1"]
        entropy_f1 = comparison.loc["Entropy", "Macro F1"]
        if np.isclose(gini_f1, entropy_f1, atol=1e-12):
            selected = (
                "Gini"
                if comparison.loc["Gini", "Recall"] >= comparison.loc["Entropy", "Recall"]
                else "Entropy"
            )
            reason = (
                "Macro F1 was tied; the model with the higher cross-validated "
                "macro recall was selected."
            )
        else:
            selected = "Gini" if gini_f1 > entropy_f1 else "Entropy"
            reason = (
                f"{selected} achieved the higher cross-validated Macro F1 "
                f"({comparison.loc[selected, 'Macro F1']:.3f})."
            )

    model = _make_pipeline(data, selected.lower(), n_estimators, max_depth)
    model.fit(data.X_train, data.y_train)
    probabilities = model.predict_proba(data.X_test)
    predictions = model.predict(data.X_test)
    test_metrics = {
        "Accuracy": float(accuracy_score(data.y_test, predictions)),
        "Macro F1": float(f1_score(data.y_test, predictions, average="macro", zero_division=0)),
        "Precision": float(
            precision_score(data.y_test, predictions, average="macro", zero_division=0)
        ),
        "Recall": float(recall_score(data.y_test, predictions, average="macro", zero_division=0)),
        "ROC-AUC": _probability_auc(data.y_test, probabilities),
    }
    fitted_transformer = model.named_steps["preprocessor"]
    feature_names = fitted_transformer.get_feature_names_out().tolist()
    explainer = shap.TreeExplainer(model.named_steps["classifier"])
    return ModelBundle(
        model=model,
        explainer=explainer,
        comparison=comparison,
        selected_criterion=selected,
        selection_reason=reason,
        test_metrics=test_metrics,
        feature_names=feature_names,
        cv_splits=cv_splits,
    )


def class_explanation(
    bundle: ModelBundle,
    data: PreparedData,
    rows: pd.DataFrame,
    class_index: int,
) -> shap.Explanation:
    """Return a single-output SHAP explanation for one outcome class."""
    transformed = bundle.model.named_steps["preprocessor"].transform(rows)
    explanation = bundle.explainer(
        np.asarray(transformed, dtype=float),
        check_additivity=False,
    )
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)
    if values.ndim == 3:
        class_values = values[:, :, class_index]
    elif isinstance(explanation.values, list):
        class_values = np.asarray(explanation.values[class_index])
    else:
        class_values = values

    if base_values.ndim == 2:
        class_base = base_values[:, class_index]
    elif base_values.ndim == 1 and len(base_values) == len(data.class_names):
        class_base = np.repeat(base_values[class_index], len(rows))
    elif base_values.ndim == 1 and len(base_values) == len(rows):
        class_base = base_values
    else:
        class_base = np.repeat(float(base_values.reshape(-1)[class_index]), len(rows))
    return shap.Explanation(
        values=class_values,
        base_values=class_base,
        data=np.asarray(transformed, dtype=float),
        feature_names=bundle.feature_names,
    )


def aggregate_shap_by_feature(
    shap_values: np.ndarray,
    encoded_feature_names: list[str],
    original_features: list[str],
) -> pd.DataFrame:
    """Sum encoded-column contributions back to their clinical input feature."""
    grouped_indices: dict[str, list[int]] = {}
    ordered_features = sorted(original_features, key=len, reverse=True)
    for index, encoded_name in enumerate(encoded_feature_names):
        source_name = next(
            (
                feature
                for feature in ordered_features
                if encoded_name == feature or encoded_name.startswith(f"{feature}_")
            ),
            encoded_name,
        )
        grouped_indices.setdefault(source_name, []).append(index)

    values = np.atleast_2d(np.asarray(shap_values, dtype=float))
    return pd.DataFrame(
        {
            feature: values[:, indices].sum(axis=1)
            for feature, indices in grouped_indices.items()
        }
    )
