"""SHAP and feature-importance explainability for predictions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance


@dataclass
class FeatureContribution:
    feature: str
    impact: float


def explain_tree_model(model, features: pd.DataFrame, top_k: int = 10) -> list[FeatureContribution]:
    """SHAP TreeExplainer for XGBoost / RandomForest."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(features)
    if isinstance(shap_values, list):
        values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        values = shap_values

    row_values = values[0] if len(values.shape) > 1 else values
    pairs = sorted(
        zip(features.columns, row_values),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )[:top_k]
    return [FeatureContribution(feature=str(f), impact=float(v)) for f, v in pairs]


def explain_svm_model(model, scaled_features: np.ndarray, feature_names: list[str], top_k: int = 10):
    """Permutation importance fallback for SVM (faster than Kernel SHAP)."""
    sample = scaled_features[: min(50, len(scaled_features))]
    y_dummy = model.predict(sample)
    result = permutation_importance(model, sample, y_dummy, n_repeats=5, random_state=42)
    pairs = sorted(
        zip(feature_names, result.importances_mean),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )[:top_k]
    return [FeatureContribution(feature=str(f), impact=float(v)) for f, v in pairs]


def contributions_to_dict(items: list[FeatureContribution]) -> list[dict]:
    return [{"feature": item.feature, "impact": round(item.impact, 6)} for item in items]
