"""Load trained model artifacts with caching."""

from functools import lru_cache
from pathlib import Path

import joblib

from ml.config import (
    DIABETES_ARTIFACTS,
    GENERAL_ARTIFACTS,
    HEART_ARTIFACTS,
    KIDNEY_ARTIFACTS,
)


def _load(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing artifact: {path}. Run: python -m training.train_all"
        )
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_general_artifacts():
    return {
        "model": _load(GENERAL_ARTIFACTS / "model.joblib"),
        "label_encoder": _load(GENERAL_ARTIFACTS / "label_encoder.joblib"),
    }


@lru_cache(maxsize=1)
def load_heart_artifacts():
    return {
        "model": _load(HEART_ARTIFACTS / "model.joblib"),
        "scaler": _load(HEART_ARTIFACTS / "scaler.joblib"),
        "feature_names": _load(HEART_ARTIFACTS / "feature_names.joblib"),
    }


@lru_cache(maxsize=1)
def load_kidney_artifacts():
    return {
        "model": _load(KIDNEY_ARTIFACTS / "model.joblib"),
        "scaler": _load(KIDNEY_ARTIFACTS / "scaler.joblib"),
        "label_encoders": _load(KIDNEY_ARTIFACTS / "label_encoders.joblib"),
        "classification_encoder": _load(KIDNEY_ARTIFACTS / "classification_encoder.joblib"),
        "feature_names": _load(KIDNEY_ARTIFACTS / "feature_names.joblib"),
    }


@lru_cache(maxsize=1)
def load_diabetes_artifacts():
    return {
        "model": _load(DIABETES_ARTIFACTS / "model.joblib"),
        "scaler": _load(DIABETES_ARTIFACTS / "scaler.joblib"),
        "gender_encoder": _load(DIABETES_ARTIFACTS / "gender_encoder.joblib"),
        "smoking_encoder": _load(DIABETES_ARTIFACTS / "smoking_encoder.joblib"),
        "feature_names": _load(DIABETES_ARTIFACTS / "feature_names.joblib"),
    }
