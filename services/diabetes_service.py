"""Diabetes prediction service."""

from dataclasses import dataclass

import pandas as pd

from ml.loaders import load_diabetes_artifacts
from ml.preprocessing import align_features, encode_diabetes_features

NUMERIC_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]


@dataclass
class DiabetesPrediction:
    label: str
    probability: float


def predict_diabetes(frame: pd.DataFrame) -> list[DiabetesPrediction]:
    artifacts = load_diabetes_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    gender_encoder = artifacts["gender_encoder"]
    smoking_encoder = artifacts["smoking_encoder"]
    feature_names = artifacts["feature_names"]

    data = align_features(frame.drop("diabetes", axis=1, errors="ignore"), feature_names)
    encoded = encode_diabetes_features(data, gender_encoder, smoking_encoder, scaler, NUMERIC_COLS)
    probabilities = model.predict_proba(encoded)

    results = []
    for row in probabilities:
        prob = float(row[1])
        label = "Diabetes likely" if prob >= 0.5 else "Diabetes unlikely"
        results.append(DiabetesPrediction(label=label, probability=prob))
    return results
