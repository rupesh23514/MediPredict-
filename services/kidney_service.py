"""Kidney disease prediction service."""

from dataclasses import dataclass

import pandas as pd

from ml.loaders import load_kidney_artifacts
from ml.preprocessing import KIDNEY_CATEGORICAL_COLS, align_features, clean_kidney_frame, encode_kidney_features

CATEGORICAL_COLS = KIDNEY_CATEGORICAL_COLS


@dataclass
class KidneyPrediction:
    label: str
    probability: float


def predict_kidney(frame: pd.DataFrame) -> list[KidneyPrediction]:
    artifacts = load_kidney_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    label_encoders = artifacts["label_encoders"]
    classification_encoder = artifacts["classification_encoder"]
    feature_names = artifacts["feature_names"]

    cleaned = clean_kidney_frame(frame.drop("classification", axis=1, errors="ignore"))
    encoded = encode_kidney_features(cleaned, label_encoders, CATEGORICAL_COLS)
    aligned = align_features(encoded, feature_names)
    scaled = scaler.transform(aligned)
    predictions = model.predict(scaled)
    probabilities = model.predict_proba(scaled)

    results = []
    for index, pred in enumerate(predictions):
        label = classification_encoder.inverse_transform([int(pred)])[0]
        prob = float(probabilities[index][int(pred)])
        results.append(KidneyPrediction(label=str(label), probability=prob))
    return results
