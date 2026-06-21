"""Heart disease prediction service."""

from dataclasses import dataclass

import pandas as pd

from ml.loaders import load_heart_artifacts
from ml.preprocessing import align_features


@dataclass
class HeartPrediction:
    label: str
    probability: float


def predict_heart(frame: pd.DataFrame) -> list[HeartPrediction]:
    artifacts = load_heart_artifacts()
    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]

    data = align_features(frame.drop("target", axis=1, errors="ignore"), feature_names)
    scaled = scaler.transform(data)
    predictions = model.predict(scaled)
    probabilities = model.predict_proba(scaled)

    results = []
    for index, pred in enumerate(predictions):
        label = "Heart disease likely" if int(pred) == 1 else "Heart disease unlikely"
        positive_prob = float(probabilities[index][1])
        results.append(HeartPrediction(label=label, probability=positive_prob))
    return results
