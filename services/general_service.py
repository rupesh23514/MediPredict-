"""General multi-disease symptom prediction service."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.constants import DISEASE_ASSOCIATIONS
from ml.loaders import load_general_artifacts
from ml.preprocessing import align_features


@dataclass
class PredictionResult:
    disease: str
    probability: float


def predict_from_symptoms(frame: pd.DataFrame, top_n: int = 7) -> list[PredictionResult]:
    artifacts = load_general_artifacts()
    model = artifacts["model"]
    label_encoder = artifacts["label_encoder"]

    features = frame.drop("prognosis", axis=1, errors="ignore")
    expected = list(model.get_booster().feature_names)
    features = align_features(features, expected, fill_value=0)

    probabilities = model.predict_proba(features)[0]
    top_indices = np.argsort(probabilities)[-top_n:][::-1]
    labels = label_encoder.inverse_transform(top_indices)

    return [
        PredictionResult(disease=str(label), probability=float(probabilities[index]))
        for label, index in zip(labels, top_indices)
    ]


def related_diseases(predictions: list[str]) -> dict[str, list[str]]:
    return {
        disease: DISEASE_ASSOCIATIONS.get(disease, [])
        for disease in predictions
        if disease in DISEASE_ASSOCIATIONS
    }
