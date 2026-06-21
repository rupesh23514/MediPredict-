"""Train kidney disease classifier."""

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ml.config import KIDNEY_ARTIFACTS, dataset_path, ensure_dirs
from ml.evaluation import compute_metrics, save_evaluation
from ml.preprocessing import KIDNEY_CATEGORICAL_COLS, clean_kidney_frame

CATEGORICAL_COLS = KIDNEY_CATEGORICAL_COLS


def train():
    ensure_dirs()
    raw = pd.read_csv(dataset_path("kidney"))
    labels = raw["classification"].astype(str).str.strip().str.lower()
    data = clean_kidney_frame(raw.drop(columns=["classification"]))
    data["classification"] = labels.values

    features = data.drop("classification", axis=1)
    target_encoder = LabelEncoder()
    target = target_encoder.fit_transform(data["classification"])
    feature_names = list(features.columns)

    label_encoders = {}
    for col in CATEGORICAL_COLS:
        encoder = LabelEncoder()
        features[col] = encoder.fit_transform(features[col])
        label_encoders[col] = encoder

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    x_train, x_test, y_train, y_test = train_test_split(
        scaled, target, test_size=0.2, random_state=42, stratify=target
    )

    model = xgb.XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        tree_method="hist",
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = compute_metrics(y_test, predictions, probabilities, average="weighted")
    save_evaluation(KIDNEY_ARTIFACTS, y_test, predictions, labels=list(target_encoder.classes_))

    joblib.dump(model, KIDNEY_ARTIFACTS / "model.joblib")
    joblib.dump(scaler, KIDNEY_ARTIFACTS / "scaler.joblib")
    joblib.dump(label_encoders, KIDNEY_ARTIFACTS / "label_encoders.joblib")
    joblib.dump(target_encoder, KIDNEY_ARTIFACTS / "classification_encoder.joblib")
    joblib.dump(feature_names, KIDNEY_ARTIFACTS / "feature_names.joblib")
    joblib.dump(metrics, KIDNEY_ARTIFACTS / "summary_metrics.joblib")
    print(f"Kidney model trained. Accuracy: {metrics['accuracy']:.4f}")
    return metrics


if __name__ == "__main__":
    train()
