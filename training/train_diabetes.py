"""Train diabetes classifier."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from ml.config import DIABETES_ARTIFACTS, dataset_path, ensure_dirs
from ml.evaluation import compute_metrics, save_evaluation

NUMERIC_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]


def train(sample_size: int | None = 20000):
    ensure_dirs()
    data = pd.read_csv(dataset_path("diabetes"))
    if sample_size and len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=42)

    features = data.drop("diabetes", axis=1)
    target = data["diabetes"]
    feature_names = list(features.columns)

    gender_encoder = LabelEncoder()
    smoking_encoder = LabelEncoder()
    features["gender"] = gender_encoder.fit_transform(features["gender"])
    features["smoking_history"] = smoking_encoder.fit_transform(features["smoking_history"])

    scaler = StandardScaler()
    features[NUMERIC_COLS] = scaler.fit_transform(features[NUMERIC_COLS])

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    metrics = compute_metrics(y_test, predictions, probabilities, average="binary")
    save_evaluation(DIABETES_ARTIFACTS, y_test, predictions, labels=["no_diabetes", "diabetes"])

    joblib.dump(model, DIABETES_ARTIFACTS / "model.joblib")
    joblib.dump(scaler, DIABETES_ARTIFACTS / "scaler.joblib")
    joblib.dump(gender_encoder, DIABETES_ARTIFACTS / "gender_encoder.joblib")
    joblib.dump(smoking_encoder, DIABETES_ARTIFACTS / "smoking_encoder.joblib")
    joblib.dump(feature_names, DIABETES_ARTIFACTS / "feature_names.joblib")
    joblib.dump(metrics, DIABETES_ARTIFACTS / "summary_metrics.joblib")
    print(f"Diabetes model trained. Accuracy: {metrics['accuracy']:.4f}")
    return metrics


if __name__ == "__main__":
    train()
