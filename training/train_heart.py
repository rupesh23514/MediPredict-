"""Train heart disease classifier."""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from db.database import SessionLocal, init_db
from db.repository import register_model_version
from ml.config import HEART_ARTIFACTS, dataset_path, ensure_dirs
from ml.evaluation import compute_metrics, save_evaluation
from ml.logging_config import setup_logging
from ml.mlflow_utils import log_metrics_dict, log_sklearn_model, start_training_run

logger = setup_logging("training.heart")


def train():
    ensure_dirs()
    data = pd.read_csv(dataset_path("heart"))
    feature_names = [col for col in data.columns if col != "target"]
    features = data[feature_names]
    target = data["target"]

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    x_train, x_test, y_train, y_test = train_test_split(
        scaled_features, target, test_size=0.2, random_state=42, stratify=target
    )

    with start_training_run("heart", {"model": "SVC", "kernel": "rbf"}) as run:
        model = SVC(kernel="rbf", probability=True, random_state=42)
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]

        metrics = compute_metrics(y_test, predictions, probabilities, average="binary")
        save_evaluation(HEART_ARTIFACTS, y_test, predictions, labels=["no_disease", "disease"])
        log_metrics_dict(metrics)
        log_sklearn_model(model, HEART_ARTIFACTS / "model.joblib", "heart")

        joblib.dump(model, HEART_ARTIFACTS / "model.joblib")
        joblib.dump(scaler, HEART_ARTIFACTS / "scaler.joblib")
        joblib.dump(feature_names, HEART_ARTIFACTS / "feature_names.joblib")
        joblib.dump(metrics, HEART_ARTIFACTS / "summary_metrics.joblib")

        init_db()
        db = SessionLocal()
        register_model_version(
            db,
            model_type="heart",
            version=run.info.run_id[:8],
            artifact_path=str(HEART_ARTIFACTS),
            metrics=metrics,
            mlflow_run_id=run.info.run_id,
        )
        db.close()

    logger.info("Heart model trained accuracy=%.4f", metrics["accuracy"])
    print(f"Heart model trained. Accuracy: {metrics['accuracy']:.4f}")
    return metrics


if __name__ == "__main__":
    train()
