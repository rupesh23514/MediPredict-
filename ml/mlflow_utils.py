"""MLflow helpers for experiment tracking and model versioning."""

import json
from contextlib import contextmanager
from pathlib import Path

import mlflow
import mlflow.sklearn
import mlflow.xgboost

from ml.config import PROJECT_ROOT

MLFLOW_DIR = PROJECT_ROOT / "mlruns"
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
MLFLOW_DB = MLFLOW_DIR / "mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.as_posix()}")


@contextmanager
def start_training_run(model_type: str, params: dict | None = None):
    experiment_name = "health-screening"
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=model_type) as run:
        if params:
            mlflow.log_params(params)
        yield run


def log_sklearn_model(model, artifact_path: Path, model_type: str):
    mlflow.sklearn.log_model(model, artifact_path=f"model_{model_type}")


def log_xgb_model(model, artifact_path: Path, model_type: str):
    mlflow.xgboost.log_model(model, artifact_path=f"model_{model_type}")


def log_metrics_dict(metrics: dict):
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(key, value)


def log_json_artifact(data: dict, filename: str):
    path = Path(filename)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    mlflow.log_artifact(str(path))
    path.unlink(missing_ok=True)
