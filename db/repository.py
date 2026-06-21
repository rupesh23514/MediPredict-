"""Database repository for users, predictions, and model versions."""

import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from db.models import ModelVersion, PredictionLog, User


def register_user_db(db: Session, user_id: int, name: str) -> User:
    existing = db.get(User, user_id)
    if existing:
        existing.name = name
        db.commit()
        db.refresh(existing)
        return existing
    user = User(id=user_id, name=name)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def user_exists_db(db: Session, user_id: int) -> bool:
    return db.get(User, user_id) is not None


def log_prediction(
    db: Session,
    model_type: str,
    input_summary: str,
    result_label: str,
    probability: float,
    user_id: int | None = None,
    status: str = "success",
    error_message: str | None = None,
) -> PredictionLog:
    entry = PredictionLog(
        user_id=user_id,
        model_type=model_type,
        input_summary=input_summary,
        result_label=result_label,
        probability=probability,
        status=status,
        error_message=error_message,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def list_predictions(db: Session, limit: int = 50) -> list[PredictionLog]:
    return (
        db.query(PredictionLog)
        .order_by(PredictionLog.created_at.desc())
        .limit(limit)
        .all()
    )


def register_model_version(
    db: Session,
    model_type: str,
    version: str,
    artifact_path: str,
    metrics: dict | None = None,
    mlflow_run_id: str | None = None,
) -> ModelVersion:
    db.query(ModelVersion).filter(
        ModelVersion.model_type == model_type, ModelVersion.is_active == 1
    ).update({"is_active": 0})

    record = ModelVersion(
        model_type=model_type,
        version=version,
        artifact_path=artifact_path,
        metrics_json=json.dumps(metrics) if metrics else None,
        mlflow_run_id=mlflow_run_id,
        is_active=1,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_active_models(db: Session) -> list[ModelVersion]:
    return db.query(ModelVersion).filter(ModelVersion.is_active == 1).all()
