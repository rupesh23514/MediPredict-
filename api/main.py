"""FastAPI application — production API layer over services."""

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy.orm import Session

from api.schemas import (
    GeneralPredictRequest,
    HeartPredictRequest,
    ModelVersionResponse,
    PredictionItem,
    PredictionLogResponse,
    PredictionResponse,
    UserRegisterRequest,
    UserResponse,
)
from db.database import get_db, init_db
from db.repository import list_active_models, list_predictions, log_prediction, register_user_db
from ml.explainability import contributions_to_dict, explain_svm_model, explain_tree_model
from ml.loaders import load_heart_artifacts
from ml.logging_config import setup_logging
from ml.preprocessing import align_features
from services.diabetes_service import predict_diabetes
from services.general_service import predict_from_symptoms
from services.heart_service import predict_heart
from services.kidney_service import predict_kidney

logger = setup_logging("api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    logger.info("API started, database initialized")
    yield
    logger.info("API shutdown")


app = FastAPI(
    title="Health Screening API",
    description="Production API layer for ML healthcare screening",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/api/v1/health")
def health_check():
    return {"status": "healthy", "service": "health-screening-api"}


@app.post("/api/v1/users/register", response_model=UserResponse)
def register_user(payload: UserRegisterRequest, db: Session = Depends(get_db)):
    user = register_user_db(db, payload.user_id, payload.name.strip())
    logger.info("User registered user_id=%s", user.id)
    return UserResponse(user_id=user.id, name=user.name)


@app.get("/api/v1/models", response_model=list[ModelVersionResponse])
def get_models(db: Session = Depends(get_db)):
    models = list_active_models(db)
    return [
        ModelVersionResponse(
            model_type=m.model_type,
            version=m.version,
            artifact_path=m.artifact_path,
            mlflow_run_id=m.mlflow_run_id,
        )
        for m in models
    ]


@app.get("/api/v1/logs/predictions", response_model=list[PredictionLogResponse])
def get_prediction_logs(limit: int = 50, db: Session = Depends(get_db)):
    logs = list_predictions(db, limit=limit)
    return [
        PredictionLogResponse(
            id=log.id,
            model_type=log.model_type,
            result_label=log.result_label,
            probability=log.probability,
            status=log.status,
            created_at=log.created_at.isoformat(),
        )
        for log in logs
    ]


def _log_success(db, model_type, frame, results, user_id):
    for result in results:
        log_prediction(
            db=db,
            model_type=model_type,
            input_summary=str(frame.iloc[0].to_dict())[:500],
            result_label=result.label if hasattr(result, "label") else result.disease,
            probability=result.probability,
            user_id=user_id,
        )


@app.post("/api/v1/predict/heart", response_model=PredictionResponse)
def predict_heart_api(payload: HeartPredictRequest, db: Session = Depends(get_db)):
    try:
        frame = pd.DataFrame(payload.records)
        results = predict_heart(frame)
        explanation = None
        if payload.explain and len(frame) > 0:
            artifacts = load_heart_artifacts()
            feature_names = artifacts["feature_names"]
            data = align_features(frame.drop("target", axis=1, errors="ignore"), feature_names)
            scaled = artifacts["scaler"].transform(data)
            explanation = contributions_to_dict(
                explain_svm_model(artifacts["model"], scaled, feature_names)
            )
        _log_success(db, "heart", frame, results, payload.user_id)
        return PredictionResponse(
            model_type="heart",
            predictions=[PredictionItem(label=r.label, probability=r.probability) for r in results],
            explanation=explanation,
        )
    except FileNotFoundError as exc:
        logger.error("Heart prediction failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        log_prediction(db, "heart", str(payload.records)[:200], "error", 0.0, payload.user_id, "error", str(exc))
        logger.exception("Heart prediction error")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/predict/kidney", response_model=PredictionResponse)
def predict_kidney_api(payload: HeartPredictRequest, db: Session = Depends(get_db)):
    try:
        frame = pd.DataFrame(payload.records)
        results = predict_kidney(frame)
        _log_success(db, "kidney", frame, results, payload.user_id)
        return PredictionResponse(
            model_type="kidney",
            predictions=[PredictionItem(label=r.label, probability=r.probability) for r in results],
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/predict/diabetes", response_model=PredictionResponse)
def predict_diabetes_api(payload: HeartPredictRequest, db: Session = Depends(get_db)):
    try:
        frame = pd.DataFrame(payload.records)
        results = predict_diabetes(frame)
        _log_success(db, "diabetes", frame, results, payload.user_id)
        return PredictionResponse(
            model_type="diabetes",
            predictions=[PredictionItem(label=r.label, probability=r.probability) for r in results],
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v1/predict/general", response_model=PredictionResponse)
def predict_general_api(payload: GeneralPredictRequest, db: Session = Depends(get_db)):
    try:
        frame = pd.DataFrame(payload.records)
        results = predict_from_symptoms(frame, top_n=payload.top_n)
        explanation = None
        if payload.explain and len(frame) > 0:
            from ml.loaders import load_general_artifacts
            from ml.preprocessing import align_features

            artifacts = load_general_artifacts()
            features = frame.drop("prognosis", axis=1, errors="ignore")
            expected = list(artifacts["model"].get_booster().feature_names)
            aligned = align_features(features, expected, fill_value=0)
            explanation = contributions_to_dict(
                explain_tree_model(artifacts["model"], aligned)
            )
        _log_success(db, "general", frame, results, payload.user_id)
        return PredictionResponse(
            model_type="general",
            predictions=[PredictionItem(label=r.disease, probability=r.probability) for r in results],
            explanation=explanation,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
