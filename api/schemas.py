"""Pydantic schemas for FastAPI."""

from pydantic import BaseModel, Field


class UserRegisterRequest(BaseModel):
    user_id: int = Field(..., ge=1)
    name: str = Field(..., min_length=1)


class UserResponse(BaseModel):
    user_id: int
    name: str


class PredictionItem(BaseModel):
    label: str
    probability: float


class HeartPredictRequest(BaseModel):
    records: list[dict]
    user_id: int | None = None
    explain: bool = False


class GeneralPredictRequest(BaseModel):
    records: list[dict]
    user_id: int | None = None
    top_n: int = Field(default=7, ge=1, le=15)
    explain: bool = False


class PredictionResponse(BaseModel):
    model_type: str
    predictions: list[PredictionItem]
    explanation: list[dict] | None = None


class PredictionLogResponse(BaseModel):
    id: int
    model_type: str
    result_label: str
    probability: float
    status: str
    created_at: str


class ModelVersionResponse(BaseModel):
    model_type: str
    version: str
    artifact_path: str
    mlflow_run_id: str | None = None
