"""HTTP client for Streamlit → FastAPI communication."""

import os

import pandas as pd
import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def _post(endpoint: str, payload: dict) -> dict:
    response = requests.post(f"{API_BASE_URL}{endpoint}", json=payload, timeout=30)
    response.raise_for_status()
    return response.json()


def predict_heart_via_api(frame: pd.DataFrame, explain: bool = False) -> dict:
    return _post(
        "/api/v1/predict/heart",
        {"records": frame.to_dict(orient="records"), "explain": explain},
    )


def predict_kidney_via_api(frame: pd.DataFrame) -> dict:
    return _post("/api/v1/predict/kidney", {"records": frame.to_dict(orient="records")})


def predict_diabetes_via_api(frame: pd.DataFrame) -> dict:
    return _post("/api/v1/predict/diabetes", {"records": frame.to_dict(orient="records")})


def predict_general_via_api(frame: pd.DataFrame, top_n: int = 7, explain: bool = False) -> dict:
    return _post(
        "/api/v1/predict/general",
        {"records": frame.to_dict(orient="records"), "top_n": top_n, "explain": explain},
    )


def register_user_via_api(user_id: int, name: str) -> dict:
    return _post("/api/v1/users/register", {"user_id": user_id, "name": name})


def api_is_available() -> bool:
    try:
        response = requests.get(f"{API_BASE_URL}/api/v1/health", timeout=2)
        return response.status_code == 200
    except requests.RequestException:
        return False
