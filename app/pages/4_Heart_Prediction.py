import bootstrap  # noqa: F401
import pandas as pd
import streamlit as st

from app.components import show_disclaimer, show_prediction_table, show_probability_card
from services.api_client import api_is_available, predict_heart_via_api
from services.heart_service import predict_heart

st.set_page_config(page_title="Heart Prediction", layout="wide")
st.header("Heart Disease Screening")
show_disclaimer()

use_api = st.toggle("Use FastAPI backend", value=api_is_available())
show_explain = st.checkbox("Show feature importance (SHAP / permutation)", value=True)

uploaded = st.file_uploader("Upload heart screening CSV", type=["csv"])
if uploaded is None:
    st.caption("Expected columns: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal")
    st.stop()

frame = pd.read_csv(uploaded)
st.dataframe(frame.head(), use_container_width=True)

explanation = None
try:
    if use_api:
        if not api_is_available():
            st.error("API not running. Start with: uvicorn api.main:app --reload")
            st.stop()
        response = predict_heart_via_api(frame, explain=show_explain)
        results = [
            type("R", (), {"label": p["label"], "probability": p["probability"])()
            for p in response["predictions"]
        ]
        explanation = response.get("explanation")
    else:
        results = predict_heart(frame)
        if show_explain:
            from ml.explainability import contributions_to_dict, explain_svm_model
            from ml.loaders import load_heart_artifacts
            from ml.preprocessing import align_features

            artifacts = load_heart_artifacts()
            data = align_features(frame.drop("target", axis=1, errors="ignore"), artifacts["feature_names"])
            scaled = artifacts["scaler"].transform(data)
            explanation = contributions_to_dict(
                explain_svm_model(artifacts["model"], scaled, artifacts["feature_names"])
            )
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()

for index, result in enumerate(results, start=1):
    show_probability_card(f"Patient {index}", result.label, result.probability)

show_prediction_table(
    [{"patient": i + 1, "label": r.label, "probability": round(r.probability, 4)} for i, r in enumerate(results)]
)

if explanation:
    st.subheader("Why this prediction? (Top contributing features)")
    st.bar_chart({item["feature"]: abs(item["impact"]) for item in explanation})
    st.dataframe(explanation, use_container_width=True)
