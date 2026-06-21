import bootstrap  # noqa: F401
import streamlit as st

from app.components import show_disclaimer, show_prediction_table, show_probability_card
from services.diabetes_service import predict_diabetes

st.set_page_config(page_title="Diabetes Prediction", layout="wide")
st.header("Diabetes Risk Screening")
show_disclaimer()

uploaded = st.file_uploader("Upload diabetes screening CSV", type=["csv"])
if uploaded is None:
    st.caption(
        "Expected columns: gender, age, hypertension, heart_disease, smoking_history, "
        "bmi, HbA1c_level, blood_glucose_level"
    )
    st.stop()

import pandas as pd

frame = pd.read_csv(uploaded)
st.dataframe(frame.head(), use_container_width=True)

try:
    results = predict_diabetes(frame)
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
