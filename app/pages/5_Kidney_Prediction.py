import bootstrap  # noqa: F401
import streamlit as st

from app.components import show_disclaimer, show_prediction_table, show_probability_card
from services.kidney_service import predict_kidney

st.set_page_config(page_title="Kidney Prediction", layout="wide")
st.header("Chronic Kidney Disease Screening")
show_disclaimer()

uploaded = st.file_uploader("Upload kidney screening CSV", type=["csv"])
if uploaded is None:
    st.stop()

import pandas as pd

frame = pd.read_csv(uploaded)
st.dataframe(frame.head(), use_container_width=True)

try:
    results = predict_kidney(frame)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()

for index, result in enumerate(results, start=1):
    show_probability_card(f"Patient {index}", result.label.upper(), result.probability)

show_prediction_table(
    [{"patient": i + 1, "label": r.label, "probability": round(r.probability, 4)} for i, r in enumerate(results)]
)
