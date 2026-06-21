import bootstrap  # noqa: F401
from datetime import datetime

import pandas as pd
import streamlit as st

from app.components import show_disclaimer
from ml.constants import SYMPTOMS
from services.user_service import save_symptom_csv, user_exists

st.set_page_config(page_title="Symptom Checker", layout="wide")
st.header("Symptom Checker")
show_disclaimer()

user_id = st.text_input("Patient ID")
if not user_id:
    st.stop()
if not user_id.isdigit():
    st.warning("Enter a numeric patient ID.")
    st.stop()
if not user_exists(user_id):
    st.error("Patient not found. Register first.")
    st.stop()

st.write("Answer Yes/No for each symptom.")
data = {}
with st.form("symptom_form"):
    cols = st.columns(3)
    for index, symptom in enumerate(SYMPTOMS):
        with cols[index % 3]:
            response = st.radio(
                symptom.replace("_", " ").title(),
                ("No", "Yes"),
                key=f"sym_{symptom}",
                horizontal=True,
            )
            data[symptom] = 1 if response == "Yes" else 0
    submitted = st.form_submit_button("Save symptoms", type="primary")

if submitted:
    frame = pd.DataFrame([data])
    filename = f"Patient_{user_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    path = save_symptom_csv(user_id, frame, filename)
    st.success(f"Saved to {path.name}")
