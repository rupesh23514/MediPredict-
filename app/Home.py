import bootstrap  # noqa: F401
import streamlit as st

from app.components import show_disclaimer
from ml.config import ARTIFACTS
from services.user_service import register_user

st.set_page_config(
    page_title="Health Screening Dashboard",
    page_icon="🩺",
    layout="wide",
)

st.title("Health Screening Dashboard")
show_disclaimer()

st.markdown(
    """
    End-to-end ML healthcare screening prototype built with **Streamlit**, **scikit-learn**, and **XGBoost**.

    ### Modules
    - **Register** — create a local patient profile
    - **Symptom Checker** — capture symptom inputs and save CSV records
    - **Disease Prediction** — multi-class symptom-based screening
    - **Heart / Kidney / Diabetes** — specialized risk models

    ### Architecture
    UI → **FastAPI** → Service Layer → Preprocessing → Model Inference → Results

    ### Production features
    - FastAPI REST layer
    - SQLite / PostgreSQL database
    - MLflow model versioning
    - SHAP explainability
    - Structured prediction logging
    """
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Register")
    name = st.text_input("Full name")
    user_id = st.number_input("Patient ID", min_value=1, step=1)
    if st.button("Register patient", type="primary"):
        if name.strip():
            register_user(int(user_id), name.strip())
            st.success(f"Registered {name} with ID {user_id}")
        else:
            st.error("Enter a valid name.")

with col2:
    st.subheader("Model artifacts")
    for model_dir in sorted(ARTIFACTS.glob("*")):
        metrics_file = model_dir / "metrics.json"
        if metrics_file.exists():
            st.write(f"✅ {model_dir.name}")
        else:
            st.write(f"⚠️ {model_dir.name} — run training")

st.caption("Run `python -m training.train_all` if models are missing.")
