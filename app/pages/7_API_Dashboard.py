import bootstrap  # noqa: F401
import streamlit as st

from services.api_client import API_BASE_URL, api_is_available

st.set_page_config(page_title="API Dashboard", layout="wide")
st.header("API & Monitoring Dashboard")

st.markdown(
    f"""
    **Architecture:** `Streamlit → FastAPI → Services → ML Models`

    API base URL: `{API_BASE_URL}`
    """
)

col1, col2 = st.columns(2)
with col1:
    st.subheader("API Status")
    if api_is_available():
        st.success("FastAPI is running")
    else:
        st.error("FastAPI is not running")
        st.code("uvicorn api.main:app --reload --port 8000", language="powershell")

with col2:
    st.subheader("Quick Links")
    st.markdown("- [Swagger Docs](http://localhost:8000/docs)")
    st.markdown("- [Health Check](http://localhost:8000/api/v1/health)")

if api_is_available():
    import requests

    st.subheader("Active Model Versions")
    models = requests.get(f"{API_BASE_URL}/api/v1/models", timeout=5).json()
    if models:
        st.dataframe(models, use_container_width=True)
    else:
        st.info("No model versions in DB yet. Run training with MLflow enabled.")

    st.subheader("Recent Prediction Logs")
    logs = requests.get(f"{API_BASE_URL}/api/v1/logs/predictions?limit=20", timeout=5).json()
    if logs:
        st.dataframe(logs, use_container_width=True)
    else:
        st.info("No predictions logged yet. Make predictions via API or Heart page with API toggle.")

st.subheader("Production Stack")
st.markdown(
    """
    | Layer | Tool | Status |
    |-------|------|--------|
    | API | FastAPI | Implemented |
    | Database | SQLite / PostgreSQL | Implemented |
    | Model versioning | MLflow | Implemented |
    | Explainability | SHAP + permutation | Implemented |
    | Monitoring | Structured JSON logs | Implemented |
    | Full observability | ELK / Grafana | Future enhancement |
    """
)
