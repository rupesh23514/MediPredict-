import streamlit as st

from ml.constants import MEDICAL_DISCLAIMER


def show_disclaimer() -> None:
    st.info(MEDICAL_DISCLAIMER)


def show_probability_card(title: str, label: str, probability: float) -> None:
    st.metric(title, label, f"{probability * 100:.1f}% confidence")


def show_prediction_table(rows: list[dict]) -> None:
    if rows:
        st.dataframe(rows, use_container_width=True)
