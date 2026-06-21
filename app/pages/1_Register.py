import bootstrap  # noqa: F401
import streamlit as st

from app.components import show_disclaimer
from services.user_service import register_user

st.set_page_config(page_title="Register", layout="wide")
st.header("Patient Registration")
show_disclaimer()

name = st.text_input("Full name")
user_id = st.number_input("Patient ID", min_value=1, step=1)

if st.button("Register", type="primary"):
    if name.strip():
        register_user(int(user_id), name.strip())
        st.success(f"Registered {name} (ID: {user_id})")
    else:
        st.error("Name is required.")
