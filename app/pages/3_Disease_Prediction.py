import bootstrap  # noqa: F401
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from app.components import show_disclaimer, show_prediction_table
from services.general_service import predict_from_symptoms, related_diseases
from services.user_service import list_user_csvs, user_exists

st.set_page_config(page_title="Disease Prediction", layout="wide")
st.header("General Disease Prediction")
show_disclaimer()

user_id = st.text_input("Patient ID")
top_n = st.slider("Top predictions", min_value=3, max_value=10, value=7)

if not user_id:
    st.stop()
if not user_exists(user_id):
    st.error("Patient not found.")
    st.stop()

csv_files = list_user_csvs(user_id)
if not csv_files:
    st.warning("No symptom CSV files found. Use Symptom Checker first.")
    st.stop()

combined_graph = None
for csv_path in csv_files:
    st.subheader(csv_path.name)
    frame = pd.read_csv(csv_path)
    try:
        results = predict_from_symptoms(frame, top_n=top_n)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    rows = [
        {"disease": item.disease, "probability": round(item.probability, 4)}
        for item in results
    ]
    show_prediction_table(rows)

    graph = nx.Graph()
    diseases = [item.disease for item in results]
    for disease in diseases:
        graph.add_node(disease)
    for disease, associations in related_diseases(diseases).items():
        for associated in associations:
            graph.add_edge(disease, associated)

    if graph.number_of_nodes():
        fig, ax = plt.subplots(figsize=(8, 6))
        pos = nx.spring_layout(graph, seed=42)
        nx.draw_networkx(graph, pos, ax=ax, with_labels=True, node_color="#b6f2c2")
        ax.set_title("Related condition graph")
        st.pyplot(fig)
        plt.close(fig)
        combined_graph = graph if combined_graph is None else nx.compose(combined_graph, graph)

if combined_graph and combined_graph.number_of_nodes():
    st.subheader("Combined graph")
    fig, ax = plt.subplots(figsize=(10, 7))
    pos = nx.spring_layout(combined_graph, seed=42)
    nx.draw_networkx(combined_graph, pos, ax=ax, with_labels=True, node_color="#9fd3ff")
    st.pyplot(fig)
    plt.close(fig)
