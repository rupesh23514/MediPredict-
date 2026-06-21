import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import networkx as nx
import os

# Load the saved XGBoost model and Label Encoder
loaded_model = joblib.load('xgboost_model.joblib')
loaded_label_encoder = joblib.load('label_encoder.joblib')

# Function to generate and return a network graph
def generate_network_graph(predictions, disease_associations):
    G = nx.Graph()

    # Add nodes for the predicted diseases
    for disease in predictions:
        G.add_node(disease)

    # Add edges between associated diseases
    for disease in predictions:
        if disease in disease_associations:
            for associated_disease in disease_associations[disease]:
                G.add_edge(disease, associated_disease)

    return G

# Function to plot the network graph
def plot_network_graph(G):
    plt.figure(figsize=(10, 10))
    pos = nx.spring_layout(G, seed=42)  # Use spring layout for a better visual spread

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_color='lightgreen', node_size=3000)

    # Draw edges
    nx.draw_networkx_edges(G, pos, width=2, edge_color='lightblue')

    # Draw labels
    nx.draw_networkx_labels(G, pos, font_size=12, font_color='black')

    plt.title('Disease Prediction Network Graph')
    plt.axis('off')  # Turn off the axis for a cleaner look

    return plt

# Main function to handle Streamlit app
def main():
    st.header("Disease Prediction")

    # Input for user ID
    user_id = st.text_input("Enter your ID:")

    # Check if ID is entered
    if user_id:
        # Define user directory based on user ID
        user_directory = f"users/{user_id}"

        # Check if the directory exists
        if os.path.exists(user_directory):
            st.success(f"Data found for ID: {user_id}")

            # Get all CSV files in the user's directory
            csv_files = [file for file in os.listdir(user_directory) if file.endswith('.csv')]

            # Check if any CSV files found
            if csv_files:
                st.write(f"CSV files found for ID {user_id}:")
                st.write(csv_files)

                # Disease associations (customize based on actual relationships or data)
                disease_associations = {
                    'Fungal infection': ['Skin Infection', 'Allergy'],
                    'Allergy': ['Asthma', 'Eczema', 'Anaphylaxis'],
                    'GERD': ['Barrett’s Esophagus', 'Esophagitis', 'Chronic Cough'],
                    'Chronic cholestasis': ['Liver Cirrhosis', 'Jaundice', 'Gallstones'],
                    'Drug Reaction': ['Rashes', 'Anaphylaxis', 'Organ Toxicity'],
                    'Peptic ulcer disease': ['Gastrointestinal Bleeding', 'Perforation', 'Stomach Cancer'],
                    'AIDS': ['Opportunistic Infections', 'Tuberculosis', 'Cancers'],
                    'Diabetes': ['Heart Disease', 'Kidney Disease', 'Nerve Damage'],
                    'Gastroenteritis': ['Dehydration', 'Malabsorption'],
                    'Bronchial Asthma': ['Chronic Obstructive Pulmonary Disease (COPD)', 'Pneumonia'],
                    'Hypertension': ['Heart Disease', 'Stroke', 'Kidney Disease'],
                    'Migraine': ['Stroke', 'Depression', 'Anxiety'],
                    'Cervical spondylosis': ['Neck Pain', 'Herniated Disc', 'Radiculopathy'],
                    'Paralysis (brain hemorrhage)': ['Stroke', 'Seizures', 'Speech Problems'],
                    'Jaundice': ['Hepatitis', 'Gallstones', 'Liver Failure'],
                    'Malaria': ['Anemia', 'Organ Failure', 'Cerebral Malaria'],
                    'Chicken pox': ['Shingles', 'Skin Infections', 'Pneumonia'],
                    'Dengue': ['Hemorrhagic Fever', 'Liver Damage', 'Shock'],
                    'Typhoid': ['Intestinal Perforation', 'Liver Abscess', 'Sepsis'],
                    'Hepatitis A': ['Jaundice', 'Liver Failure', 'Nausea'],
                    'Hepatitis B': ['Liver Cirrhosis', 'Liver Cancer'],
                    'Hepatitis C': ['Chronic Liver Disease', 'Liver Fibrosis', 'Liver Cancer'],
                    'Hepatitis D': ['Hepatitis B Co-infection', 'Liver Cirrhosis'],
                    'Hepatitis E': ['Acute Liver Failure', 'Pregnancy Complications'],
                    'Alcoholic hepatitis': ['Liver Cirrhosis', 'Fatty Liver Disease'],
                    'Tuberculosis': ['Lung Damage', 'Pleural Effusion', 'Miliary TB'],
                    'Common Cold': ['Sinusitis', 'Ear Infection', 'Bronchitis'],
                    'Pneumonia': ['Sepsis', 'Respiratory Failure'],
                    'Dimorphic hemorrhoids (piles)': ['Rectal Bleeding', 'Thrombosed Hemorrhoid'],
                    'Heart attack': ['Heart Failure', 'Arrhythmia', 'Cardiac Arrest'],
                    'Varicose veins': ['Blood Clots', 'Ulcers'],
                    'Hypothyroidism': ['Goiter', 'Heart Disease', 'Depression'],
                    'Hyperthyroidism': ['Graves Disease', 'Osteoporosis', 'Atrial Fibrillation'],
                    'Hypoglycemia': ['Seizures', 'Coma', 'Brain Damage'],
                    'Osteoarthritis': ['Joint Pain', 'Disability', 'Bone Spurs'],
                    'Arthritis': ['Joint Inflammation', 'Bone Erosion'],
                    '(vertigo) Paroxysmal Positional Vertigo': ['Dizziness', 'Nausea', 'Balance Issues'],
                    'Acne': ['Scarring', 'Cysts', 'Hyperpigmentation'],
                    'Urinary tract infection': ['Kidney Infection', 'Sepsis'],
                    'Psoriasis': ['Arthritis', 'Cardiovascular Disease', 'Depression'],
                    'Impetigo': ['Skin Infections', 'Scarring'],
                }

                # Initialize a graph to accumulate predictions
                combined_graph = None

                # Iterate through each CSV file and perform disease prediction
                for csv_file in csv_files:
                    st.subheader(f"Analysis for {csv_file}:")
                    
                    # Load CSV data
                    csv_path = os.path.join(user_directory, csv_file)
                    new_data = pd.read_csv(csv_path)

                    # Drop the 'prognosis' column if present
                    new_data = new_data.drop('prognosis', axis=1, errors='ignore')

                    # Ensure the new_data has the same features as the model
                    expected_features = loaded_model.get_booster().feature_names
                    new_data = new_data.reindex(columns=expected_features, fill_value=0)

                    # Check for missing features and warn the user
                    missing_features = [feature for feature in expected_features if feature not in new_data.columns]

                    # If there are still any missing features, inform the user but proceed with prediction
                    if missing_features:
                        st.warning(f"Missing features for prediction (filled with default value): {missing_features}.")

                    # Get predicted probabilities for each class
                    proba = loaded_model.predict_proba(new_data)

                    # Sort probabilities and get the top N classes (for example, top 7)
                    top_n = 7
                    top_n_indices = np.argsort(proba[0])[-top_n:][::-1]
                    top_n_predictions = loaded_label_encoder.inverse_transform(top_n_indices)

                    # Display the top N predicted classes
                    st.write(f'Top {top_n} predictions: {top_n_predictions}')

                    # Generate and display individual network graph for each CSV
                    individual_graph = generate_network_graph(top_n_predictions, disease_associations)
                    plot_network_graph(individual_graph)
                    st.pyplot(plt)

                    # Accumulate the graph for the overall result
                    if combined_graph is None:
                        combined_graph = individual_graph
                    else:
                        combined_graph = nx.compose(combined_graph, individual_graph)

                # Plot the combined network graph after processing all files
                st.subheader("Overall Disease Prediction Network Graph")
                final_graph = plot_network_graph(combined_graph)
                st.pyplot(final_graph)
                    
            else:
                st.warning(f"No CSV files found for ID {user_id}")
        else:
            st.error(f"No data found for ID: {user_id}")

if __name__ == "__main__":
    main()
