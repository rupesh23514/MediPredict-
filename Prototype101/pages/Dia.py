import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Streamlit title and description
st.title('Diabetes Prediction App')
st.write("This app predicts the probability of diabetes based on test data. Please upload a CSV file with your test data.")

# Load the pre-trained model, scaler, and label encoders
@st.cache_resource
def load_model_and_encoders():
    model = joblib.load('diabetes_prediction_modelkd.joblib')  # Replace with the actual path
    scaler = joblib.load('scalerkd.joblib')  # Replace with the actual path
    gender_encoder = joblib.load('gender_encoderkd.joblib')  # Replace with the actual path
    smoking_encoder = joblib.load('smoking_history_encoderkd.joblib')  # Replace with the actual path
    return model, scaler, gender_encoder, smoking_encoder

model, scaler, gender_encoder, smoking_encoder = load_model_and_encoders()

# File uploader for new data
uploaded_file = st.file_uploader("Upload a CSV file with your test data", type=["csv"])

if uploaded_file is not None:
    # Load the new dataset for prediction
    new_data = pd.read_csv(uploaded_file)

    # Show the uploaded data
    st.write("Uploaded Data:")
    st.write(new_data)

    # Preprocessing
    try:
        # Handle unseen categories by setting them to a default value
        new_data['gender'] = new_data['gender'].apply(lambda x: x if x in gender_encoder.classes_ else 'Female')
        new_data['smoking_history'] = new_data['smoking_history'].apply(lambda x: x if x in smoking_encoder.classes_ else 'never')

        # Encode the categorical columns with the correct encoders
        new_data['gender'] = gender_encoder.transform(new_data['gender'])
        new_data['smoking_history'] = smoking_encoder.transform(new_data['smoking_history'])

        # Standardize numerical columns ('age', 'bmi', 'HbA1c_level', 'blood_glucose_level')
        new_data[['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']] = scaler.transform(
            new_data[['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']])

        # Get predicted probabilities
        probabilities = model.predict_proba(new_data)

        # Get the probability of having diabetes (class 1)
        diabetes_probabilities = probabilities[:, 1]

        # Display the results
        st.subheader('Predicted Diabetes Probabilities:')
        for i, prob in enumerate(diabetes_probabilities):
            st.write(f"Patient {i+1}: Probability of Diabetes = {prob:.2f}")

    except Exception as e:
        st.error(f"An error occurred during processing: {e}")
