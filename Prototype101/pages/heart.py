import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# Streamlit title and description
st.title('Heart Disease Prediction App')
st.write("Upload your heart disease test data to predict whether heart disease is likely, based on a pre-trained model.")

# Load the trained model and scaler
@st.cache_resource
def load_model():
    model = joblib.load('heart_disease_model_rf.joblib')  # Replace with the actual path of your saved model
    scaler = joblib.load('scaler.joblib')  # Replace with the actual path of your saved scaler
    return model, scaler

model, scaler = load_model()

# File uploader for new data
uploaded_file = st.file_uploader("Upload a CSV file with the heart test data", type=["csv"])

if uploaded_file is not None:
    # Load new data for prediction
    new_data = pd.read_csv(uploaded_file)
    
    # Show the uploaded data
    st.write("Uploaded Data:")
    st.write(new_data)
    
    # Ensure that this data has the same features as the training data
    try:
        # Scale the new data using the loaded scaler
        new_data_scaled = scaler.transform(new_data)
        
        # Make predictions
        predictions = model.predict(new_data_scaled)
        
        # If you want probability estimates
        probability_predictions = model.predict_proba(new_data_scaled)
        
        # Output the predictions
        st.subheader('Predictions:')
        st.write(predictions)
        
        st.subheader('Probability Predictions:')
        st.write(probability_predictions)
        
    except Exception as e:
        st.error(f"An error occurred: {e}")

