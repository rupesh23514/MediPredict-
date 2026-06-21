import streamlit as st
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb

# Streamlit title and description
st.title('Chronic Kidney Disease (CKD) Prediction App')
st.write("Upload your test data to predict the likelihood of Chronic Kidney Disease (CKD) based on a pre-trained model.")

# Load the pre-trained model, scaler, and label encoders
@st.cache_resource
def load_model_resources():
    model = joblib.load('ckd_prediction_model_xgb.joblib')
    scaler = joblib.load('ckd_scaler.joblib')
    label_encoders = joblib.load('ckd_label_encoders.joblib')
    classification_encoder = joblib.load('classification_encoder.joblib')
    return model, scaler, label_encoders, classification_encoder

model, scaler, label_encoders, classification_encoder = load_model_resources()

# File uploader for new data
uploaded_file = st.file_uploader("Upload a CSV file with your test data", type=["csv"])

if uploaded_file is not None:
    # Load the new dataset for prediction
    new_data = pd.read_csv(uploaded_file)
    
    # Drop the 'id' column if it exists
    if 'id' in new_data.columns:
        new_data = new_data.drop('id', axis=1)
    
    # Handle missing values in the new data
    new_data.replace(r'^\s*\?+\s*$', pd.NA, regex=True, inplace=True)  # Replace 'tab?' with pd.NA
    new_data = new_data.astype(object).where(pd.notnull(new_data), np.nan)  # Convert pd.NA to np.nan
    
    # Encode categorical features using the saved label encoders
    categorical_cols = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
    
    for col in categorical_cols:
        le = label_encoders[col]
        
        # Fill missing values with the most frequent category in the new data
        if new_data[col].mode().size > 0:
            most_frequent = new_data[col].mode()[0]
            new_data[col] = new_data[col].fillna(most_frequent)
            
            # Check for unseen values and replace them with the most frequent value
            unseen_values = new_data[col][~new_data[col].isin(le.classes_)]
            if not unseen_values.empty:
                st.warning(f"Warning: Unseen values {unseen_values.unique()} in column {col}. Filling with most frequent value.")
                new_data[col][~new_data[col].isin(le.classes_)] = most_frequent
            
            # Transform the column with label encoder
            new_data[col] = le.transform(new_data[col])
        else:
            # Fill missing with most common value seen during training
            most_frequent_train_value = le.classes_[0]
            new_data[col] = new_data[col].fillna(most_frequent_train_value)
            new_data[col] = le.transform(new_data[col])
    
    # Scale numerical features using the saved scaler
    new_data_scaled = scaler.transform(new_data)
    
    # Make probability predictions using the pre-trained model
    probabilities = model.predict_proba(new_data_scaled)
    
    # Extract probabilities for the positive class (assuming 'ckd' is the positive class)
    positive_class_probabilities = probabilities[:, 1]  # Probabilities for CKD class
    
    # Display the probabilities
    st.subheader('CKD Prediction Results:')
    for i, prob in enumerate(positive_class_probabilities):
        st.write(f"Patient {i+1}: Probability of CKD = {prob:.2f}")
