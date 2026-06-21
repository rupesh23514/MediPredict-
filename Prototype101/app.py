import streamlit as st
import os

# Function to create a directory if it doesn't exist
def create_directory_if_not_exists(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

# Home page
def main():
    st.title("Welcome to the Medical Data App")
    
    # Registration Form
    st.header("Register Your Details")
    name = st.text_input("Enter your name")
    user_id = st.number_input("Enter your ID", min_value=1, value=1, step=1, format="%d")  # Ensuring ID is a positive integer
    
    if st.button("Register"):
        # Check if name and ID are provided
        if name and user_id:
            # Create a directory for the user ID if it doesn't exist
            user_directory = f"users/{user_id}"
            create_directory_if_not_exists(user_directory)
            
            # Save user information in a text file
            with open(f"{user_directory}/patient_info.txt", "w") as f:
                f.write(f"Patient ID: {user_id}\n")
                f.write(f"Name: {name}\n")
            
            st.success(f"User {name} (ID: {user_id}) registered successfully!")
        else:
            st.error("Please enter both name and ID.")
    
    # Navigation to other pages
    if st.button("Go to Disease Prediction"):
        st.query_params(page="disease_prediction")
    if st.button("Go to CSV Generator"):
        st.query_params(page="csv_generator")

if __name__ == "__main__":
    main()
