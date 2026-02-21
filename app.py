import streamlit as st
import numpy as np
import joblib

# =============================
# Page Config
# =============================
st.set_page_config(page_title="Fraud Detection App", layout="centered")

st.title("💳 Fraud Detection System")
st.write("Logistic Regression Model")

# =============================
# Load Saved Files
# =============================
@st.cache_resource
def load_files():
    model = joblib.load("fraud_logistic_model.pkl")
    scaler = joblib.load("scaler.pkl")
    encoders = joblib.load("encoders.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, scaler, encoders, feature_columns

model, scaler, encoders, feature_columns = load_files()

# =============================
# User Input Section
# =============================
st.header("Enter Transaction Details")

input_data = {}

for col in feature_columns:

    if col in encoders:
        # Dropdown for categorical columns
        options = encoders[col].classes_
        selected_option = st.selectbox(f"{col}", options)
        input_data[col] = encoders[col].transform([selected_option])[0]
    else:
        # Numeric input
        input_data[col] = st.number_input(f"{col}", value=0.0)

# =============================
# Prediction Button
# =============================
if st.button("Predict Fraud"):

    input_array = np.array([list(input_data.values())])
    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("Result")

    if prediction == 1:
        st.error(f"🚨 Fraudulent Transaction")
        st.write(f"Fraud Probability: {probability:.2f}")
    else:
        st.success("✅ Safe Transaction")
        st.write(f"Fraud Probability: {probability:.2f}")