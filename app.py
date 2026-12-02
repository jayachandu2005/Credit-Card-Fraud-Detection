
import streamlit as st
import pandas as pd

from src.pipeline.predict_pipeline import PredictionPipeline

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Card Fraud Detection")
st.write(
    "Enter transaction details to check whether "
    "a transaction is genuine or fraudulent."
)

st.info(
    "This application uses your trained Random Forest "
    "classification model."
)

st.subheader("Transaction Details")

with st.form("transaction_form"):

    time = st.number_input("Transaction Time", min_value=0.0)
    amount = st.number_input("Transaction Amount", min_value=0.0)

    st.write("Enter PCA features (V1 to V28)")

    features = {}

    for i in range(1, 29):
        features[f"V{i}"] = st.number_input(
            f"V{i}",
            value=0.0,
            format="%.6f"
        )

    submitted = st.form_submit_button("Predict Transaction")

if submitted:

    input_data = {
        "Time": time,
        **features,
        "Amount": amount
    }

    input_df = pd.DataFrame([input_data])

    try:
        pipeline = PredictionPipeline()
        result = pipeline.predict(input_df)

        prediction = int(result["Prediction"].iloc[0])
        probability = float(result["Fraud_Probability"].iloc[0])

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Fraudulent Transaction Detected")
        else:
            st.success("✅ Genuine Transaction")

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
