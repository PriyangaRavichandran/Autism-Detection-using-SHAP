import sys
import os

# 👇 Add the parent directory to sys.path so 'src' can be imported
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
from src.preprocess import load_and_preprocess
from src.model import train_models
from src.explain import explain_shap

st.set_page_config(page_title="Autism ML Classifier", layout="wide")

st.title("🧠 Autism Detection ML App with Explainable AI")

uploaded_file = st.file_uploader("Upload CSV file for prediction", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("📊 Uploaded Data")
    st.dataframe(df.head())

    # Preprocess
    X, y, encoders, scaler = load_and_preprocess(uploaded_file)

    # Train models
    st.info("Training models on uploaded data...")
    reports = train_models(X, y)
    model = reports["XGBoost"]["model"]  # Use XGBoost

    # Predictions
    preds = model.predict(X)
    df["Prediction"] = preds
    st.subheader("✅ Predictions")
    st.write(df[["Prediction"]])

    # SHAP explanation
    if st.button("🔍 Show SHAP Explanation (first 100 rows)"):
        st.write("Generating SHAP summary plot...")
        explain_shap(model, X[:100])
