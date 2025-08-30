import shap
import matplotlib.pyplot as plt
import streamlit as st

def explain_shap(model, X):
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    st.subheader("🔍 SHAP Summary Plot")
    fig, ax = plt.subplots()
    shap.summary_plot(shap_values, X, show=False)  # Don't show directly
    st.pyplot(fig)
