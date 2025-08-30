from src.pipeline import run_pipeline
import pandas as pd
from src.preprocess import load_and_preprocess
from src.explain import explain_shap

if __name__ == "__main__":
    filepath = "data/autism ds.csv"
    print("Running full pipeline...")

    # Run model pipeline
    reports = run_pipeline(filepath)

    for name, details in reports.items():
        print(f"\n=== {name} Report ===")
        print(details["report"])

    # Explain one model using SHAP
    X, y, _, _ = load_and_preprocess(filepath)
    model = reports["XGBoost"]["model"]

    print("\nGenerating SHAP explanations for XGBoost...")
    explain_shap(model, X)
