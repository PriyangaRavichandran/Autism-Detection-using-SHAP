from src.preprocess import load_and_preprocess
from src.model import train_models

def run_pipeline(filepath):
    X, y, encoders, scaler = load_and_preprocess(filepath)
    model_reports = train_models(X, y)
    return model_reports
