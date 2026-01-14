# steps/export_model.py
from zenml import step
import joblib
import os

@step
def export_model(model, metrics: dict):
    os.makedirs("models", exist_ok=True)
    path = "models/zenml_model.joblib"
    joblib.dump(model, path)
    print("Model saved:", path)
    print("Metrics:", metrics)
    return path
