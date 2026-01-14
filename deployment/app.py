from fastapi import FastAPI
import mlflow
import mlflow.sklearn
import numpy as np

app = FastAPI(title="Breast Cancer Inference API")

mlflow.set_tracking_uri("http://127.0.0.1:5000")

try:
    model = mlflow.sklearn.load_model(
        model_uri="models:/breast-cancer-model/latest"
    )
    print("✅ Model loaded from MLflow registry")
except Exception as e:
    print("❌ Failed to load model from MLflow")
    raise e


@app.get("/")
def root():
    return {"status": "API is running"}


@app.post("/predict")
def predict(features: list):
    X = np.array(features).reshape(1, -1)
    prediction = model.predict(X)[0]
    return {"prediction": int(prediction)}
