import pandas as pd
import mlflow
import mlflow.sklearn
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import joblib
from pathlib import Path

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI","http://localhost:5000"))
EXPERIMENT_NAME = "breast-cancer-classification"


def train_model(
    data_path="data/raw/breast_cancer.csv",
    model_path="models/model.joblib",
    C=1.0,
    max_iter=1000
):
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run():
        # Log parameters
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("C", C)
        mlflow.log_param("max_iter", max_iter)

        # Load data
        df = pd.read_csv(data_path)
        X = df.drop(columns=["target"])
        y = df["target"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        # Train model
        model = LogisticRegression(C=C, max_iter=max_iter)
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # Save model
        Path("models").mkdir(exist_ok=True)
        joblib.dump(model, model_path)

        # Log model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"[C={C}] Accuracy={acc:.4f} | F1={f1:.4f}")


if __name__ == "__main__":
    # 🔥 Variations simples pour MLflow
    C_VALUES = [0.1, 1.0, 10.0]

    for C in C_VALUES:
        train_model(C=C)
