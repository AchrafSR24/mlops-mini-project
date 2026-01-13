import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
from pathlib import Path

def train_model(
    data_path="data/raw/breast_cancer.csv",
    model_path="models/model_v1.joblib"
):
    # Load data
    df = pd.read_csv(data_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    # Train/validation split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Baseline model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Save model
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    print(f"Baseline accuracy: {acc:.4f}")
    print(f"Model saved to {model_path}")

    return acc

if __name__ == "__main__":
    train_model()
