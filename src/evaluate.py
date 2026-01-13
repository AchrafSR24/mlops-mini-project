import pandas as pd
import joblib
from sklearn.metrics import classification_report

def evaluate_model(
    data_path="data/raw/breast_cancer.csv",
    model_path="models/model_v1.joblib"
):
    df = pd.read_csv(data_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    model = joblib.load(model_path)
    y_pred = model.predict(X)

    print(classification_report(y, y_pred))

if __name__ == "__main__":
    evaluate_model()
