# steps/evaluate_model.py
from zenml import step
from sklearn.metrics import accuracy_score, f1_score

@step
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }
    return metrics
