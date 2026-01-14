from zenml import pipeline
from steps.ingest_data import ingest_data
from steps.optuna_objective import optuna_objective
from steps.train_model import train_model
from steps.evaluate_model import evaluate_model
from steps.export_model import export_model

@pipeline
def training_pipeline():
    df = ingest_data()
    best_C = optuna_objective(df)
    model, X_test, y_test = train_model(df, C=best_C)
    metrics = evaluate_model(model, X_test, y_test)
    export_model(model, metrics)
