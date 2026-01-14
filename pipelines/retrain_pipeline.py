from zenml import pipeline
from steps.ingest_data import ingest_data
from steps.train_model import train_model
from steps.evaluate_model import evaluate_model
from steps.export_model import export_model

@pipeline
def retrain_pipeline():
    df = ingest_data()
    model, X_test, y_test = train_model(df)
    metrics = evaluate_model(model, X_test, y_test)
    export_model(model, metrics)
