from zenml import step
import mlflow


@step
def register_model(
    model_uri: str,
    model_name: str = "zenml-model"
) -> None:
    """
    Register model in MLflow Model Registry
    """
    mlflow.register_model(
        model_uri=model_uri,
        name=model_name
    )
