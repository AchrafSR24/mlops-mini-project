import optuna
import mlflow
from zenml import step
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

@step
def optuna_objective(df) -> float:

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    def objective(trial):
        C = trial.suggest_float("C", 0.001, 10.0, log=True)

        # 🔑 CRITICAL FIX: nested MLflow run
        with mlflow.start_run(nested=True):
            model = LogisticRegression(C=C, max_iter=1000)
            model.fit(X_train, y_train)

            preds = model.predict(X_val)
            acc = accuracy_score(y_val, preds)

            mlflow.log_param("C", C)
            mlflow.log_metric("accuracy", acc)

        return acc

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=20)

    return study.best_params["C"]
