from zenml import step
import pandas as pd
from pathlib import Path

@step
def ingest_data():
    # Chemin absolu vers la racine du projet
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "raw" / "breast_cancer.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"File not found: {data_path}")

    df = pd.read_csv(data_path)

    return df
