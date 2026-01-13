import pandas as pd
from sklearn.datasets import load_breast_cancer
from pathlib import Path

def load_and_save_data(output_path="data/raw/breast_cancer.csv"):
    # Load dataset
    data = load_breast_cancer(as_frame=True)
    df = data.frame

    # Create directory if not exists
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Save dataset
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Shape: {df.shape}")

if __name__ == "__main__":
    load_and_save_data()
