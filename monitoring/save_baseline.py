import pandas as pd
import json

df = pd.read_csv("data/raw/breast_cancer.csv")

stats = {
    "mean": df.mean().to_dict(),
    "std": df.std().to_dict()
}

with open("monitoring/baseline_stats.json", "w") as f:
    json.dump(stats, f, indent=4)

print("Baseline stats saved.")
