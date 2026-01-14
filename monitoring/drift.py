import json
import numpy as np

THRESHOLD = 3.0  # règle simple: 3 sigma

def detect_drift(input_data: dict) -> bool:
    with open("monitoring/baseline_stats.json") as f:
        stats = json.load(f)

    for feature, value in input_data.items():
        mean = stats["mean"].get(feature)
        std = stats["std"].get(feature)

        if std == 0 or std is None:
            continue

        z_score = abs(value - mean) / std
        if z_score > THRESHOLD:
            return True

    return False
