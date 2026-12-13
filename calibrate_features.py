import json
import torch
import numpy as np
import pandas as pd

from pathlib import Path

from seaguard.preprocessing.pipeline import MaritimePreprocessingPipeline
from seaguard.inference.transformer_engine import TransformerInferenceEngine


path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

pipeline = MaritimePreprocessingPipeline()
windows = pipeline.transform(df)

engine = TransformerInferenceEngine()

navigation_features = [
    "speed_raw",
    "course_change",
    "acceleration",
    "turn_rate",
    "jerk",
    "delta_x_nm",
    "delta_y_nm",
    "turn_rate_speed_ratio",
]

records = []

batch_size = 64

print("Calibration windows:", len(windows))

# Collect reconstruction errors
for offset in range(0, len(windows), batch_size):

    chunk = windows[offset:offset + batch_size]

    batch = torch.stack([
        window["features"] for window in chunk
    ])

    results = engine.predict(batch)

    for result in results:

        records.append({
            name: result["feature_errors"][name]
            for name in navigation_features
        })

    if offset % 640 == 0:
        print(f"Processed: {len(records)}/{len(windows)}")


errors = pd.DataFrame(records)

assert len(errors) == len(windows)
assert np.isfinite(errors.to_numpy()).all()

# Build individual reference distributions
calibration = {}

for feature in navigation_features:

    values = errors[feature].to_numpy()

    calibration[feature] = {
        "count": int(len(values)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


print("\n--- FEATURE CALIBRATION ---")

print(
    pd.DataFrame(calibration)
    .T.round(6)
    .to_string()
)

# Save calibration parameters
output_path = Path("configs/feature_calibration.json")

output_path.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with open(output_path, "w", encoding="utf-8") as f:

    json.dump(calibration, f, indent=4)


print("\nCalibration saved:", output_path)

print("\nCALIBRATION COMPLETED")