import json
import torch
import numpy as np
import pandas as pd

from pathlib import Path

from seaguard.models.features import FEATURE_INDEX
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

speed_idx = FEATURE_INDEX["speed_raw"]

records = []


def get_regime(window):

    cohort = pipeline.normalizer.cohorts.get(
        str(window["superclass_id"]),
        pipeline.normalizer.cohorts["0"],
    )

    params = cohort["speed_raw"]

    scale = params["scale"]

    if abs(scale) <= 1e-6:
        scale = 1.0

    speed = (
        window["features"][:, speed_idx]
        * scale
        + params["center"]
    ).numpy()

    median_speed = float(np.median(speed))

    if median_speed < 0.5:
        return "stationary"

    if median_speed < 5.0:
        return "maneuvering"

    return "cruising"


# 1. Collect reconstruction errors

batch_size = 64

print("Calibration windows:", len(windows))

for offset in range(0, len(windows), batch_size):

    chunk = windows[offset:offset + batch_size]

    batch = torch.stack([
        window["features"]
        for window in chunk
    ])

    results = engine.predict(batch)

    for window, result in zip(chunk, results):

        record = {
            "regime": get_regime(window),
            "vessel_id": window["vessel_id_int"],
        }

        for name in navigation_features:

            record[name] = result["feature_errors"][name]

        records.append(record)

    if offset % 640 == 0:
        print(f"Processed: {len(records)}/{len(windows)}")


errors = pd.DataFrame(records)

assert len(errors) == len(windows)
assert np.isfinite(
    errors[navigation_features].to_numpy()
).all()


# 2. Inspect regime distribution

print("\n--- REGIME DISTRIBUTION ---")

print(
    errors.groupby("regime").agg(
        windows=("vessel_id", "size"),
        unique_vessels=("vessel_id", "nunique"),
    )
)


# 3. Calibrate each regime independently

calibration = {}

for regime in [
    "stationary",
    "maneuvering",
    "cruising",
]:

    subset = errors[
        errors["regime"] == regime
    ]

    if subset.empty:
        print(f"\nWARNING: No windows for {regime}")
        continue

    calibration[regime] = {
        "window_count": len(subset),
        "vessel_count": int(
            subset["vessel_id"].nunique()
        ),
        "features": {},
    }

    for feature in navigation_features:

        values = subset[feature].to_numpy()

        calibration[regime]["features"][feature] = {
            "median": float(np.median(values)),
            "p75": float(np.percentile(values, 75)),
            "p90": float(np.percentile(values, 90)),
            "p95": float(np.percentile(values, 95)),
            "p99": float(np.percentile(values, 99)),
            "max": float(np.max(values)),
        }

    print(f"\n--- {regime.upper()} CALIBRATION ---")

    print(
        pd.DataFrame(
            calibration[regime]["features"]
        ).T.round(6).to_string()
    )

    if len(subset) < 100:

        print(
            "WARNING: Limited calibration samples"
        )


# 4. Save calibration

output_path = Path(
    "configs/regime_calibration.json"
)

with open(output_path, "w", encoding="utf-8") as f:

    json.dump(calibration, f, indent=4)


print("\nCalibration saved:", output_path)

print("\nCALIBRATION COMPLETED")