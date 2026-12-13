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

course_features = [
    "course_change",
    "turn_rate",
    "turn_rate_speed_ratio",
]

navigation_indices = [
    FEATURE_INDEX[name]
    for name in navigation_features
]

speed_idx = FEATURE_INDEX["speed_raw"]

records = []

batch_size = 64

print("Total windows:", len(windows))

for offset in range(0, len(windows), batch_size):

    chunk = windows[offset:offset + batch_size]

    batch = torch.stack([
        window["features"] for window in chunk
    ])

    results = engine.predict(batch)

    for window, result in zip(chunk, results):

        superclass_id = window["superclass_id"]

        cohort = pipeline.normalizer.cohorts.get(
            str(superclass_id),
            pipeline.normalizer.cohorts["0"],
        )

        speed_params = cohort["speed_raw"]

        # Recover speed in knots before clipping
        normalized_speed = (
            window["features"][:, speed_idx].numpy()
        )

        speed_knots = (
            normalized_speed * speed_params["scale"]
            + speed_params["center"]
        )

        low_speed = speed_knots < 0.5

        # Reconstruction errors
        actual = np.clip(
            window["features"].numpy(),
            -50.0,
            50.0,
        )

        predicted = result["reconstruction"]

        errors = (
            actual[:, navigation_indices]
            - predicted[:, navigation_indices]
        ) ** 2

        adaptive_errors = errors.copy()

        # Reduce course-related errors at low speed
        for name in course_features:

            idx = navigation_features.index(name)

            adaptive_errors[low_speed, idx] *= 0.1

        adaptive_score = np.linalg.norm(
            adaptive_errors.mean(axis=0)
        )

        records.append({
            "superclass_id": superclass_id,
            "original_score": result["navigation_score"],
            "adaptive_score": float(adaptive_score),
            "low_speed_ratio": float(low_speed.mean()),
        })

    if offset % 640 == 0:
        print(f"Processed: {len(records)}/{len(windows)}")


scores = pd.DataFrame(records)

print("\n--- GLOBAL COMPARISON ---")

print(
    scores[["original_score", "adaptive_score"]]
    .describe(percentiles=[0.50, 0.75, 0.90, 0.95, 0.99])
)

print("\n--- COMPARISON BY SUPERCLASS ---")

print(
    scores.groupby("superclass_id")[
        ["original_score", "adaptive_score", "low_speed_ratio"]
    ].median().to_string()
)

print("\n--- LOW SPEED WINDOWS ---")

low_speed_windows = scores["low_speed_ratio"] >= 0.5

print("Windows:", low_speed_windows.sum())

print(
    scores.loc[
        low_speed_windows,
        ["original_score", "adaptive_score"]
    ].describe()
)

print("\n--- MOVING VESSELS ---")

moving_windows = scores["low_speed_ratio"] == 0

print("Windows:", moving_windows.sum())

assert np.allclose(
    scores.loc[moving_windows, "original_score"],
    scores.loc[moving_windows, "adaptive_score"],
    rtol=1e-5,
    atol=1e-6,
)

assert np.isfinite(scores["adaptive_score"]).all()

assert (
    scores["adaptive_score"]
    <= scores["original_score"] * 1.00001 + 1e-6
).all()

print("\nTEST PASSED")