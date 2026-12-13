import time
import json
import torch
import numpy as np
import pandas as pd

from pathlib import Path

from seaguard.models.features import FEATURE_INDEX
from seaguard.preprocessing.pipeline import MaritimePreprocessingPipeline
from seaguard.inference.transformer_engine import TransformerInferenceEngine


# Load AIS dataset
path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

# Preprocessing
pipeline = MaritimePreprocessingPipeline()
windows = pipeline.transform(df)

# Initialize inference engine
engine = TransformerInferenceEngine()

print("Total windows:", len(windows))

batch_size = 64
records = []

start = time.perf_counter()

# Batch inference
for offset in range(0, len(windows), batch_size):

    chunk = windows[offset:offset + batch_size]

    batch = torch.stack([
        window["features"] for window in chunk
    ])

    results = engine.predict(batch)

    for window, result in zip(chunk, results):

        records.append({
            "vessel_id": window["vessel_id_int"],

            "trip_id": window["trip_id"],

            "superclass_id": window["superclass_id"],

            "navigation_score": result["navigation_score"],

            "weather_score": result["weather_score"],

            "extreme_value_count": result["extreme_value_count"],

            "extreme_value_ratio": result["extreme_value_ratio"],

            "dominant_feature": max(
                (
                    name
                    for name in result["feature_errors"]
                    if name not in engine.weather_features
                ),
                key=result["feature_errors"].get,
            ),
        })

    if offset % 640 == 0:
        print(f"Processed: {len(records)}/{len(windows)}")


scores = pd.DataFrame(records)

# Validate inference results
assert len(scores) == len(windows)

assert np.isfinite(
    scores[["navigation_score", "weather_score"]].to_numpy()
).all()


# ==================================================
# 1. GLOBAL SCORE DISTRIBUTION
# ==================================================

print("\n--- GLOBAL SCORE DISTRIBUTION ---")

print(
    scores[["navigation_score", "weather_score"]].describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
    )
)


# ==================================================
# 2. NAVIGATION SCORE BY VESSEL
# ==================================================

print("\n--- NAVIGATION SCORE BY VESSEL ---")

print(
    scores.groupby("vessel_id")["navigation_score"]
    .agg(["count", "min", "median", "mean", "max"])
    .to_string()
)


# ==================================================
# 3. EXTREME VALUES
# ==================================================

print("\n--- EXTREME VALUES ---")

extreme_windows = scores["extreme_value_count"] > 0

print(
    "Windows with extreme values:",
    extreme_windows.sum()
)

print(
    "Percentage:",
    round(extreme_windows.mean() * 100, 2),
    "%"
)


# ==================================================
# 4. SCORES WITHOUT EXTREME VALUES
# ==================================================

print("\n--- SCORES WITHOUT EXTREME VALUES ---")

print(
    scores.loc[~extreme_windows, "navigation_score"].describe(
        percentiles=[0.50, 0.75, 0.90, 0.95, 0.99]
    )
)


# ==================================================
# 5. QUALITY FLAGS ANALYSIS
# ==================================================

quality_flags = [
    "flag_speed_anomaly",
    "flag_frozen_position",
    "flag_position_jump",
    "flag_null_course",
    "flag_land_ingress",
]

for flag in quality_flags:

    idx = FEATURE_INDEX[flag]

    scores[flag] = [
        bool((w["features"][:, idx] > 0).any().item())
        for w in windows
    ]

scores["mean_reliability"] = [
    w["reliability"].mean().item()
    for w in windows
]

print("\n--- QUALITY FLAGS ANALYSIS ---")

for flag in quality_flags:

    print(f"\n{flag}:")

    print(
        scores.groupby(flag)["navigation_score"]
        .agg(["count", "median", "mean", "max"])
    )


# ==================================================
# 6. RELIABILITY CORRELATION
# ==================================================

print("\n--- RELIABILITY CORRELATION ---")

print(
    scores[["mean_reliability", "navigation_score"]]
    .corr(method="spearman")
)


# ==================================================
# 7. WINDOWS WITHOUT QUALITY FLAGS
# ==================================================

print("\n--- WINDOWS WITHOUT QUALITY FLAGS ---")

clean_mask = (
    ~scores[quality_flags].any(axis=1)
    & (scores["extreme_value_count"] == 0)
)

print(
    scores.loc[clean_mask, "navigation_score"]
    .describe(percentiles=[0.75, 0.90, 0.95, 0.99])
)


# ==================================================
# 8. NORMALIZATION SCALES
# ==================================================

with open("configs/global_stats.json", encoding="utf-8") as f:
    stats = json.load(f)

features_to_check = [
    "speed_raw",
    "acceleration",
    "jerk",
    "turn_rate",
    "course_change",
    "turn_rate_speed_ratio",
    "delta_x_nm",
    "delta_y_nm",
]

print("\n--- NORMALIZATION SCALES ---")

for superclass_id in sorted(scores["superclass_id"].unique()):

    cohort = stats["global_cohort_scales"].get(
        str(int(superclass_id)),
        stats["global_cohort_scales"]["0"],
    )

    subset = scores[
        scores["superclass_id"] == superclass_id
    ]

    print(f"\nSuperclass: {superclass_id}")

    print("Windows:", len(subset))

    print(
        "Median score:",
        subset["navigation_score"].median()
    )

    for feature in features_to_check:

        params = cohort.get(feature)

        if params is not None:

            print(
                f"{feature:25s} | "
                f"Center: {params['center']:12.6f} | "
                f"Scale: {params['scale']:12.8f}"
            )


# ==================================================
# 9. DOMINANT FEATURES BY SUPERCLASS
# ==================================================

print("\n--- DOMINANT FEATURES BY SUPERCLASS ---")

dominant_features = pd.crosstab(
    scores["superclass_id"],
    scores["dominant_feature"],
    normalize="index",
).mul(100).round(2)

print(dominant_features.to_string())


# ==================================================
# EXECUTION SUMMARY
# ==================================================

print(
    "\nExecution time:",
    round(time.perf_counter() - start, 2),
    "seconds"
)

print("\nANALYSIS COMPLETED")