import time
import numpy as np
import pandas as pd

from pathlib import Path

from seaguard.inference.hybrid_engine import HybridDetectionEngine


path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=99/shard_99.parquet"
)

df = pd.read_parquet(path)

print("Original observations:", len(df))
print("Unique vessels:", df["vessel_id_int"].nunique())

engine = HybridDetectionEngine()

start = time.perf_counter()

observations, windows = engine.detect(df)

elapsed = time.perf_counter() - start


# 1. Validate outputs

assert not observations.empty
assert not windows.empty

assert len(observations) == 12457

assert len(windows) == 1110

assert np.isfinite(windows["ai_score"]).all()

assert (
    observations["hybrid_anomaly"]
    == (
        observations["ai_anomaly"]
        | observations["physical_anomaly"]
    )
).all()

assert observations.loc[
    observations["ai_evaluated"], "ai_score"
].notna().all()

print("\nOutput validation: PASSED")


# 2. Detection summary

print("\n--- HYBRID DETECTION SUMMARY ---")

print("Analyzed observations:", len(observations))
print("AI windows:", len(windows))

print(
    "AI evaluated observations:",
    observations["ai_evaluated"].sum()
)

print(
    "Physical temporally eligible observations:",
    observations["physical_evaluated"].sum()
)

print(
    "AI alerts:",
    observations["ai_anomaly"].sum()
)

print(
    "Physical alerts:",
    observations["physical_anomaly"].sum()
)

print(
    "Hybrid alerts:",
    observations["hybrid_anomaly"].sum()
)

print(
    "Hybrid alert rate:",
    round(observations["hybrid_anomaly"].mean() * 100, 2),
    "%"
)


# 3. Detection sources

print("\n--- DETECTION SOURCES ---")

print(
    observations["detection_source"]
    .value_counts()
    .to_string()
)


# 4. Navigation regimes

print("\n--- NAVIGATION REGIMES ---")

print(
    windows.groupby("regime").agg(
        windows=("ai_score", "size"),
        median_score=("ai_score", "median"),
        alerts=("ai_anomaly", "sum"),
    ).round(4).to_string()
)


# 5. Alerts per vessel

print("\n--- ALERTS PER VESSEL ---")

print(
    observations.groupby("vessel_id_int").agg(
        observations=("timestamp_sec", "size"),
        ai_alerts=("ai_anomaly", "sum"),
        physical_alerts=("physical_anomaly", "sum"),
        hybrid_alerts=("hybrid_anomaly", "sum"),
    ).to_string()
)


# 6. Performance

print("\n--- PERFORMANCE ---")

print("Execution time:", round(elapsed, 2), "seconds")

print(
    "Observations per second:",
    round(len(observations) / elapsed, 2)
)

print("\nHYBRID ENGINE TEST PASSED")