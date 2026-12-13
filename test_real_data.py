import pandas as pd
import torch
import time
from pathlib import Path

from seaguard.preprocessing.pipeline import (
    MaritimePreprocessingPipeline,
)

path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

pipeline = MaritimePreprocessingPipeline()

start = time.perf_counter()

windows = pipeline.transform(df)

elapsed = time.perf_counter() - start

print("Input observations:", len(df))
print("Generated windows:", len(windows))
print("Processing time:", round(elapsed, 2), "seconds")

assert len(windows) > 0

print(
    "Unique vessels:",
    len(set(w["vessel_id_int"] for w in windows))
)

print("\nFirst window:")
print("Vessel:", windows[0]["vessel_id_int"])
print("Trip:", windows[0]["trip_id"])
print("Shape:", windows[0]["features"].shape)
print("Reliability:", windows[0]["reliability"].mean().item())

assert all(
    w["features"].shape == (60, 41)
    for w in windows
)

assert all(
    torch.isfinite(w["features"]).all()
    for w in windows
)

print("\nTEST PASSED")