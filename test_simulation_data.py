import torch
import pandas as pd

from pathlib import Path

from seaguard.models.features import FEATURE_INDEX
from seaguard.preprocessing.pipeline import MaritimePreprocessingPipeline


path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=99/shard_99.parquet"
)

df = pd.read_parquet(path)

pipeline = MaritimePreprocessingPipeline()
windows = pipeline.transform(df)

speed_idx = FEATURE_INDEX["speed_raw"]

moving_windows = []

for window in windows:

    cohort = pipeline.normalizer.cohorts.get(
        str(window["superclass_id"]),
        pipeline.normalizer.cohorts["0"],
    )

    params = cohort["speed_raw"]

    speed = (
        window["features"][:, speed_idx]
        * params["scale"]
        + params["center"]
    )

    moving_ratio = (speed >= 5.0).float().mean().item()

    if moving_ratio >= 0.8:

        moving_windows.append(window)


print("Total windows:", len(windows))

print("Moving windows:", len(moving_windows))

print(
    "Unique moving vessels:",
    len({
        w["vessel_id_int"]
        for w in moving_windows
    })
)

print("\n--- MOVING WINDOWS BY VESSEL ---")

print(
    pd.Series(
        [w["vessel_id_int"] for w in moving_windows],
        dtype="int64",
    ).value_counts()
)

assert len(moving_windows) > 0

print("\nTEST PASSED")