import pandas as pd
from pathlib import Path

path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

df = df.sort_values(
    ["vessel_id_int", "timestamp_sec"]
).copy()

df["time_gap"] = (
    df.groupby("vessel_id_int")["timestamp_sec"]
    .diff()
)

df["large_gap"] = df["time_gap"] > 900

df["abs_course_change"] = df["course_change"].abs()

print("\n--- COURSE CHANGE BY TIME GAP ---")

print(
    df.groupby("large_gap")["abs_course_change"]
    .agg(["count", "median", "mean", "max"])
)

print("\n--- COURSE CHANGE BY SUPERCLASS ---")

print(
    df.groupby("vessel_superclass_id")["abs_course_change"]
    .describe(percentiles=[0.90, 0.95, 0.99])
    .to_string()
)

print("\n--- LARGE COURSE CHANGES ---")

print(
    df.nlargest(15, "abs_course_change")[
        [
            "vessel_superclass_id",
            "speed_raw",
            "course_raw",
            "course_change",
            "time_gap",
            "flag_null_course",
        ]
    ].to_string(index=False)
)