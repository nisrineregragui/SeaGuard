from pathlib import Path
import pandas as pd

path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

start = int(pd.Timestamp(
    "2019-12-10 04:00:00", tz="UTC"
).timestamp())

end = int(pd.Timestamp(
    "2019-12-10 08:00:00", tz="UTC"
).timestamp())

replay = df[
    (df["timestamp_sec"] >= start)
    & (df["timestamp_sec"] < end)
].copy()

replay = replay.sort_values(
    ["timestamp_sec", "vessel_id_int"]
)

print("=== SEAGUARD REPLAY DATA ===")
print("Observations:", len(replay))
print("Unique vessels:", replay["vessel_id_int"].nunique())

print("\n--- PER VESSEL ---")

print(
    replay.groupby("vessel_id_int")
    .agg(
        observations=("timestamp_sec", "count"),
        first_seen=("timestamp_sec", "min"),
        last_seen=("timestamp_sec", "max"),
        avg_speed=("speed_raw", "mean"),
    )
    .to_string()
)

print("\n--- GLOBAL TIMELINE ---")

print(
    replay.groupby(
        pd.to_datetime(
            replay["timestamp_sec"], unit="s", utc=True
        ).dt.floor("10min")
    )["vessel_id_int"].nunique().to_string()
)

print("\nREPLAY DATA INSPECTION COMPLETED")