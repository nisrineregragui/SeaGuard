from pathlib import Path
from functools import lru_cache

import pandas as pd


REPLAY_PATH = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)
_local = Path(__file__).resolve().parents[1] / "data" / "shard_98.parquet"
if _local.is_file():
    REPLAY_PATH = _local


REPLAY_START = int(
    pd.Timestamp("2019-12-10 04:00:00", tz="UTC").timestamp()
)

REPLAY_END = int(
    pd.Timestamp("2019-12-10 08:00:00", tz="UTC").timestamp()
)


@lru_cache(maxsize=1)
def load_replay_data():
    df = pd.read_parquet(REPLAY_PATH)

    replay = df[
        (df["timestamp_sec"] >= REPLAY_START)
        & (df["timestamp_sec"] < REPLAY_END)
    ].copy()

    replay = replay.sort_values(
        ["vessel_id_int", "trip_id", "timestamp_sec"]
    )

    replay = replay.drop_duplicates(
        subset=["vessel_id_int", "trip_id", "timestamp_sec"]
    )

    return replay.reset_index(drop=True)


if __name__ == "__main__":
    df = load_replay_data()

    print("=== SEAGUARD REPLAY SERVICE ===")
    print("Start:", REPLAY_START)
    print("End:", REPLAY_END)
    print("Duration:", (REPLAY_END - REPLAY_START) / 3600, "hours")
    print("Observations:", len(df))
    print("Vessels:", df["vessel_id_int"].nunique())
    print("Trips:", df["trip_id"].nunique())

    print("\nREPLAY SERVICE READY")