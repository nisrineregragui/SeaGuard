from pathlib import Path
from functools import lru_cache

import pandas as pd


DATA_PATH = (
    Path.home()
    / "Downloads"
    / "navisight-reference"
    / "data"
    / "processed"
    / "year=2019"
    / "month=12"
    / "vessel_bucket=99"
    / "shard_99.parquet"
)
_local = Path(__file__).resolve().parents[1] / "data" / "shard_99.parquet"
if _local.is_file():
    DATA_PATH = _local



@lru_cache(maxsize=1)
def load_ais_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"AIS dataset not found: {DATA_PATH}"
        )

    df = pd.read_parquet(DATA_PATH)

    df = df.sort_values(
        ["vessel_id_int", "trip_id", "timestamp_sec"]
    )

    df = df.drop_duplicates(
        subset=["vessel_id_int", "trip_id", "timestamp_sec"]
    )

    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = load_ais_data()

    print("=== SeaGuard AIS Data Service ===")
    print("Observations:", len(df))
    print("Vessels:", df["vessel_id_int"].nunique())
    print("Trips:", df["trip_id"].nunique())

    print("\nAIS sample:")

    print(
        df[
            [
                "vessel_id_int",
                "timestamp_sec",
                "lat_raw",
                "lon_raw",
                "speed_raw",
                "course_raw"
            ]
        ].head()
    )