import pandas as pd
from pathlib import Path

from seaguard.models.features import ALL_FEATURES

path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

print("Observations:", len(df))
print("Unique vessels:", df["vessel_id_int"].nunique())
print("Unique trips:", df["trip_id"].nunique())

print("\nDate range:")
print("Start:", df["datetime"].min())
print("End:", df["datetime"].max())

print("\nMissing features:")
print(set(ALL_FEATURES) - set(df.columns))

print("\nTop 10 vessels by observations:")
print(df.groupby("mmsi_str").size().nlargest(10))

print("\nGeographic bounds:")
print(df[["lat_raw", "lon_raw"]].describe())

print("\nReliability:")
print(df["reliability_score"].describe())

print("\nMissing feature values:")
print(df[ALL_FEATURES].isna().sum().loc[lambda x: x > 0])