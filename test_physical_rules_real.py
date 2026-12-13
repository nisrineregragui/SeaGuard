from pathlib import Path

import pandas as pd

from seaguard.inference.physical_rules import PhysicalRulesEngine


path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=99/shard_99.parquet"
)

df = pd.read_parquet(path)

engine = PhysicalRulesEngine()

results = []

print("Original observations:", len(df))
print("Unique vessels:", df["vessel_id_int"].nunique())

# Process each vessel and trip independently

for (vessel_id, trip_id), group in df.groupby(
    ["vessel_id_int", "trip_id"]
):

    detected = engine.detect(group)

    results.append(detected)


results = pd.concat(results, ignore_index=True)

rules = [
    "speed_anomaly",
    "course_anomaly",
    "unexpected_stop",
    "gps_jump",
    "frozen_position",
]

print("\n--- PHYSICAL RULES SUMMARY ---")

for rule in rules:

    count = int(results[rule].sum())

    percentage = count / len(results) * 100

    print(
        f"{rule:25s}: {count:5d} "
        f"({percentage:.2f}%)"
    )


alerts = results[results["physical_anomaly"]]

print("\n--- GLOBAL SUMMARY ---")

print("Analyzed observations:", len(results))

print("Anomalous observations:", len(alerts))

print(
    "Alert rate:",
    round(len(alerts) / len(results) * 100, 2),
    "%"
)

print(
    "Vessels with alerts:",
    alerts["vessel_id_int"].nunique()
)

print("\n--- ALERTS PER VESSEL ---")

print(
    results.groupby("vessel_id_int")[rules]
    .sum()
    .to_string()
)

print("\nREAL DATA TEST COMPLETED")




import numpy as np

keys = ["vessel_id_int", "trip_id"]

print("\n--- DATA COVERAGE ---")

valid_groups = df.dropna(subset=keys)

print(
    "Rows with missing group identifiers:",
    len(df) - len(valid_groups)
)

clean = (
    valid_groups
    .sort_values(keys + ["timestamp_sec"])
    .drop_duplicates(
        subset=keys + ["timestamp_sec"]
    )
)

print(
    "Duplicate timestamps removed:",
    len(valid_groups) - len(clean)
)

gaps = (
    clean.groupby(keys)["timestamp_sec"]
    .diff()
    .dropna()
)

eligible = gaps[(gaps > 0) & (gaps <= 120)]

print("Total observation pairs:", len(gaps))

print("Eligible observation pairs:", len(eligible))

print(
    "Temporal coverage:",
    round(len(eligible) / max(len(gaps), 1) * 100, 2),
    "%"
)

print("\n--- TIME GAP DISTRIBUTION ---")

print(
    gaps.describe(
        percentiles=[0.25, 0.5, 0.75, 0.90, 0.95, 0.99]
    )
)

print("\n--- COURSE VALIDITY ---")

print(
    "Valid course percentage:",
    round(
        clean["course_raw"].between(
            0, 360, inclusive="left"
        ).mean() * 100,
        2
    ),
    "%"
)