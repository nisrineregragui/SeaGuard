import torch
import numpy as np
import pandas as pd

from pathlib import Path

from seaguard.models.features import FEATURE_INDEX
from seaguard.preprocessing.pipeline import MaritimePreprocessingPipeline
from seaguard.inference.transformer_engine import TransformerInferenceEngine
from seaguard.inference.calibrated_scorer import CalibratedScorer


path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=99/shard_99.parquet"
)

df = pd.read_parquet(path)

pipeline = MaritimePreprocessingPipeline()
windows = pipeline.transform(df)

engine = TransformerInferenceEngine()
scorer = CalibratedScorer()

frozen_features = [
    "delta_x_nm",
    "delta_y_nm",
]

records = []

for window in windows:

    cohort = pipeline.normalizer.cohorts.get(
        str(window["superclass_id"]),
        pipeline.normalizer.cohorts["0"],
    )

    params = cohort["speed_raw"]

    speed = (
        window["features"][:, FEATURE_INDEX["speed_raw"]]
        * params["scale"]
        + params["center"]
    )

    if (speed >= 5.0).float().mean().item() < 0.8:
        continue

    # Retrieve original AIS trip
    trip = df[
        (df["vessel_id_int"] == window["vessel_id_int"])
        & (df["trip_id"] == window["trip_id"])
    ].copy()

    trip = (
        trip.sort_values("timestamp_sec")
        .drop_duplicates("timestamp_sec")
        .reset_index(drop=True)
    )

    start = window["start_timestamp"] + 750
    end = start + 300

    affected = trip.index[
        (trip["timestamp_sec"] >= start)
        & (trip["timestamp_sec"] < end)
    ]

    if len(affected) < 2:
        continue

    first = int(affected[0])
    last = int(affected[-1])

    if first == 0 or last >= len(trip) - 1:
        continue

    modified_trip = trip.copy()

    # 1. Freeze GPS coordinates
    frozen_lat = trip.loc[first - 1, "lat_raw"]
    frozen_lon = trip.loc[first - 1, "lon_raw"]

    modified_trip.loc[affected, "lat_raw"] = frozen_lat
    modified_trip.loc[affected, "lon_raw"] = frozen_lon

    # 2. Recalculate geographical displacements
    # Include the first observation after the freeze
    for j in range(first, last + 2):

        dt = (
            trip.loc[j, "timestamp_sec"]
            - trip.loc[j - 1, "timestamp_sec"]
        )

        if dt <= 0 or dt > 900:
            continue

        lat = modified_trip.loc[j, "lat_raw"]

        delta_lon = (
            modified_trip.loc[j, "lon_raw"]
            - modified_trip.loc[j - 1, "lon_raw"]
        )

        delta_lat = (
            modified_trip.loc[j, "lat_raw"]
            - modified_trip.loc[j - 1, "lat_raw"]
        )

        delta_x = (
            delta_lon
            * np.cos(np.radians(lat))
            * 60.0
        )

        delta_y = delta_lat * 60.0

        modified_trip.loc[j, "delta_x_nm"] = delta_x
        modified_trip.loc[j, "delta_y_nm"] = delta_y

        distance_nm = np.sqrt(
            delta_x ** 2 + delta_y ** 2
        )

        modified_trip.loc[j, "actual_speed_knots"] = (
            distance_nm * 3600.0 / dt
        )

    # 3. Apply preprocessing
    modified_windows = pipeline.transform(
        modified_trip
    )

    matching = [
        w for w in modified_windows
        if w["start_timestamp"]
        == window["start_timestamp"]
    ]

    if not matching:
        continue

    original = window["features"]
    modified = matching[0]["features"]

    if torch.equal(original, modified):
        continue

    # Verify that reported AIS speed remains unchanged
    assert torch.equal(
        original[:, FEATURE_INDEX["speed_raw"]],
        modified[:, FEATURE_INDEX["speed_raw"]],
    )

    # 4. Transformer inference
    before, after = engine.predict(
        torch.stack([original, modified])
    )

    original_result = scorer.score(
        before["feature_errors"]
    )

    modified_result = scorer.score(
        after["feature_errors"]
    )

    original_frozen_score = max(
        original_result["feature_scores"][name]
        for name in frozen_features
    )

    modified_frozen_score = max(
        modified_result["feature_scores"][name]
        for name in frozen_features
    )

    records.append({
        "vessel_id": window["vessel_id_int"],

        "frozen_observations": len(affected),

        "original_score":
            original_result["calibrated_score"],

        "modified_score":
            modified_result["calibrated_score"],

        "original_frozen_score":
            original_frozen_score,

        "modified_frozen_score":
            modified_frozen_score,

        "original_anomaly":
            original_result["is_anomaly"],

        "modified_anomaly":
            modified_result["is_anomaly"],

        "frozen_flag_before":
            original_frozen_score > 1.0,

        "frozen_flag_after":
            modified_frozen_score > 1.0,

        "dominant_feature":
            modified_result["dominant_feature"],
    })


scores = pd.DataFrame(records)

assert len(scores) > 0

print("\n--- FROZEN POSITION RESULTS ---")

print(scores.round(4).to_string(index=False))

print("\n--- SUMMARY ---")

print("Tested windows:", len(scores))

print("Skipped windows:", 28 - len(scores))

print(
    "Global score increased:",
    (
        scores["modified_score"]
        > scores["original_score"]
    ).sum()
)

print(
    "Frozen position score increased:",
    (
        scores["modified_frozen_score"]
        > scores["original_frozen_score"]
    ).sum()
)

print(
    "Original alerts:",
    scores["original_anomaly"].sum()
)

print(
    "Injected alerts:",
    scores["modified_anomaly"].sum()
)

print(
    "Frozen-related alerts before:",
    scores["frozen_flag_before"].sum()
)

print(
    "Frozen-related alerts after:",
    scores["frozen_flag_after"].sum()
)

print(
    "New frozen-related alerts:",
    (
        ~scores["frozen_flag_before"]
        & scores["frozen_flag_after"]
    ).sum()
)

print(
    "Median original frozen score:",
    scores["original_frozen_score"].median()
)

print(
    "Median modified frozen score:",
    scores["modified_frozen_score"].median()
)

print("\n--- DOMINANT FEATURES AFTER INJECTION ---")

print(scores["dominant_feature"].value_counts())

print("\nEXPERIMENT COMPLETED")