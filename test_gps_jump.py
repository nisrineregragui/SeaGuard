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

gps_features = [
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

    target_timestamp = window["start_timestamp"] + 750

    candidates = trip.index[
        (trip["timestamp_sec"] >= target_timestamp)
        & (
            trip["timestamp_sec"]
            <= window["end_timestamp"] - 60
        )
    ]

    if len(candidates) == 0:
        continue

    idx = int(candidates[0])

    if idx == 0 or idx >= len(trip) - 1:
        continue

    modified_trip = trip.copy()

    # Inject a GPS jump of 2 km east
    latitude = trip.loc[idx, "lat_raw"]

    longitude_offset = 2.0 / (
        111.32 * np.cos(np.radians(latitude))
    )

    modified_trip.loc[idx, "lon_raw"] += (
        longitude_offset
    )

    # Recalculate displacement at the affected points
    for j in [idx, idx + 1]:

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

    # Apply preprocessing to the modified trip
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

    # Transformer inference
    before, after = engine.predict(
        torch.stack([original, modified])
    )

    original_result = scorer.score(
        before["feature_errors"]
    )

    modified_result = scorer.score(
        after["feature_errors"]
    )

    original_gps_score = max(
        original_result["feature_scores"][name]
        for name in gps_features
    )

    modified_gps_score = max(
        modified_result["feature_scores"][name]
        for name in gps_features
    )

    records.append({
        "vessel_id": window["vessel_id_int"],

        "original_score":
            original_result["calibrated_score"],

        "modified_score":
            modified_result["calibrated_score"],

        "original_gps_score": original_gps_score,

        "modified_gps_score": modified_gps_score,

        "original_anomaly":
            original_result["is_anomaly"],

        "modified_anomaly":
            modified_result["is_anomaly"],

        "gps_flag_before":
            original_gps_score > 1.0,

        "gps_flag_after":
            modified_gps_score > 1.0,

        "dominant_feature":
            modified_result["dominant_feature"],
    })


scores = pd.DataFrame(records)

assert len(scores) > 0

print("\n--- GPS JUMP RESULTS ---")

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
    "GPS score increased:",
    (
        scores["modified_gps_score"]
        > scores["original_gps_score"]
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
    "GPS alerts before:",
    scores["gps_flag_before"].sum()
)

print(
    "GPS alerts after:",
    scores["gps_flag_after"].sum()
)

print(
    "New GPS alerts:",
    (
        ~scores["gps_flag_before"]
        & scores["gps_flag_after"]
    ).sum()
)

print(
    "Median original GPS score:",
    scores["original_gps_score"].median()
)

print(
    "Median modified GPS score:",
    scores["modified_gps_score"].median()
)

print("\n--- DOMINANT FEATURES AFTER INJECTION ---")

print(scores["dominant_feature"].value_counts())

print("\nEXPERIMENT COMPLETED")