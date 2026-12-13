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

records = []

stop_features = [
    "speed_raw",
    "acceleration",
    "jerk",
]


def denormalize(features, name, cohort):

    params = cohort.get(
        name,
        {"center": 0.0, "scale": 1.0},
    )

    scale = params["scale"]

    if abs(scale) <= 1e-6:
        scale = 1.0

    return (
        features[:, FEATURE_INDEX[name]].numpy()
        * scale
        + params["center"]
    )


def normalize(values, name, cohort):

    params = cohort.get(
        name,
        {"center": 0.0, "scale": 1.0},
    )

    scale = params["scale"]

    if abs(scale) <= 1e-6:
        scale = 1.0

    return torch.tensor(
        (values - params["center"]) / scale,
        dtype=torch.float32,
    )


for window in windows:

    cohort = pipeline.normalizer.cohorts.get(
        str(window["superclass_id"]),
        pipeline.normalizer.cohorts["0"],
    )

    original = window["features"].clone()

    speed = denormalize(
        original,
        "speed_raw",
        cohort,
    )

    if (speed >= 5.0).mean() < 0.8:
        continue

    modified = original.clone()

    # 1. Inject sudden stop for 5 minutes
    modified_speed = speed.copy()
    modified_speed[25:35] = 0.0

    modified[:, FEATURE_INDEX["speed_raw"]] = (
        normalize(modified_speed, "speed_raw", cohort)
    )

    # 2. Recalculate acceleration variation
    speed_difference = modified_speed - speed

    acceleration_difference = np.diff(
        speed_difference,
        prepend=speed_difference[0],
    ) / 30.0

    acceleration = denormalize(
        original,
        "acceleration",
        cohort,
    )

    modified_acceleration = (
        acceleration + acceleration_difference
    )

    modified[:, FEATURE_INDEX["acceleration"]] = (
        normalize(
            modified_acceleration,
            "acceleration",
            cohort,
        )
    )

    # 3. Recalculate jerk variation
    jerk_difference = np.diff(
        acceleration_difference,
        prepend=acceleration_difference[0],
    ) / 30.0

    jerk = denormalize(
        original,
        "jerk",
        cohort,
    )

    modified_jerk = jerk + jerk_difference

    modified[:, FEATURE_INDEX["jerk"]] = (
        normalize(modified_jerk, "jerk", cohort)
    )

    # 4. Update turn rate / speed ratio
    ratio = denormalize(
        original,
        "turn_rate_speed_ratio",
        cohort,
    ).copy()

    ratio[25:35] = 0.0

    modified[:, FEATURE_INDEX["turn_rate_speed_ratio"]] = (
        normalize(
            ratio,
            "turn_rate_speed_ratio",
            cohort,
        )
    )

    # 5. Transformer inference
    before, after = engine.predict(
        torch.stack([original, modified])
    )

    original_result = scorer.score(
        before["feature_errors"]
    )

    modified_result = scorer.score(
        after["feature_errors"]
    )

    original_stop_score = max(
        original_result["feature_scores"][name]
        for name in stop_features
    )

    modified_stop_score = max(
        modified_result["feature_scores"][name]
        for name in stop_features
    )

    records.append({
        "vessel_id": window["vessel_id_int"],

        "original_score":
            original_result["calibrated_score"],

        "modified_score":
            modified_result["calibrated_score"],

        "original_stop_score": original_stop_score,

        "modified_stop_score": modified_stop_score,

        "original_anomaly":
            original_result["is_anomaly"],

        "modified_anomaly":
            modified_result["is_anomaly"],

        "stop_flag_before":
            original_stop_score > 1.0,

        "stop_flag_after":
            modified_stop_score > 1.0,

        "dominant_feature":
            modified_result["dominant_feature"],
    })


scores = pd.DataFrame(records)

assert len(scores) == 28

print("\n--- STOP ANOMALY RESULTS ---")

print(scores.round(4).to_string(index=False))

print("\n--- SUMMARY ---")

print("Tested windows:", len(scores))

print(
    "Global score increased:",
    (
        scores["modified_score"]
        > scores["original_score"]
    ).sum()
)

print(
    "Stop score increased:",
    (
        scores["modified_stop_score"]
        > scores["original_stop_score"]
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
    "Stop-related alerts before:",
    scores["stop_flag_before"].sum()
)

print(
    "Stop-related alerts after:",
    scores["stop_flag_after"].sum()
)

print(
    "New stop-related alerts:",
    (
        ~scores["stop_flag_before"]
        & scores["stop_flag_after"]
    ).sum()
)

print(
    "Median original stop score:",
    scores["original_stop_score"].median()
)

print(
    "Median modified stop score:",
    scores["modified_stop_score"].median()
)

print("\n--- DOMINANT FEATURES AFTER INJECTION ---")

print(scores["dominant_feature"].value_counts())

print("\nEXPERIMENT COMPLETED")