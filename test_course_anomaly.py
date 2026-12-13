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

course_features = [
    "course_change",
    "turn_rate",
    "turn_rate_speed_ratio",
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

    # Recover COG from circular encoding
    course_sin = original[
        :, FEATURE_INDEX["course_sin"]
    ].numpy()

    course_cos = original[
        :, FEATURE_INDEX["course_cos"]
    ].numpy()

    course = np.degrees(
        np.arctan2(course_sin, course_cos)
    ) % 360.0

    # Inject a 90-degree deviation for 5 minutes
    offset = np.zeros(len(course))

    offset[25:35] = 90.0

    modified_course = (course + offset) % 360.0

    radians = np.radians(modified_course)

    modified[:, FEATURE_INDEX["course_sin"]] = (
        torch.tensor(np.sin(radians), dtype=torch.float32)
    )

    modified[:, FEATURE_INDEX["course_cos"]] = (
        torch.tensor(np.cos(radians), dtype=torch.float32)
    )

    # Preserve original derivatives and add
    # the changes introduced by the injection
    offset_change = np.diff(
        offset,
        prepend=offset[0],
    )

    affected = offset_change != 0

    course_change = denormalize(
        original,
        "course_change",
        cohort,
    ).copy()

    course_change[affected] = (
        (
            course_change[affected]
            + offset_change[affected]
            + 180.0
        ) % 360.0
    ) - 180.0

    turn_rate = denormalize(
        original,
        "turn_rate",
        cohort,
    ).copy()

    turn_rate[affected] = (
        course_change[affected] / 30.0
    )

    ratio = denormalize(
        original,
        "turn_rate_speed_ratio",
        cohort,
    ).copy()

    ratio[affected] = np.where(
        speed[affected] >= 0.5,
        turn_rate[affected] / (
            speed[affected] + 1e-4
        ),
        0.0,
    )

    ratio = np.clip(ratio, -50.0, 50.0)

    modified[:, FEATURE_INDEX["course_change"]] = (
        normalize(course_change, "course_change", cohort)
    )

    modified[:, FEATURE_INDEX["turn_rate"]] = (
        normalize(turn_rate, "turn_rate", cohort)
    )

    modified[:, FEATURE_INDEX["turn_rate_speed_ratio"]] = (
        normalize(ratio, "turn_rate_speed_ratio", cohort)
    )

    # Model receives features only
    before, after = engine.predict(
        torch.stack([original, modified])
    )

    original_result = scorer.score(
        before["feature_errors"]
    )

    modified_result = scorer.score(
        after["feature_errors"]
    )

    original_course_score = max(
        original_result["feature_scores"][name]
        for name in course_features
    )

    modified_course_score = max(
        modified_result["feature_scores"][name]
        for name in course_features
    )

    records.append({
        "vessel_id": window["vessel_id_int"],
        "original_score":
            original_result["calibrated_score"],
        "modified_score":
            modified_result["calibrated_score"],
        "original_course_score": original_course_score,
        "modified_course_score": modified_course_score,
        "original_anomaly":
            original_result["is_anomaly"],
        "modified_anomaly":
            modified_result["is_anomaly"],
        "dominant_feature":
            modified_result["dominant_feature"],
        "course_flag_before": original_course_score > 1.0,
        "course_flag_after": modified_course_score > 1.0,
    })


scores = pd.DataFrame(records)

assert len(scores) == 28

print("\n--- COURSE ANOMALY RESULTS ---")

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
    "Course score increased:",
    (
        scores["modified_course_score"]
        > scores["original_course_score"]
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
    "Course alerts before:",
    scores["course_flag_before"].sum()
)

print(
    "Course alerts after:",
    scores["course_flag_after"].sum()
)

print(
    "New course alerts:",
    (
        ~scores["course_flag_before"]
        & scores["course_flag_after"]
    ).sum()
)

print(
    "Median original course score:",
    scores["original_course_score"].median()
)

print(
    "Median modified course score:",
    scores["modified_course_score"].median()
)

print("\n--- DOMINANT FEATURES AFTER INJECTION ---")

print(scores["dominant_feature"].value_counts())

print("\nEXPERIMENT COMPLETED")