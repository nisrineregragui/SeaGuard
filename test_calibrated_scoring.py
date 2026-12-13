import torch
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

speed_idx = FEATURE_INDEX["speed_raw"]

records = []

for window in windows:

    cohort = pipeline.normalizer.cohorts.get(
        str(window["superclass_id"]),
        pipeline.normalizer.cohorts["0"],
    )

    params = cohort["speed_raw"]

    original = window["features"].clone()

    speed_knots = (
        original[:, speed_idx] * params["scale"]
        + params["center"]
    )

    moving_ratio = (
        speed_knots >= 5.0
    ).float().mean().item()

    if moving_ratio < 0.8:
        continue

    # Inject speed anomaly
    modified = original.clone()

    modified[25:35, speed_idx] += (
        20.0 / params["scale"]
    )

    # Transformer inference
    before, after = engine.predict(
        torch.stack([original, modified])
    )

    # Calibrated scoring
    original_result = scorer.score(
        before["feature_errors"]
    )

    modified_result = scorer.score(
        after["feature_errors"]
    )

    records.append({
        "vessel_id": window["vessel_id_int"],

        "original_score":
            original_result["calibrated_score"],

        "modified_score":
            modified_result["calibrated_score"],

        "original_speed_score":
            original_result["feature_scores"]["speed_raw"],

        "modified_speed_score":
            modified_result["feature_scores"]["speed_raw"],

        "original_anomaly":
            original_result["is_anomaly"],

        "modified_anomaly":
            modified_result["is_anomaly"],

        "dominant_feature":
            modified_result["dominant_feature"],

        "speed_flag_before":
            "speed_raw" in original_result["anomalous_features"],

        "speed_flag_after":
            "speed_raw" in modified_result["anomalous_features"],
    })


scores = pd.DataFrame(records)

assert len(scores) == 28

print("\n--- CALIBRATED SCORING RESULTS ---")

print(scores.round(4).to_string(index=False))

increased = (
    scores["modified_score"]
    > scores["original_score"]
)

new_alerts = (
    ~scores["original_anomaly"]
    & scores["modified_anomaly"]
)

new_speed_alerts = (
    ~scores["speed_flag_before"]
    & scores["speed_flag_after"]
)

print("\n--- SUMMARY ---")

print("Tested windows:", len(scores))

print("Score increased:", increased.sum())

print(
    "Original alerts:",
    scores["original_anomaly"].sum()
)

print(
    "Injected alerts:",
    scores["modified_anomaly"].sum()
)

print("New alerts:", new_alerts.sum())

print(
    "Speed alerts before injection:",
    scores["speed_flag_before"].sum()
)

print(
    "Speed alerts after injection:",
    scores["speed_flag_after"].sum()
)

print("New speed alerts:", new_speed_alerts.sum())

print(
    "Median original speed score:",
    scores["original_speed_score"].median()
)

print(
    "Median modified speed score:",
    scores["modified_speed_score"].median()
)

print("\n--- DOMINANT FEATURES AFTER INJECTION ---")

print(scores["dominant_feature"].value_counts())

print("\nEXPERIMENT COMPLETED")