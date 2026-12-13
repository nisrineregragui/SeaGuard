import torch
import pandas as pd

from pathlib import Path

from seaguard.models.features import FEATURE_INDEX
from seaguard.preprocessing.pipeline import MaritimePreprocessingPipeline
from seaguard.inference.transformer_engine import TransformerInferenceEngine


path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=99/shard_99.parquet"
)

df = pd.read_parquet(path)

pipeline = MaritimePreprocessingPipeline()
windows = pipeline.transform(df)

engine = TransformerInferenceEngine()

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

    moving_ratio = (speed_knots >= 5.0).float().mean().item()

    if moving_ratio < 0.8:
        continue

    # Inject +20 knots for 10 observations (5 minutes)
    modified = original.clone()

    modified[25:35, speed_idx] += (
        20.0 / params["scale"]
    )

    # Model receives features only
    results = engine.predict(
        torch.stack([original, modified])
    )

    before, after = results

    original_score = before["navigation_score"]
    modified_score = after["navigation_score"]

    records.append({
        "vessel_id": window["vessel_id_int"],
        "original_score": original_score,
        "modified_score": modified_score,
        "score_ratio": modified_score / max(
            original_score, 1e-8
        ),
        "original_speed_error":
            before["feature_errors"]["speed_raw"],
        "modified_speed_error":
            after["feature_errors"]["speed_raw"],
    })


scores = pd.DataFrame(records)

assert len(scores) > 0

print("\n--- SPEED ANOMALY RESULTS ---")

print(scores.round(4).to_string(index=False))

increased = (
    scores["modified_score"]
    > scores["original_score"]
)

print("\n--- SUMMARY ---")

print("Tested windows:", len(scores))

print("Score increased:", increased.sum())

print(
    "Sensitivity rate:",
    round(increased.mean() * 100, 2),
    "%"
)

print(
    "Median score multiplier:",
    round(scores["score_ratio"].median(), 4)
)

print(
    "Median original speed error:",
    scores["original_speed_error"].median()
)

print(
    "Median modified speed error:",
    scores["modified_speed_error"].median()
)

print("\nEXPERIMENT COMPLETED")