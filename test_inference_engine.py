import torch
import numpy as np
import pandas as pd

from pathlib import Path

from seaguard.models.features import FEATURE_INDEX
from seaguard.preprocessing.pipeline import MaritimePreprocessingPipeline
from seaguard.inference.transformer_engine import TransformerInferenceEngine


# Load real AIS data
path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

pipeline = MaritimePreprocessingPipeline()
windows = pipeline.transform(df)

engine = TransformerInferenceEngine()

# Select one window per vessel
selected = {}

for window in windows:
    vessel_id = window["vessel_id_int"]

    if vessel_id not in selected:
        selected[vessel_id] = window["features"]

batch = torch.stack(list(selected.values()))

print("Vessels tested:", len(selected))
print("Input shape:", batch.shape)

# Normal inference
results = engine.predict(batch)

assert len(results) == len(selected)

for result in results:

    for key in [
        "anomaly_score",
        "navigation_score",
        "weather_score",
    ]:
        assert np.isfinite(result[key])
        assert result[key] >= 0

    assert result["navigation_observation_scores"].shape == (60,)
    assert np.isfinite(
        result["navigation_observation_scores"]
    ).all()

    assert np.isclose(
        result["anomaly_score"] ** 2,
        result["navigation_score"] ** 2
        + result["weather_score"] ** 2,
        rtol=1e-5,
    )

print("\nMulti-vessel inference: PASSED")

# Inject a speed perturbation
perturbed = batch.clone()

speed_idx = FEATURE_INDEX["speed_raw"]

perturbed[:, 25:35, speed_idx] += 5.0

perturbed_results = engine.predict(perturbed)

increased = 0

print("\n--- MULTI-VESSEL SPEED TEST ---")

for vessel_id, original, modified in zip(
    selected.keys(),
    results,
    perturbed_results,
):

    before = original["navigation_score"]
    after = modified["navigation_score"]

    if after > before:
        increased += 1

    print(
        f"Vessel {vessel_id} | "
        f"Original: {before:.6f} | "
        f"Perturbed: {after:.6f}"
    )

print(
    f"\nScore increased: {increased}/{len(selected)}"
)

print("\nTECHNICAL TEST PASSED")




print("\n--- EXTREME SCORES DIAGNOSTIC ---")

worst_indices = sorted(
    range(len(results)),
    key=lambda i: results[i]["navigation_score"],
    reverse=True,
)[:5]

vessel_ids = list(selected.keys())

for i in worst_indices:

    result = results[i]

    print(f"\nVessel: {vessel_ids[i]}")
    print("Navigation score:", result["navigation_score"])

    for name, error in result["feature_errors"].items():

        if name in engine.weather_features:
            continue

        idx = FEATURE_INDEX[name]

        actual = batch[i, :, idx].numpy()
        predicted = result["reconstruction"][:, idx]

        print(
            f"{name:25s} | "
            f"MSE: {error:14.6f} | "
            f"Input min: {actual.min():12.4f} | "
            f"Input max: {actual.max():12.4f} | "
            f"Pred min: {predicted.min():10.4f} | "
            f"Pred max: {predicted.max():10.4f}"
        )


print("\n--- CLIPPING COMPARISON ---")

clipped_batch = torch.clamp(
    batch,
    min=-50.0,
    max=50.0,
)

clipped_results = engine.predict(clipped_batch)

for vessel_id, original, clipped in zip(
    selected.keys(),
    results,
    clipped_results,
):
    print(
        f"Vessel {vessel_id} | "
        f"Before: {original['navigation_score']:.6f} | "
        f"After: {clipped['navigation_score']:.6f}"
    )

print("\nClipped values:", (batch.abs() > 50).sum().item())
print("Total values:", batch.numel())