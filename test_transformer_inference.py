import time
import torch
import numpy as np
import pandas as pd

from pathlib import Path

from seaguard.preprocessing.pipeline import (
    MaritimePreprocessingPipeline,
)
from seaguard.inference.transformer_engine import (
    TransformerInferenceEngine,
)

# 1. Charger les données AIS
path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=98/shard_98.parquet"
)

df = pd.read_parquet(path)

# 2. Preprocessing
pipeline = MaritimePreprocessingPipeline()
windows = pipeline.transform(df)

print("Available windows:", len(windows))

# 3. Charger le Transformer
engine = TransformerInferenceEngine()

# 4. Sélectionner 10 fenêtres
selected_windows = windows[:10]

batch = torch.stack([
    w["features"] for w in selected_windows
])

print("Input batch:", batch.shape)

# 5. Inférence
start = time.perf_counter()

results = engine.predict(batch)

elapsed = time.perf_counter() - start

# 6. Afficher les résultats
for i, result in enumerate(results):

    print(f"\n--- Window {i + 1} ---")
    print("Vessel:", selected_windows[i]["vessel_id_int"])
    print("Anomaly score:", result["anomaly_score"])

    print("Top 3 reconstruction errors:")

    for name, error in list(
        result["feature_errors"].items()
    )[:3]:
        print(f"  {name}: {error:.6f}")

# 7. Validation
assert len(results) == 10

for result in results:

    assert np.isfinite(result["anomaly_score"])
    assert result["anomaly_score"] >= 0

    assert result["observation_scores"].shape == (60,)
    assert result["embedding"].shape == (128,)
    assert result["reconstruction"].shape == (60, 41)
    assert len(result["feature_errors"]) == 11

    assert np.isfinite(result["observation_scores"]).all()
    assert np.isfinite(result["embedding"]).all()
    assert np.isfinite(result["reconstruction"]).all()

print("\nInference time:", round(elapsed, 4), "seconds")
print("Time per window:", round(elapsed / 10, 4), "seconds")

print("\nTEST PASSED")

from seaguard.models.features import FEATURE_INDEX

idx = FEATURE_INDEX["visibility"]

actual = batch[:, :, idx].numpy()

predicted = np.stack([
    r["reconstruction"][:, idx]
    for r in results
])

print("\n--- VISIBILITY DIAGNOSTIC ---")

print("\nRaw dataset visibility:")
print(df["visibility"].describe())

print("\nNormalized visibility:")
print("Min:", actual.min())
print("Max:", actual.max())
print("Mean:", actual.mean())
print("Std:", actual.std())

print("\nReconstructed visibility:")
print("Min:", predicted.min())
print("Max:", predicted.max())
print("Mean:", predicted.mean())
print("Std:", predicted.std())

print("\nFirst 10 actual values:")
print(actual[0, :10])

print("\nFirst 10 reconstructed values:")
print(predicted[0, :10])


print("\n--- SEPARATED ANOMALY SCORES ---")

weather_features = [
    "wind_speed",
    "visibility",
    "headwind_component",
]

for i, result in enumerate(results):

    errors = result["feature_errors"]

    navigation_errors = [
        value for name, value in errors.items()
        if name not in weather_features
    ]

    weather_errors = [
        errors[name] for name in weather_features
    ]

    navigation_score = np.linalg.norm(navigation_errors)
    weather_score = np.linalg.norm(weather_errors)

    print(
        f"Window {i + 1:02d} | "
        f"Navigation: {navigation_score:.6f} | "
        f"Weather: {weather_score:.6f}"
    )





    print("\n--- SPEED ANOMALY TEST ---")

original = batch[0].clone()
perturbed = original.clone()

speed_idx = FEATURE_INDEX["speed_raw"]

# Perturbation pendant 10 observations
perturbed[25:35, speed_idx] += 5.0

comparison = engine.predict(
    torch.stack([original, perturbed])
)

for label, result in zip(
    ["Original", "Perturbed"], comparison
):

    errors = result["feature_errors"]

    navigation_score = np.linalg.norm([
        value
        for name, value in errors.items()
        if name not in weather_features
    ])

    print(f"\n{label}:")
    print("Navigation score:", navigation_score)
    print("Speed MSE:", errors["speed_raw"])