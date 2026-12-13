import numpy as np
import pandas as pd
import torch

from seaguard.models.features import ALL_FEATURES, FEATURE_INDEX
from seaguard.preprocessing.pipeline import MaritimePreprocessingPipeline

pipeline = MaritimePreprocessingPipeline()


def create_vessel(vessel_id, speed):

    df = pd.DataFrame(
        np.zeros((121, 41)),
        columns=ALL_FEATURES,
    )

    df["vessel_id_int"] = vessel_id
    df["trip_id"] = "trip_001"
    df["vessel_superclass_id"] = 0
    df["timestamp_sec"] = np.arange(121) * 30

    df["speed_raw"] = speed
    df["actual_speed_knots"] = speed
    df["reliability_score"] = 0.9

    df["course_cos"] = 1.0
    df["hour_cos"] = 1.0
    df["day_cos"] = 1.0

    return df


# Simuler deux navires
vessel_1 = create_vessel(563068490, 16.8)
vessel_2 = create_vessel(563068491, 8.0)

# Mélanger les observations
df = pd.concat(
    [vessel_1, vessel_2],
    ignore_index=True,
)

df = df.sample(frac=1, random_state=42)

# Exécuter le pipeline complet
windows = pipeline.transform(df)

print("Total observations:", len(df))
print("Total windows:", len(windows))

assert len(windows) == 6

speed_idx = FEATURE_INDEX["speed_raw"]

for window in windows:

    vessel_id = window["vessel_id_int"]
    features = window["features"]

    print(
        f"Vessel: {vessel_id} | "
        f"Shape: {features.shape} | "
        f"Speed: {features[:, speed_idx].mean():.4f}"
    )

    assert features.shape == (60, 41)
    assert torch.isfinite(features).all()

    expected_speed = 1.0 if vessel_id == 563068490 else 0.0

    assert torch.allclose(
        features[:, speed_idx],
        torch.full((60,), expected_speed),
        atol=1e-5,
    )

for vessel_id in [563068490, 563068491]:
    assert sum(
        w["vessel_id_int"] == vessel_id for w in windows
    ) == 3

print("Vessel isolation: OK")
print("TEST PASSED")