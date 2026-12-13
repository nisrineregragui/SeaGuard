import numpy as np
import torch

from seaguard.models.features import FEATURE_INDEX
from seaguard.preprocessing.window_builder import WindowBuilder

builder = WindowBuilder(
    window_size=60,
    stride=30,
    min_reliability=0.40,
)

# Simuler 120 observations espacées de 30 secondes
timestamps = np.arange(120) * 30

features = np.random.randn(120, 41).astype(np.float32)

reliability_idx = FEATURE_INDEX["reliability_score"]
features[:, reliability_idx] = 0.9

# Construire les fenêtres
windows = builder.transform(timestamps, features)

print("Number of windows:", len(windows))

assert len(windows) == 3

for i, window in enumerate(windows):

    print(f"Window {i + 1}: {window['features'].shape}")

    assert window["features"].shape == (60, 41)
    assert window["attention_mask"].shape == (60,)
    assert window["attention_mask"].all()
    assert window["features"].dtype == torch.float32

# Vérifier le chevauchement
assert torch.equal(
    windows[0]["features"][30:],
    windows[1]["features"][:30],
)

print("Overlap: OK")

# Tester le rejet des fenêtres non fiables
features[:, reliability_idx] = 0.2

assert len(builder.transform(timestamps, features)) == 0

print("Reliability filter: OK")

# Tester le rejet des valeurs manquantes
features[:, reliability_idx] = 0.9
features[:, 0] = np.nan

assert len(builder.transform(timestamps, features)) == 0

print("NaN filter: OK")

print("TEST PASSED")