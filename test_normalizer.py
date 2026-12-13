import numpy as np
import pandas as pd

from seaguard.models.features import ALL_FEATURES, FEATURE_INDEX
from seaguard.preprocessing.normalizer import MaritimeNormalizer

normalizer = MaritimeNormalizer()

# Simuler 60 observations contenant les 41 features
df = pd.DataFrame(
    np.zeros((60, 41)),
    columns=ALL_FEATURES,
)

df["speed_raw"] = 16.8
df["wind_speed"] = 7.5
df["temperature"] = 301.15
df["reliability_score"] = 0.9

# Normalisation
features = normalizer.transform(df, superclass_id=0)

print("Shape:", features.shape)
print("Dtype:", features.dtype)

# Vérifier les valeurs normalisées
expected = {
    "speed_raw": 1.0,
    "wind_speed": 1.0,
    "temperature": 1.0,
    "reliability_score": 0.9,
}

for name, target in expected.items():
    value = features[0, FEATURE_INDEX[name]]
    print(f"{name}: {value:.4f}")
    assert np.isclose(value, target, atol=1e-5)

assert features.shape == (60, 41)
assert features.dtype == np.float32
assert np.isfinite(features).all()

print("TEST PASSED")