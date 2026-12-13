import numpy as np

from seaguard.models.features import FEATURE_INDEX
from seaguard.preprocessing.resampler import TemporalResampler

resampler = TemporalResampler(interval=30)

# Simuler des observations AIS irrégulières
timestamps = np.array([0, 45, 90, 150, 210, 300])

features = np.zeros((6, 41), dtype=np.float32)

features[:, FEATURE_INDEX["speed_raw"]] = [
    10, 12, 14, 16, 18, 20
]

# Rééchantillonnage
uniform_ts, resampled = resampler.transform(
    timestamps, features
)

speeds = resampled[:, FEATURE_INDEX["speed_raw"]]
log_times = resampled[:, FEATURE_INDEX["log_time_diff"]]

print("Timestamps:", uniform_ts)
print("Shape:", resampled.shape)
print("Speeds:", speeds)
print("Log time diffs:", np.round(log_times, 4))

# Vérifications
assert resampled.shape == (10, 41)
assert np.all(np.diff(uniform_ts) == 30)

# Vérifier le comportement causal LOCF
assert np.allclose(
    speeds,
    [10, 10, 12, 14, 14, 16, 16, 18, 18, 18]
)

assert np.isclose(log_times[1], np.log1p(30))
assert np.isfinite(resampled).all()

print("TEST PASSED")
