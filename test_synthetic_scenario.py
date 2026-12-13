from seaguard.simulation.scenario_builder import ScenarioBuilder
from seaguard.models.features import ALL_FEATURES
from backend.replay_service import REPLAY_PATH

import numpy as np


builder = ScenarioBuilder(
    reference_path=REPLAY_PATH,
    seed=42
)

scenario = builder.build()

original = scenario["original"]
modified = scenario["modified"]
ground_truth = scenario["ground_truth"]
events = scenario["events"]


print("\n=== SCENARIO SUMMARY ===")

print("Total vessels:", original["vessel_id_int"].nunique())
print("Original observations:", len(original))
print("Modified observations:", len(modified))

print(
    "Injected vessels:",
    ground_truth["vessel_id_int"].nunique()
)

print(
    "Normal vessels:",
    original["vessel_id_int"].nunique()
    - ground_truth["vessel_id_int"].nunique()
)

print("\n=== INJECTED EVENTS ===")

print(events.to_string(index=False))

print("\n=== GROUND TRUTH ===")

print(ground_truth["injected_anomaly"].value_counts())

print("\n=== FEATURE VALIDATION ===")

missing = [
    feature for feature in ALL_FEATURES
    if feature not in modified.columns
]

print("Missing features:", missing)

assert not missing

assert np.isfinite(
    modified[ALL_FEATURES].to_numpy()
).all()

assert np.isfinite(
    original[ALL_FEATURES].to_numpy()
).all()

assert "injected_anomaly" not in modified.columns

assert len(original) == len(modified) == 14430

assert original["vessel_id_int"].nunique() == 30

assert ground_truth["vessel_id_int"].nunique() == 5

assert ground_truth["injected_anomaly"].nunique() == 5

assert len(ground_truth) == 41

print("All 41 features available and finite.")
print("Ground truth isolated from model inputs.")

print("\nSYNTHETIC SCENARIO TEST PASSED")