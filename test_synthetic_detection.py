import time
import pandas as pd

from seaguard.simulation.scenario_builder import ScenarioBuilder
from seaguard.inference.hybrid_engine import HybridDetectionEngine
from backend.replay_service import REPLAY_PATH


# 1. Build scenario
builder = ScenarioBuilder(
    reference_path=REPLAY_PATH,
    seed=42
)

scenario = builder.build()

original = scenario["original"]
modified = scenario["modified"]
ground_truth = scenario["ground_truth"]

# 2. Initialize detection engine
engine = HybridDetectionEngine()

# 3. Detect before injection
print("\n=== BASELINE DETECTION ===")

baseline_obs, baseline_windows = engine.detect(
    original
)

# 4. Detect after injection
print("\n=== INJECTED SCENARIO DETECTION ===")

start = time.perf_counter()

detected_obs, detected_windows = engine.detect(
    modified
)

elapsed = time.perf_counter() - start

# 5. Compare predictions with ground truth
# Ground truth is used only after inference

keys = [
    "vessel_id_int",
    "trip_id",
    "timestamp_sec",
]

comparison = detected_obs.merge(
    ground_truth,
    on=keys,
    how="inner"
)

baseline = baseline_obs[
    keys + ["hybrid_anomaly"]
].rename(columns={
    "hybrid_anomaly": "baseline_anomaly"
})

comparison = comparison.merge(
    baseline,
    on=keys,
    how="left"
)

comparison["new_alert"] = (
    comparison["hybrid_anomaly"]
    & ~comparison["baseline_anomaly"]
)

# 6. Evaluate each anomaly
results = []

for anomaly_type, group in comparison.groupby(
    "injected_anomaly"
):

    correct_rule = group["anomaly_types"].apply(
        lambda types: anomaly_type in types
    )

    results.append({
        "anomaly": anomaly_type,
        "injected": len(group),
        "ai_detected": int(
            group["ai_anomaly"].sum()
        ),
        "physical_detected": int(
            group["physical_anomaly"].sum()
        ),
        "correct_rule": int(
            correct_rule.sum()
        ),
        "hybrid_detected": int(
            group["hybrid_anomaly"].sum()
        ),
        "new_alerts": int(
            group["new_alert"].sum()
        ),
        "event_detected": bool(
            group["hybrid_anomaly"].any()
        ),
        "correct_event_detected": bool(
            correct_rule.any()
        ),
    })

summary = pd.DataFrame(results)

print("\n=== ANOMALY DETECTION RESULTS ===")

print(summary.to_string(index=False))

# 7. Evaluate the 25 vessels without injection
injected_vessels = ground_truth[
    "vessel_id_int"
].unique()

normal_vessels = detected_obs[
    ~detected_obs["vessel_id_int"].isin(
        injected_vessels
    )
]

print("\n=== NON-INJECTED VESSELS ===")

print(
    "Vessels:",
    normal_vessels["vessel_id_int"].nunique()
)

print("Observations:", len(normal_vessels))

print(
    "AI alerts:",
    normal_vessels["ai_anomaly"].sum()
)

print(
    "Physical alerts:",
    normal_vessels["physical_anomaly"].sum()
)

print(
    "Hybrid alert rate:",
    round(
        normal_vessels["hybrid_anomaly"].mean() * 100,
        2
    ),
    "%"
)

# 8. Global evaluation
print("\n=== GLOBAL RESULTS ===")

print(
    "Events detected:",
    summary["event_detected"].sum(),
    "/ 5"
)

print(
    "Events correctly identified by rules:",
    summary["correct_event_detected"].sum(),
    "/ 5"
)

print(
    "Injected observations detected:",
    comparison["hybrid_anomaly"].sum(),
    "/",
    len(ground_truth)
)

print(
    "Baseline alerts:",
    baseline_obs["hybrid_anomaly"].sum()
)

print(
    "Alerts after injection:",
    detected_obs["hybrid_anomaly"].sum()
)

print(
    "Inference time:",
    round(elapsed, 2),
    "seconds"
)

print("\nSYNTHETIC DETECTION TEST COMPLETED")