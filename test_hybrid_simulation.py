from pathlib import Path

import pandas as pd

from seaguard.simulation.anomaly_injector import AnomalyInjector
from seaguard.simulation.feature_recalculator import FeatureRecalculator
from seaguard.inference.hybrid_engine import HybridDetectionEngine


path = (
    Path.home()
    / "Downloads/navisight-reference/data/processed"
    / "year=2019/month=12/vessel_bucket=99/shard_99.parquet"
)

df = pd.read_parquet(path)

injector = AnomalyInjector()
recalculator = FeatureRecalculator()
engine = HybridDetectionEngine()


# 1. Select a suitable historical trajectory

selected_trip = None
start_timestamp = None

baseline = None
baseline_windows = None

print("Searching for a suitable trajectory without baseline alerts...")

for (vessel_id, trip_id), group in df.groupby(
    ["vessel_id_int", "trip_id"]
):

    group = (
        group.sort_values("timestamp_sec")
        .drop_duplicates("timestamp_sec")
        .reset_index(drop=True)
    )

    if len(group) < 30:
        continue

    timestamps = group["timestamp_sec"]

    if timestamps.iloc[-1] - timestamps.iloc[0] < 1800:
        continue

    candidate_baseline = None
    candidate_windows = None

    for i in range(1, len(group)):

        start = timestamps.iloc[i]

        if start - timestamps.iloc[0] < 750:
            continue

        if timestamps.iloc[-1] - start < 600:
            continue

        segment = group[
            (timestamps >= start)
            & (timestamps < start + 300)
        ]

        if len(segment) < 5:
            continue

        if not (segment["speed_raw"] >= 5).all():
            continue

        if group.loc[i - 1, "speed_raw"] < 5:
            continue

        if start - timestamps.iloc[i - 1] > 120:
            continue

        if segment["timestamp_sec"].diff().dropna().max() > 120:
            continue

        # Run baseline detection only once per candidate trip

        if candidate_baseline is None:

            candidate_baseline, candidate_windows = (
                engine.detect(group)
            )

        candidate_segment = candidate_baseline[
            (candidate_baseline["timestamp_sec"] >= start)
            & (
                candidate_baseline["timestamp_sec"]
                < start + 300
            )
        ]

        if candidate_segment.empty:
            continue

        if len(candidate_segment) != len(segment):
            continue

        # Require complete evaluation before injection

        if not candidate_segment["ai_evaluated"].all():
            continue

        if not candidate_segment["physical_evaluated"].all():
            continue

        # Reject segments with existing alerts

        if candidate_segment["hybrid_anomaly"].any():
            continue

        selected_trip = group.copy()
        start_timestamp = start

        baseline = candidate_baseline.copy()
        baseline_windows = candidate_windows.copy()

        break

    if selected_trip is not None:
        break


if selected_trip is None:
    raise RuntimeError(
        "No suitable trajectory without baseline alerts found"
    )


print("\n--- SELECTED TRAJECTORY ---")

print("Vessel:", selected_trip["vessel_id_int"].iloc[0])
print("Trip:", selected_trip["trip_id"].iloc[0])
print("Observations:", len(selected_trip))
print("Injection timestamp:", start_timestamp)


# 2. Baseline detection

baseline_segment = baseline[
    (baseline["timestamp_sec"] >= start_timestamp)
    & (
        baseline["timestamp_sec"]
        < start_timestamp + 300
    )
]

assert not baseline_segment.empty

assert not baseline_segment["hybrid_anomaly"].any()

print("\n--- BASELINE: FULL TRIP ---")

print("AI alerts:", baseline["ai_anomaly"].sum())
print("Physical alerts:", baseline["physical_anomaly"].sum())
print("Hybrid alerts:", baseline["hybrid_anomaly"].sum())


print("\n--- BASELINE: INJECTION SEGMENT ---")

print("Observations:", len(baseline_segment))

print(
    "AI alerts:",
    baseline_segment["ai_anomaly"].sum()
)

print(
    "Physical alerts:",
    baseline_segment["physical_anomaly"].sum()
)

print(
    "Hybrid alerts:",
    baseline_segment["hybrid_anomaly"].sum()
)

print("Baseline segment validation: PASSED")


# 3. Test all five anomalies

summary = []

for anomaly_type in injector.ANOMALY_TYPES:

    print("\n" + "=" * 60)
    print("TESTING:", anomaly_type)
    print("=" * 60)

    original, modified, ground_truth = injector.inject(
        selected_trip,
        anomaly_type=anomaly_type,
        start_timestamp=start_timestamp,
        duration=300,
    )

    modified = recalculator.transform(
        original,
        modified,
    )

    # Ensure ground truth is not passed to the engine

    assert "injected_anomaly" not in modified.columns

    detected, windows = engine.detect(modified)

    keys = [
        "vessel_id_int",
        "trip_id",
        "timestamp_sec",
    ]

    # Ground truth is used only after inference

    evaluation = detected.merge(
        ground_truth,
        on=keys,
        how="inner",
    )

    evaluation = evaluation.merge(
        baseline[keys + ["hybrid_anomaly"]],
        on=keys,
        how="left",
        suffixes=("", "_baseline"),
    )

    injected_count = len(ground_truth)

    assert injected_count > 0
    assert len(evaluation) == injected_count

    assert evaluation["hybrid_anomaly_baseline"].notna().all()

    assert not evaluation["hybrid_anomaly_baseline"].any()

    ai_detected = int(
        evaluation["ai_anomaly"].sum()
    )

    physical_detected = int(
        evaluation["physical_anomaly"].sum()
    )

    hybrid_detected = int(
        evaluation["hybrid_anomaly"].sum()
    )

    correct_rule = int(
        evaluation[anomaly_type].sum()
    )

    new_alerts = int(
        (
            evaluation["hybrid_anomaly"]
            & ~evaluation["hybrid_anomaly_baseline"]
        ).sum()
    )

    detection_rate = (
        hybrid_detected / injected_count * 100
    )

    event_detected = hybrid_detected > 0

    correct_event_detected = correct_rule > 0

    summary.append({
        "anomaly": anomaly_type,
        "injected": injected_count,
        "ai_detected": ai_detected,
        "physical_detected": physical_detected,
        "correct_rule": correct_rule,
        "hybrid_detected": hybrid_detected,
        "new_alerts": new_alerts,
        "detection_rate": round(detection_rate, 2),
        "event_detected": event_detected,
        "correct_event_detected": correct_event_detected,
    })

    print("Injected observations:", injected_count)
    print("AI detected:", ai_detected)
    print("Physical detected:", physical_detected)
    print("Correct physical rule:", correct_rule)
    print("Hybrid detected:", hybrid_detected)
    print("New alerts:", new_alerts)
    print("Detection rate:", round(detection_rate, 2), "%")
    print("Event detected:", event_detected)
    print("Correct event detected:", correct_event_detected)


# 4. Final comparison

summary_df = pd.DataFrame(summary)

print("\n--- FINAL SIMULATION SUMMARY ---")

print(
    summary_df.to_string(index=False)
)


# 5. Event-level evaluation

total_events = len(summary_df)

detected_events = int(
    summary_df["event_detected"].sum()
)

correct_events = int(
    summary_df["correct_event_detected"].sum()
)

print("\n--- EVENT-LEVEL EVALUATION ---")

print("Total injected events:", total_events)

print(
    "Detected events:",
    f"{detected_events}/{total_events}"
)

print(
    "Correctly identified by physical rules:",
    f"{correct_events}/{total_events}"
)

print(
    "Event detection rate:",
    round(detected_events / total_events * 100, 2),
    "%"
)

print("\nSIMULATION COMPLETED")