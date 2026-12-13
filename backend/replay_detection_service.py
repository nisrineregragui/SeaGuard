from functools import lru_cache

import pandas as pd

from backend.replay_service import (
    REPLAY_PATH,
    REPLAY_START,
    REPLAY_END,
    load_replay_data,
)

from seaguard.inference.hybrid_engine import (
    HybridDetectionEngine,
)


@lru_cache(maxsize=1)
def load_replay_detection():

    replay = load_replay_data()

    # Load original AIS dataset
    df = pd.read_parquet(REPLAY_PATH)

    # Retrieve complete trips for replay vessels
    trip_keys = replay[
        ["vessel_id_int", "trip_id"]
    ].drop_duplicates()

    context = df.merge(
        trip_keys,
        on=["vessel_id_int", "trip_id"],
        how="inner",
    )

    # Initialize hybrid detection engine
    engine = HybridDetectionEngine()

    observations, windows = engine.detect(context)

    # Keep observations inside replay period
    observations = observations[
        (observations["timestamp_sec"] >= REPLAY_START)
        & (observations["timestamp_sec"] < REPLAY_END)
    ].copy()

    # Keep AI windows overlapping replay period
    windows = windows[
        (windows["end_timestamp"] >= REPLAY_START)
        & (windows["start_timestamp"] < REPLAY_END)
    ].copy()

    return (
        observations.reset_index(drop=True),
        windows.reset_index(drop=True),
    )


if __name__ == "__main__":

    observations, windows = load_replay_detection()

    print("=== SEAGUARD REPLAY DETECTION ===")

    print("Observations:", len(observations))
    print("Vessels:", observations["vessel_id_int"].nunique())
    print("AI windows:", len(windows))

    print("\n--- DETECTION SOURCES ---")
    print(observations["detection_source"].value_counts())

    print("\n--- ANOMALY COUNTS ---")
    print("AI:", observations["ai_anomaly"].sum())
    print("Physical:", observations["physical_anomaly"].sum())
    print("Hybrid:", observations["hybrid_anomaly"].sum())

    print("\n--- PHYSICAL ANOMALY TYPES ---")

    for anomaly in [
        "speed_anomaly",
        "course_anomaly",
        "unexpected_stop",
        "gps_jump",
        "frozen_position",
    ]:
        print(f"{anomaly}: {observations[anomaly].sum()}")

    print("\n--- AI DOMINANT FEATURES ---")

    print(
        observations.loc[
            observations["ai_anomaly"],
            "dominant_feature",
        ].value_counts()
    )

    print("\nREPLAY DETECTION READY")