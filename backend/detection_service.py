from functools import lru_cache

from backend.data_service import load_ais_data
from seaguard.inference.hybrid_engine import HybridDetectionEngine


@lru_cache(maxsize=1)
def load_detection_results():
    df = load_ais_data()

    engine = HybridDetectionEngine()

    observations, windows = engine.detect(df)

    return observations, windows


if __name__ == "__main__":
    observations, windows = load_detection_results()

    print("=== SeaGuard Detection Service ===")

    print("Observations:", len(observations))
    print("Vessels:", observations["vessel_id_int"].nunique())
    print("AI windows:", len(windows))

    print("\nDetection sources:")
    print(observations["detection_source"].value_counts())

    print("\nHybrid anomalies:")
    print(observations["hybrid_anomaly"].sum())