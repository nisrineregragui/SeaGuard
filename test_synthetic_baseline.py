import time

from seaguard.simulation.traffic_generator import TrafficGenerator
from seaguard.simulation.feature_builder import FeatureBuilder
from seaguard.inference.hybrid_engine import HybridDetectionEngine

from backend.replay_service import REPLAY_PATH


# 1. Generate synthetic AIS traffic
print("=== GENERATING SYNTHETIC TRAFFIC ===")

generator = TrafficGenerator(seed=123)
builder = FeatureBuilder()

df = generator.generate()

# 2. Build all 41 features
print("\n=== BUILDING MODEL FEATURES ===")

df = builder.build_kinematics(df)
df = builder.build_weather(df, REPLAY_PATH)
df = builder.build_geography(df)
df = builder.build_context(df)
df = builder.build_quality(df)

print("Vessels:", df["vessel_id_int"].nunique())
print("Observations:", len(df))

# 3. Run hybrid detection
print("\n=== RUNNING HYBRID DETECTION ===")

engine = HybridDetectionEngine()

start = time.perf_counter()

observations, windows = engine.detect(df)

elapsed = time.perf_counter() - start

# 4. Global results
print("\n=== DETECTION RESULTS ===")

print("Observations:", len(observations))
print("AI windows:", len(windows))

print("AI evaluated:", observations["ai_evaluated"].sum())
print("Physical evaluated:", observations["physical_evaluated"].sum())

print("AI alerts:", observations["ai_anomaly"].sum())
print("Physical alerts:", observations["physical_anomaly"].sum())
print("Hybrid alerts:", observations["hybrid_anomaly"].sum())

evaluated = observations.loc[observations["ai_evaluated"]]

print(
    "AI alert rate:",
    round(evaluated["ai_anomaly"].mean() * 100, 2),
    "%"
)

print("\n=== DETECTION SOURCES ===")

print(observations["detection_source"].value_counts())

# 5. AI score statistics
print("\n=== AI WINDOW SCORES ===")

print(
    windows["ai_score"].describe(
        percentiles=[0.5, 0.90, 0.95, 0.99]
    )
)

# 6. Results per vessel category
metadata = df[
    ["vessel_id_int", "vessel_type"]
].drop_duplicates()

results = observations.merge(
    metadata,
    on="vessel_id_int",
    how="left",
    suffixes=("", "_metadata")
)

print("\n=== RESULTS BY VESSEL TYPE ===")

summary = results.groupby("vessel_type").agg(
    vessels=("vessel_id_int", "nunique"),
    observations=("timestamp_sec", "count"),
    ai_evaluated=("ai_evaluated", "sum"),
    ai_alerts=("ai_anomaly", "sum"),
    physical_alerts=("physical_anomaly", "sum"),
    hybrid_alerts=("hybrid_anomaly", "sum"),
)

print(summary.to_string())

# 7. Dominant features in anomalous windows
print("\n=== DOMINANT ANOMALOUS FEATURES ===")

print(
    windows.loc[
        windows["ai_anomaly"],
        "dominant_feature"
    ].value_counts()
)

# 8. Performance
print("\n=== PERFORMANCE ===")

print("Inference time:", round(elapsed, 2), "seconds")

print(
    "Observations per second:",
    round(len(observations) / elapsed, 2)
)

print("\nSYNTHETIC BASELINE TEST COMPLETED")