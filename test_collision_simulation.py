import time

from backend.simulation_service import load_simulation
from seaguard.safety.collision_detector import CollisionDetector


detector = CollisionDetector()

simulation = load_simulation()
df = simulation["observations"].copy()

df = df.sort_values("timestamp_sec")

start = int(df["timestamp_sec"].min())
end = int(df["timestamp_sec"].max())

all_alerts = []
unique_pairs = set()
evaluations = 0

print("Vessels:", df["vessel_id_int"].nunique())
print("Observations:", len(df))
print("Duration:", (end - start) / 3600, "hours")

t0 = time.perf_counter()

for timestamp in range(start, end + 1, 30):

    current = df[
        (df["timestamp_sec"] <= timestamp)
        & (df["timestamp_sec"] >= timestamp - 120)
    ]

    current = current.drop_duplicates(
        subset=["vessel_id_int"],
        keep="last",
    )

    vessels = [
        {
            "vessel_id": str(row.vessel_id_int),
            "latitude": float(row.lat_raw),
            "longitude": float(row.lon_raw),
            "speed": float(row.speed_raw),
            "course": float(row.course_raw),
            "timestamp": int(row.timestamp_sec),
        }
        for row in current.itertuples()
    ]

    alerts = detector.detect(vessels, timestamp)

    evaluations += 1

    for alert in alerts:
        all_alerts.append(alert)

        pair = tuple(sorted([
            alert["vessel_a"],
            alert["vessel_b"],
        ]))

        unique_pairs.add(pair)

elapsed = time.perf_counter() - t0

print("\n" + "=" * 50)
print("COLLISION SIMULATION RESULTS")
print("=" * 50)

print("Evaluations:", evaluations)
print("Total alert observations:", len(all_alerts))
print("Unique risky pairs:", len(unique_pairs))

for level in ["critical", "high", "warning"]:
    count = sum(
        alert["risk_level"] == level
        for alert in all_alerts
    )

    print(f"{level.upper()}: {count}")

print(f"Processing time: {elapsed:.3f} seconds")

print("\nFIRST 10 ALERTS")

for alert in all_alerts[:10]:
    print(alert)

print("\nTEST COMPLETED")