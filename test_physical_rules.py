import numpy as np
import pandas as pd

from seaguard.inference.physical_rules import PhysicalRulesEngine


engine = PhysicalRulesEngine()


def create_normal_trajectory():

    n = 60
    speed = 12.0
    interval = 30

    latitude = 37.8
    longitude = 23.5

    distance_nm = speed * interval / 3600

    longitude_step = distance_nm / (
        60 * np.cos(np.radians(latitude))
    )

    return pd.DataFrame({
        "timestamp_sec": np.arange(n) * interval,
        "speed_raw": np.full(n, speed),
        "course_raw": np.full(n, 90.0),
        "lat_raw": np.full(n, latitude),
        "lon_raw": longitude + np.arange(n) * longitude_step,
    })


# 1. Normal trajectory

normal = create_normal_trajectory()

result = engine.detect(normal)

assert not result["physical_anomaly"].any()

print("Normal trajectory: PASSED")


# 2. Speed anomaly

modified = normal.copy()

modified.loc[25:34, "speed_raw"] += 20.0

result = engine.detect(modified)

assert result["speed_anomaly"].any()

print(
    "Speed anomaly: PASSED",
    "| Alerts:", result["speed_anomaly"].sum()
)


# 3. Course anomaly

modified = normal.copy()

modified.loc[25:34, "course_raw"] = 180.0

result = engine.detect(modified)

assert result["course_anomaly"].any()

print(
    "Course anomaly: PASSED",
    "| Alerts:", result["course_anomaly"].sum()
)


# 4. Unexpected stop

modified = normal.copy()

modified.loc[25:34, "speed_raw"] = 0.0

result = engine.detect(modified)

assert result["unexpected_stop"].any()

print(
    "Unexpected stop: PASSED",
    "| Alerts:", result["unexpected_stop"].sum()
)


# 5. GPS jump

modified = normal.copy()

latitude = modified.loc[25, "lat_raw"]

modified.loc[25, "lon_raw"] += (
    2.0 / (111.32 * np.cos(np.radians(latitude)))
)

result = engine.detect(modified)

assert result["gps_jump"].any()

print(
    "GPS jump: PASSED",
    "| Alerts:", result["gps_jump"].sum()
)


# 6. Frozen position

modified = normal.copy()

modified.loc[25:34, "lat_raw"] = normal.loc[24, "lat_raw"]

modified.loc[25:34, "lon_raw"] = normal.loc[24, "lon_raw"]

result = engine.detect(modified)

assert result["frozen_position"].any()

print(
    "Frozen position: PASSED",
    "| Alerts:", result["frozen_position"].sum()
)


print("\nALL PHYSICAL RULES TESTS PASSED")