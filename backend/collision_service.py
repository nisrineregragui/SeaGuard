from functools import lru_cache

from backend.simulation_service import load_simulation
from backend.replay_service import load_replay_data
from seaguard.safety.collision_detector import CollisionDetector


@lru_cache(maxsize=2)
def load_collision_results(mode):

    if mode == "simulation":
        df = load_simulation()["observations"].copy()

    elif mode == "historical":
        df = load_replay_data().copy()

    else:
        raise ValueError(f"Invalid mode: {mode}")

    df = df.sort_values("timestamp_sec")

    detector = CollisionDetector()

    start = int(df["timestamp_sec"].min())
    end = int(df["timestamp_sec"].max())

    frames = []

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

        for alert in alerts:
            pair = sorted([
                alert["vessel_a"],
                alert["vessel_b"],
            ])

            alert["pair_id"] = ":".join(pair)

        frames.append({
            "timestamp": timestamp,
            "alerts": alerts,
        })

    return {
        "mode": mode,
        "start_timestamp": start,
        "end_timestamp": end,
        "interval_seconds": 30,
        "total_evaluations": len(frames),
        "total_alerts": sum(
            len(frame["alerts"])
            for frame in frames
        ),
        "frames": frames,
    }