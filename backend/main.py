from backend.stream import router as stream_router
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.data_service import load_ais_data
from backend.detection_service import load_detection_results
from backend.replay_service import (
    load_replay_data,
    REPLAY_START,
    REPLAY_END
)
from backend.replay_detection_service import load_replay_detection
from backend.simulation_service import load_simulation

from backend.collision_service import load_collision_results

app = FastAPI(
    title="SeaGuard API",
    description="Intelligent Maritime Surveillance Platform",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


@app.get("/")
def root():
    return {
        "application": "SeaGuard",
        "status": "online"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "mode": "historical_replay"
    }

@app.get("/api/vessels")
def get_vessels():
    df = load_ais_data()

    latest_positions = (
        df.sort_values("timestamp_sec")
        .groupby("vessel_id_int")
        .tail(1)
    )

    vessels = []

    for _, row in latest_positions.iterrows():
        vessels.append({
            "vessel_id": str(int(row["vessel_id_int"])),
            "trip_id": str(row["trip_id"]),
            "timestamp": int(row["timestamp_sec"]),
            "latitude": float(row["lat_raw"]),
            "longitude": float(row["lon_raw"]),
            "speed": float(row["speed_raw"]),
            "course": float(row["course_raw"])
        })

    return {
        "total": len(vessels),
        "vessels": vessels
    }

@app.get("/api/trajectories")
def get_trajectories():
    observations, _ = load_detection_results()

    trajectories = []

    for (vessel_id, trip_id), group in observations.groupby(
        ["vessel_id_int", "trip_id"]
    ):
        group = group.sort_values("timestamp_sec")

        points = []

        for _, row in group.iterrows():
            points.append({
                "timestamp": int(row["timestamp_sec"]),
                "latitude": float(row["lat_raw"]),
                "longitude": float(row["lon_raw"]),
                "speed": float(row["speed_raw"]),
                "course": float(row["course_raw"]),
                "is_anomaly": bool(row["hybrid_anomaly"]),
                "detection_source": str(row["detection_source"]),
                "color": [int(c) for c in row["color"]]
            })

        trajectories.append({
            "vessel_id": str(int(vessel_id)),
            "trip_id": str(trip_id),
            "points": points
        })

    return {
        "total_trajectories": len(trajectories),
        "total_observations": len(observations),
        "trajectories": trajectories
    }

@app.get("/api/replay")
def get_replay():
    df = load_replay_data()

    trajectories = []

    for (vessel_id, trip_id), group in df.groupby(
        ["vessel_id_int", "trip_id"]
    ):
        group = group.sort_values("timestamp_sec")

        points = []

        for _, row in group.iterrows():
            points.append({
                "timestamp": int(row["timestamp_sec"]),
                "latitude": float(row["lat_raw"]),
                "longitude": float(row["lon_raw"]),
                "speed": float(row["speed_raw"]),
                "course": float(row["course_raw"])
            })

        trajectories.append({
            "vessel_id": str(int(vessel_id)),
            "trip_id": str(trip_id),
            "points": points
        })

    return {
        "mode": "historical_replay",
        "start_timestamp": REPLAY_START,
        "end_timestamp": REPLAY_END,
        "duration_seconds": REPLAY_END - REPLAY_START,
        "total_vessels": int(df["vessel_id_int"].nunique()),
        "total_observations": len(df),
        "total_trajectories": len(trajectories),
        "trajectories": trajectories
    }


@app.get("/api/replay/detections")
def get_replay_detections():

    observations, windows = load_replay_detection()

    physical_results = []

    for _, row in observations.iterrows():

        physical_results.append({
            "vessel_id": str(int(row["vessel_id_int"])),
            "trip_id": str(row["trip_id"]),
            "timestamp": int(row["timestamp_sec"]),
            "physical_anomaly": bool(row["physical_anomaly"]),
            "physical_evaluated": bool(row["physical_evaluated"]),
            "anomaly_types": row["anomaly_types"]
        })

    ai_windows = []

    for _, row in windows.iterrows():

        ai_windows.append({
            "vessel_id": str(int(row["vessel_id_int"])),
            "trip_id": str(row["trip_id"]),
            "start_timestamp": int(row["start_timestamp"]),
            "end_timestamp": int(row["end_timestamp"]),
            "available_at": int(row["end_timestamp"]),
            "ai_score": float(row["ai_score"]),
            "ai_anomaly": bool(row["ai_anomaly"]),
            "dominant_feature": str(row["dominant_feature"]),
            "regime": str(row["regime"]),
            "feature_scores": {
                name: float(score)
                for name, score in row["feature_scores"].items()
            },
            "anomalous_features": row["anomalous_features"]
        })

    return {
        "total_observations": len(observations),
        "total_windows": len(windows),
        "physical_results": physical_results,
        "ai_windows": ai_windows
    }

@app.get("/api/simulation")
def get_simulation():

    simulation = load_simulation()

    observations = simulation["observations"]

    trajectories = []

    for (vessel_id, trip_id), group in observations.groupby(
        ["vessel_id_int", "trip_id"]
    ):

        group = group.sort_values("timestamp_sec")

        points = []

        for _, row in group.iterrows():

            points.append({
                "timestamp": int(row["timestamp_sec"]),
                "latitude": float(row["lat_raw"]),
                "longitude": float(row["lon_raw"]),
                "speed": float(row["speed_raw"]),
                "course": float(row["course_raw"]),
            })

        trajectories.append({
            "vessel_id": str(vessel_id),
            "trip_id": str(trip_id),
            "vessel_type": str(group["vessel_type"].iloc[0]),
            "points": points,
        })

    start_timestamp = int(
        observations["timestamp_sec"].min()
    )

    end_timestamp = int(
        observations["timestamp_sec"].max()
    )

    return {
        "mode": "ais_simulation",
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
        "duration_seconds": end_timestamp - start_timestamp,
        "total_vessels": int(
            observations["vessel_id_int"].nunique()
        ),
        "total_observations": len(observations),
        "total_trajectories": len(trajectories),
        "trajectories": trajectories,
    }

@app.get("/api/simulation/detections")
def get_simulation_detections():

    simulation = load_simulation()

    observations = simulation["observations"]
    windows = simulation["windows"]

    physical_results = []

    for _, row in observations.iterrows():

        physical_results.append({
            "vessel_id": str(row["vessel_id_int"]),
            "trip_id": str(row["trip_id"]),
            "timestamp": int(row["timestamp_sec"]),
            "physical_anomaly": bool(
                row["physical_anomaly"]
            ),
            "physical_evaluated": bool(
                row["physical_evaluated"]
            ),
            "anomaly_types": list(
                row["anomaly_types"]
            ),
        })

    ai_windows = []

    for _, row in windows.iterrows():

        ai_windows.append({
            "vessel_id": str(row["vessel_id_int"]),
            "trip_id": str(row["trip_id"]),
            "start_timestamp": int(
                row["start_timestamp"]
            ),
            "end_timestamp": int(
                row["end_timestamp"]
            ),
            "available_at": int(
                row["end_timestamp"]
            ),
            "ai_score": float(row["ai_score"]),
            "ai_anomaly": bool(row["ai_anomaly"]),
            "dominant_feature": str(
                row["dominant_feature"]
            ),
            "regime": str(row["regime"]),
            "feature_scores": {
                name: float(score)
                for name, score in row["feature_scores"].items()
            },
            "anomalous_features": list(
                row["anomalous_features"]
            ),
        })

    return {
        "mode": "ais_simulation",
        "total_observations": len(observations),
        "total_windows": len(windows),
        "physical_results": physical_results,
        "ai_windows": ai_windows,
    }

@app.get("/api/simulation/collisions")
def get_simulation_collisions():
    return load_collision_results("simulation")


@app.get("/api/replay/collisions")
def get_replay_collisions():
    return load_collision_results("historical")


app.include_router(stream_router)

dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if dist.is_dir():
    app.mount("/dashboard", StaticFiles(directory=dist, html=True), name="dashboard")

