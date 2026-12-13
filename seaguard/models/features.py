import hashlib

PHYSICS_FEATURES = [
    "speed_raw",
    "actual_speed_knots",
    "course_change",
    "acceleration",
    "turn_rate",
    "jerk",
    "delta_x_nm",
    "delta_y_nm",
    "course_sin",
    "course_cos",
    "log_time_diff",
    "distance_to_port_nm",
    "bearing_to_port",
    "turn_rate_speed_ratio",
]

WEATHER_FEATURES = [
    "wind_speed",
    "wind_direction",
    "temperature",
    "visibility",
    "gust_factor",
    "pressure",
    "humidity",
    "headwind_component",
    "crosswind_component",
]

CONTEXT_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "voyage_phase_anchoring",
    "voyage_phase_cruising",
    "voyage_phase_departure",
    "voyage_phase_maneuvering",
    "distance_to_coast_nm",
    "distance_to_terminal_nm",
    "harbor_basin_proximity",
    "distance_to_land_raster",
]

QUALITY_FEATURES = [
    "flag_speed_anomaly",
    "flag_frozen_position",
    "flag_position_jump",
    "flag_null_course",
    "reliability_score",
    "flag_land_ingress",
]

ALL_FEATURES = (
    PHYSICS_FEATURES
    + WEATHER_FEATURES
    + CONTEXT_FEATURES
    + QUALITY_FEATURES
)

FEATURE_INDEX = {
    name: i for i, name in enumerate(ALL_FEATURES)
}

FEATURE_SCHEMA_VERSION = "v3.0.0"

FEATURE_SCHEMA_HASH = hashlib.md5(
    ",".join(ALL_FEATURES).encode("utf-8")
).hexdigest()

assert len(ALL_FEATURES) == 41


MASKABLE_FEATURES = [
    "speed_raw",
    "course_change",
    "acceleration",
    "turn_rate",
    "jerk",
    "delta_x_nm",
    "delta_y_nm",
    "turn_rate_speed_ratio",
    "wind_speed",
    "visibility",
    "headwind_component",
]

MASKABLE_INDICES = [
    FEATURE_INDEX[name]
    for name in MASKABLE_FEATURES
]

assert len(MASKABLE_INDICES) == 11