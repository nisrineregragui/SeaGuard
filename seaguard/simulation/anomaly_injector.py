import numpy as np


class AnomalyInjector:

    ANOMALY_TYPES = [
        "speed_anomaly",
        "course_anomaly",
        "unexpected_stop",
        "gps_jump",
        "frozen_position",
    ]

    def inject(
        self,
        df,
        anomaly_type,
        start_timestamp,
        duration=300,
    ):

        if anomaly_type not in self.ANOMALY_TYPES:
            raise ValueError(
                f"Unknown anomaly: {anomaly_type}"
            )

        if duration <= 0:
            raise ValueError("Duration must be positive")

        if (
            df["vessel_id_int"].nunique() != 1
            or df["trip_id"].nunique() != 1
        ):
            raise ValueError(
                "Expected a single vessel and trip"
            )

        data = (
            df.sort_values("timestamp_sec")
            .drop_duplicates("timestamp_sec")
            .reset_index(drop=True)
            .copy()
        )

        original = data.copy()

        end_timestamp = start_timestamp + duration

        mask = (
            (data["timestamp_sec"] >= start_timestamp)
            & (data["timestamp_sec"] < end_timestamp)
        )

        indices = np.flatnonzero(mask.to_numpy())

        if len(indices) == 0:
            raise ValueError(
                "No observations in injection interval"
            )

        first = indices[0]

        if first == 0:
            raise ValueError(
                "Injection requires a previous observation"
            )

        affected = indices.copy()

        # 1. Speed anomaly

        if anomaly_type == "speed_anomaly":

            data.loc[indices, "speed_raw"] += 20.0

        # 2. Course anomaly

        elif anomaly_type == "course_anomaly":

            data.loc[indices, "course_raw"] = (
                data.loc[indices, "course_raw"] + 90.0
            ) % 360

        # 3. Unexpected stop

        elif anomaly_type == "unexpected_stop":

            data.loc[indices, "speed_raw"] = 0.0

        # 4. GPS jump

        elif anomaly_type == "gps_jump":

            latitude = data.loc[first, "lat_raw"]

            longitude_offset = 2.0 / (
                111.32 * np.cos(np.radians(latitude))
            )

            data.loc[first, "lon_raw"] += longitude_offset

            affected = np.array([first])

        # 5. Frozen position

        elif anomaly_type == "frozen_position":

            if len(indices) < 2:
                raise ValueError(
                    "Frozen position requires multiple observations"
                )

            data.loc[indices, "lat_raw"] = (
                data.loc[first - 1, "lat_raw"]
            )

            data.loc[indices, "lon_raw"] = (
                data.loc[first - 1, "lon_raw"]
            )

        # Ground truth stored separately

        ground_truth = data.loc[
            affected,
            [
                "vessel_id_int",
                "trip_id",
                "timestamp_sec",
            ],
        ].copy()

        ground_truth["injected_anomaly"] = anomaly_type

        return original, data, ground_truth