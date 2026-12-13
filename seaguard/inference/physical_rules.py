import numpy as np


class PhysicalRulesEngine:

    def __init__(self):

        # Experimental thresholds
        self.speed_jump_threshold = 10.0
        self.course_jump_threshold = 60.0

        self.cruising_speed = 5.0
        self.stop_speed = 0.5

        self.gps_speed_difference = 20.0
        self.gps_min_distance = 0.2

        self.frozen_distance = 0.005
        self.frozen_duration = 120

        self.max_time_gap = 120

    @staticmethod
    def haversine_nm(lat1, lon1, lat2, lon2):

        lat1, lon1, lat2, lon2 = np.radians(
            [lat1, lon1, lat2, lon2]
        )

        a = (
            np.sin((lat2 - lat1) / 2) ** 2
            + np.cos(lat1)
            * np.cos(lat2)
            * np.sin((lon2 - lon1) / 2) ** 2
        )

        a = np.clip(a, 0.0, 1.0)

        return 3440.065 * 2 * np.arcsin(np.sqrt(a))

    def detect(self, df):

        required = [
            "timestamp_sec",
            "speed_raw",
            "course_raw",
            "lat_raw",
            "lon_raw",
        ]

        for column in required:
            if column not in df.columns:
                raise ValueError(f"Missing column: {column}")

        data = (
            df.sort_values("timestamp_sec")
            .drop_duplicates("timestamp_sec")
            .reset_index(drop=True)
            .copy()
        )

        timestamps = data["timestamp_sec"].to_numpy(
            dtype=float
        )

        speed = data["speed_raw"].to_numpy(dtype=float)
        course = data["course_raw"].to_numpy(dtype=float)
        lat = data["lat_raw"].to_numpy(dtype=float)
        lon = data["lon_raw"].to_numpy(dtype=float)

        n = len(data)

        flags = {
            "speed_anomaly": np.zeros(n, dtype=bool),
            "course_anomaly": np.zeros(n, dtype=bool),
            "unexpected_stop": np.zeros(n, dtype=bool),
            "gps_jump": np.zeros(n, dtype=bool),
            "frozen_position": np.zeros(n, dtype=bool),
        }

        frozen_elapsed = 0.0

        for i in range(1, n):

            dt = timestamps[i] - timestamps[i - 1]

            if not np.isfinite(dt) or not (
                0 < dt <= self.max_time_gap
            ):
                frozen_elapsed = 0.0
                continue

            if not np.isfinite(
                [speed[i], speed[i - 1]]
            ).all():
                frozen_elapsed = 0.0
                continue

            # 1. Speed anomaly
            speed_change = speed[i] - speed[i - 1]

            if abs(speed_change) >= self.speed_jump_threshold:
                flags["speed_anomaly"][i] = True

            # 2. Course anomaly
            if (
                0 <= course[i] < 360
                and 0 <= course[i - 1] < 360
            ):

                course_change = abs(
                    (
                        course[i] - course[i - 1] + 180
                    ) % 360 - 180
                )

                if (
                    speed[i - 1] >= self.cruising_speed
                    and speed[i] >= self.cruising_speed
                    and course_change
                    >= self.course_jump_threshold
                ):
                    flags["course_anomaly"][i] = True

            # 3. Unexpected stop
            if (
                speed[i - 1] >= self.cruising_speed
                and speed[i] <= self.stop_speed
            ):
                flags["unexpected_stop"][i] = True

            # Validate coordinates
            if not (
                abs(lat[i]) <= 90
                and abs(lat[i - 1]) <= 90
                and abs(lon[i]) <= 180
                and abs(lon[i - 1]) <= 180
            ):
                frozen_elapsed = 0.0
                continue

            distance = self.haversine_nm(
                lat[i - 1],
                lon[i - 1],
                lat[i],
                lon[i],
            )

            gps_speed = distance * 3600.0 / dt

            # 4. GPS jump
            reported_speed = max(
                speed[i],
                speed[i - 1],
            )

            if (
                distance >= self.gps_min_distance
                and gps_speed - reported_speed
                >= self.gps_speed_difference
            ):
                flags["gps_jump"][i] = True

            # 5. Frozen position
            if (
                speed[i] >= self.cruising_speed
                and speed[i - 1] >= self.cruising_speed
                and distance <= self.frozen_distance
            ):

                frozen_elapsed += dt

                if frozen_elapsed >= self.frozen_duration:
                    flags["frozen_position"][i] = True

            else:
                frozen_elapsed = 0.0

        # Add detection results
        for name, values in flags.items():
            data[name] = values

        data["physical_anomaly"] = np.logical_or.reduce(
            list(flags.values())
        )

        data["anomaly_types"] = [
            [
                name
                for name, values in flags.items()
                if values[i]
            ]
            for i in range(n)
        ]

        return data