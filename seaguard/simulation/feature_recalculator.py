import numpy as np


class FeatureRecalculator:

    def transform(self, original, modified):

        data = modified.copy().reset_index(drop=True)
        original = original.reset_index(drop=True)

        if len(original) != len(data):
            raise ValueError("Observation count mismatch")

        if not original["timestamp_sec"].equals(
            data["timestamp_sec"]
        ):
            raise ValueError("Timestamp mismatch")

        timestamps = data["timestamp_sec"].to_numpy(dtype=float)

        speed = data["speed_raw"].to_numpy(dtype=float)
        course = data["course_raw"].to_numpy(dtype=float)

        lat = data["lat_raw"].to_numpy(dtype=float)
        lon = data["lon_raw"].to_numpy(dtype=float)

        dt = np.diff(timestamps, prepend=timestamps[0])

        valid = (dt > 0) & (dt <= 900)

        safe_dt = np.where(valid, dt, 1.0)

        # Identify modified source measurements

        speed_changed = (
            speed != original["speed_raw"].to_numpy()
        )

        course_changed = (
            course != original["course_raw"].to_numpy()
        )

        position_changed = (
            (lat != original["lat_raw"].to_numpy())
            | (lon != original["lon_raw"].to_numpy())
        )

        def include_next(mask):

            result = mask.copy()

            result[1:] |= mask[:-1]

            return result

        # 1. Speed and acceleration

        acceleration = (
            np.diff(speed, prepend=speed[0]) / safe_dt
        )

        acceleration[~valid] = 0.0

        acceleration_mask = include_next(speed_changed)

        data.loc[acceleration_mask, "acceleration"] = (
            acceleration[acceleration_mask]
        )

        # 2. Jerk

        updated_acceleration = data[
            "acceleration"
        ].to_numpy(dtype=float)

        jerk = np.diff(
            updated_acceleration,
            prepend=updated_acceleration[0],
        ) / safe_dt

        jerk[~valid] = 0.0

        jerk_mask = include_next(acceleration_mask)

        data.loc[jerk_mask, "jerk"] = jerk[jerk_mask]

        # 3. Course change

        course_change = (
            np.diff(course, prepend=course[0]) + 180
        ) % 360 - 180

        course_mask = include_next(course_changed)

        data.loc[course_mask, "course_change"] = (
            course_change[course_mask]
        )

        data.loc[course_changed, "course_sin"] = (
            np.sin(np.radians(course[course_changed]))
        )

        data.loc[course_changed, "course_cos"] = (
            np.cos(np.radians(course[course_changed]))
        )

        # 4. Turn rate

        turn_rate = course_change / safe_dt

        turn_rate[~valid] = 0.0

        data.loc[course_mask, "turn_rate"] = (
            turn_rate[course_mask]
        )

        # 5. Turn rate / speed ratio

        updated_turn_rate = data[
            "turn_rate"
        ].to_numpy(dtype=float)

        ratio = np.where(
            speed >= 0.5,
            updated_turn_rate / np.maximum(speed + 1e-4, 1e-4),
            0.0,
        )

        ratio = np.clip(ratio, -50.0, 50.0)

        ratio_mask = speed_changed | course_mask

        data.loc[ratio_mask, "turn_rate_speed_ratio"] = (
            ratio[ratio_mask]
        )

        # 6. GPS displacement

        delta_lon = np.diff(lon, prepend=lon[0])
        delta_lon = (delta_lon + 180) % 360 - 180

        delta_lat = np.diff(lat, prepend=lat[0])

        delta_x = (
            delta_lon
            * np.cos(np.radians(lat))
            * 60.0
        )

        delta_y = delta_lat * 60.0

        delta_x[~valid] = 0.0
        delta_y[~valid] = 0.0

        position_mask = include_next(position_changed)

        data.loc[position_mask, "delta_x_nm"] = (
            delta_x[position_mask]
        )

        data.loc[position_mask, "delta_y_nm"] = (
            delta_y[position_mask]
        )

        # 7. Actual GPS speed

        distance = np.sqrt(
            delta_x ** 2 + delta_y ** 2
        )

        actual_speed = distance * 3600.0 / safe_dt

        actual_speed[~valid] = 0.0

        data.loc[position_mask, "actual_speed_knots"] = (
            actual_speed[position_mask]
        )

        return data