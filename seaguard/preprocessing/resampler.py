import numpy as np

from seaguard.models.features import FEATURE_INDEX


class TemporalResampler:

    def __init__(self, interval=30):
        self.interval = interval

    def transform(self, timestamps, features):

        timestamps = np.asarray(timestamps, dtype=np.float64)

        if len(timestamps) < 5:
            raise ValueError("At least 5 observations are required")

        if len(timestamps) != len(features):
            raise ValueError("Timestamps and features length mismatch")

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError("Timestamps must be strictly increasing")

        uniform_timestamps = np.arange(
            timestamps[0],
            timestamps[-1],
            self.interval,
        )

        indices = np.searchsorted(
            timestamps,
            uniform_timestamps,
            side="right",
        ) - 1

        indices = np.clip(indices, 0, len(timestamps) - 1)

        resampled = features[indices].astype(
            np.float32, copy=True
        )

        elapsed_time = uniform_timestamps - timestamps[indices]

        resampled[:, FEATURE_INDEX["log_time_diff"]] = np.log1p(
            np.clip(elapsed_time, 0, None)
        )

        for sin_col, cos_col in [
            ("course_sin", "course_cos"),
            ("hour_sin", "hour_cos"),
            ("day_sin", "day_cos"),
        ]:

            s_idx = FEATURE_INDEX[sin_col]
            c_idx = FEATURE_INDEX[cos_col]

            norm = np.sqrt(
                resampled[:, s_idx] ** 2
                + resampled[:, c_idx] ** 2
            ) + 1e-8

            resampled[:, s_idx] /= norm
            resampled[:, c_idx] /= norm

        return uniform_timestamps, resampled