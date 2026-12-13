import numpy as np
import torch

from seaguard.models.features import FEATURE_INDEX


class WindowBuilder:

    def __init__(
        self,
        window_size=60,
        stride=30,
        min_reliability=0.40,
    ):
        self.window_size = window_size
        self.stride = stride
        self.min_reliability = min_reliability

    def transform(self, timestamps, features):

        windows = []

        reliability_idx = FEATURE_INDEX["reliability_score"]

        for start in range(
            0,
            len(features) - self.window_size + 1,
            self.stride,
        ):

            end = start + self.window_size

            window = features[start:end].copy()

            reliability = window[:, reliability_idx]

            if not np.isfinite(window).all():
                continue

            if reliability.mean() < self.min_reliability:
                continue

            windows.append({
                "start_timestamp": int(timestamps[start]),
                "end_timestamp": int(timestamps[end - 1]),
                "features": torch.from_numpy(window),
                "attention_mask": torch.ones(
                    self.window_size,
                    dtype=torch.bool,
                ),
                "reliability": torch.from_numpy(
                    reliability.copy()
                ),
            })

        return windows