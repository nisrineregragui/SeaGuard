import json
import numpy as np

from seaguard.models.features import (
    ALL_FEATURES,
    PHYSICS_FEATURES,
    WEATHER_FEATURES,
)


class MaritimeNormalizer:

    def __init__(self, stats_path="configs/global_stats.json"):

        with open(stats_path, "r", encoding="utf-8") as f:
            self.stats = json.load(f)

        self.cohorts = self.stats["global_cohort_scales"]
        self.weather = self.stats["weather_meso_scales"]

        self.continuous_features = (
            PHYSICS_FEATURES
            + WEATHER_FEATURES
            + [
                "distance_to_coast_nm",
                "distance_to_terminal_nm",
                "harbor_basin_proximity",
                "distance_to_land_raster",
            ]
        )

    def transform(self, df, superclass_id=0):

        features = df[ALL_FEATURES].to_numpy(
            dtype=np.float32, copy=True
        )

        cohort = self.cohorts.get(
            str(int(superclass_id)),
            self.cohorts.get("0", {}),
        )

        for idx, name in enumerate(ALL_FEATURES):

            if name not in self.continuous_features:
                continue

            if name in WEATHER_FEATURES:
                params = self.weather.get(
                    name, {"center": 0.0, "scale": 1.0}
                )
            else:
                params = cohort.get(name)

                if params is None:
                    continue

            center = params["center"]
            scale = params["scale"]

            if abs(scale) <= 1e-6:
                scale = 1.0

            features[:, idx] = (
                features[:, idx] - center
            ) / scale

        return features