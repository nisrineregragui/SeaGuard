import json
import math
import numpy as np

from seaguard.models.features import FEATURE_INDEX


class RegimeScorer:

    def __init__(
        self,
        normalizer,
        calibration_path="configs/regime_calibration.json",
    ):

        self.normalizer = normalizer

        with open(
            calibration_path,
            "r",
            encoding="utf-8",
        ) as f:

            self.calibration = json.load(f)

        self.threshold = 1.0

    def get_regime(self, window):

        cohort = self.normalizer.cohorts.get(
            str(window["superclass_id"]),
            self.normalizer.cohorts["0"],
        )

        params = cohort["speed_raw"]

        scale = params["scale"]

        if abs(scale) <= 1e-6:
            scale = 1.0

        speed = (
            window["features"][:, FEATURE_INDEX["speed_raw"]]
            * scale
            + params["center"]
        ).cpu().numpy()

        median_speed = float(np.median(speed))

        if median_speed < 0.5:
            return "stationary"

        if median_speed < 5.0:
            return "maneuvering"

        return "cruising"

    def score(self, feature_errors, window):

        regime = self.get_regime(window)

        if regime not in self.calibration:
            raise ValueError(
                f"Missing calibration for {regime}"
            )

        reference = self.calibration[regime]

        feature_scores = {}

        for name, params in reference["features"].items():

            error = float(feature_errors[name])

            if not math.isfinite(error) or error < 0:
                raise ValueError(
                    f"Invalid error for {name}"
                )

            p99 = max(float(params["p99"]), 1e-8)

            feature_scores[name] = error / p99

        feature_scores = dict(
            sorted(
                feature_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )
        )

        dominant_feature = max(
            feature_scores,
            key=feature_scores.get,
        )

        final_score = feature_scores[dominant_feature]

        anomalous_features = [
            name
            for name, score in feature_scores.items()
            if score > self.threshold
        ]

        return {
            "regime": regime,
            "calibrated_score": final_score,
            "is_anomaly": final_score > self.threshold,
            "dominant_feature": dominant_feature,
            "feature_scores": feature_scores,
            "anomalous_features": anomalous_features,
            "calibration_windows": reference["window_count"],
            "calibration_vessels": reference["vessel_count"],
        }