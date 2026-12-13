import json
import math


class CalibratedScorer:

    def __init__(
        self,
        calibration_path="configs/feature_calibration.json",
    ):

        with open(
            calibration_path,
            "r",
            encoding="utf-8",
        ) as f:

            self.calibration = json.load(f)

        self.threshold = 1.0

    def score(self, feature_errors):

        feature_scores = {}

        for name, params in self.calibration.items():

            if name not in feature_errors:
                raise ValueError(
                    f"Missing feature error: {name}"
                )

            error = float(feature_errors[name])

            if not math.isfinite(error) or error < 0:
                raise ValueError(
                    f"Invalid error for {name}"
                )

            reference = max(
                float(params["p99"]),
                1e-8,
            )

            feature_scores[name] = error / reference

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
            "calibrated_score": final_score,
            "is_anomaly": final_score > self.threshold,
            "dominant_feature": dominant_feature,
            "feature_scores": feature_scores,
            "anomalous_features": anomalous_features,
        }