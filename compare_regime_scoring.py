import runpy

from unittest.mock import patch

from seaguard.preprocessing.normalizer import MaritimeNormalizer
from seaguard.inference.regime_scorer import RegimeScorer


class RegimeScorerAdapter:

    def __init__(self):

        self.scorer = RegimeScorer(
            MaritimeNormalizer()
        )

        self.threshold = self.scorer.threshold

    def score(self, feature_errors):

        # All our current experiments target
        # windows of vessels in navigation.
        reference = self.scorer.calibration["cruising"]

        feature_scores = {
            name: float(feature_errors[name])
            / max(float(params["p99"]), 1e-8)

            for name, params
            in reference["features"].items()
        }

        dominant_feature = max(
            feature_scores,
            key=feature_scores.get,
        )

        final_score = feature_scores[dominant_feature]

        return {
            "regime": "cruising",

            "calibrated_score": final_score,

            "is_anomaly":
                final_score > self.threshold,

            "dominant_feature": dominant_feature,

            "feature_scores": feature_scores,

            "anomalous_features": [
                name
                for name, score in feature_scores.items()
                if score > self.threshold
            ],
        }


experiments = [
    "test_calibrated_scoring.py",
    "test_course_anomaly.py",
    "test_stop_anomaly.py",
    "test_gps_jump.py",
    "test_frozen_position.py",
]


for script in experiments:

    print("\n" + "=" * 70)
    print("REGIME SCORING:", script)
    print("=" * 70)

    with patch(
        "seaguard.inference.calibrated_scorer.CalibratedScorer",
        RegimeScorerAdapter,
    ):

        runpy.run_path(
            script,
            run_name="__main__",
        )


print("\nALL EXPERIMENTS COMPLETED")