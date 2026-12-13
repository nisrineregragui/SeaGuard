import numpy as np
import pandas as pd
import torch

from seaguard.preprocessing.pipeline import (
    MaritimePreprocessingPipeline,
)

from seaguard.inference.transformer_engine import (
    TransformerInferenceEngine,
)

from seaguard.inference.regime_scorer import RegimeScorer
from seaguard.inference.physical_rules import PhysicalRulesEngine


class HybridDetectionEngine:

    def __init__(self):

        self.pipeline = MaritimePreprocessingPipeline()

        self.transformer = TransformerInferenceEngine()

        self.scorer = RegimeScorer(
            self.pipeline.normalizer
        )

        self.physical_rules = PhysicalRulesEngine()

        self.batch_size = 64

    def detect(self, df):

        if df.empty:
            return pd.DataFrame(), pd.DataFrame()

        # 1. Physical detection on raw AIS observations

        physical_results = []

        for (vessel_id, trip_id), group in df.groupby(
            ["vessel_id_int", "trip_id"]
        ):

            detected = self.physical_rules.detect(group)

            gaps = detected["timestamp_sec"].diff()

            detected["physical_evaluated"] = (
                (gaps > 0)
                & (gaps <= self.physical_rules.max_time_gap)
            )

            physical_results.append(detected)

        if not physical_results:
            return pd.DataFrame(), pd.DataFrame()

        observations = pd.concat(
            physical_results,
            ignore_index=True,
        )

        observations["ai_score"] = np.nan
        observations["ai_anomaly"] = False
        observations["ai_evaluated"] = False

        observations["dominant_feature"] = None
        observations["regime"] = None

        # 2. AI preprocessing

        windows = self.pipeline.transform(df)

        window_results = []

        # 3. Transformer inference

        for offset in range(
            0, len(windows), self.batch_size
        ):

            chunk = windows[
                offset:offset + self.batch_size
            ]

            batch = torch.stack([
                window["features"]
                for window in chunk
            ])

            predictions = self.transformer.predict(batch)

            for window, prediction in zip(
                chunk, predictions
            ):

                scored = self.scorer.score(
                    prediction["feature_errors"],
                    window,
                )

                score = scored["calibrated_score"]

                mask = (
                    (
                        observations["vessel_id_int"]
                        == window["vessel_id_int"]
                    )
                    & (
                        observations["trip_id"].astype(str)
                        == str(window["trip_id"])
                    )
                    & (
                        observations["timestamp_sec"]
                        >= window["start_timestamp"]
                    )
                    & (
                        observations["timestamp_sec"]
                        <= window["end_timestamp"]
                    )
                )

                # Keep the maximum score for overlapping windows

                update_mask = mask & (
                    observations["ai_score"].isna()
                    | (observations["ai_score"] < score)
                )

                observations.loc[
                    update_mask, "ai_score"
                ] = score

                observations.loc[
                    update_mask, "dominant_feature"
                ] = scored["dominant_feature"]

                observations.loc[
                    update_mask, "regime"
                ] = scored["regime"]

                observations.loc[
                    mask, "ai_evaluated"
                ] = True

                if scored["is_anomaly"]:

                    observations.loc[
                        mask, "ai_anomaly"
                    ] = True

                window_results.append({
                    "vessel_id_int": window["vessel_id_int"],
                    "trip_id": window["trip_id"],
                    "start_timestamp": window["start_timestamp"],
                    "end_timestamp": window["end_timestamp"],
                    "regime": scored["regime"],
                    "ai_score": score,
                    "ai_anomaly": scored["is_anomaly"],
                    "dominant_feature": scored["dominant_feature"],
                    "feature_scores": scored["feature_scores"],
                    "anomalous_features": scored["anomalous_features"],
                })

        # 4. Hybrid fusion

        observations["hybrid_anomaly"] = (
            observations["ai_anomaly"]
            | observations["physical_anomaly"]
        )

        observations["detection_source"] = np.select(
            [
                observations["ai_anomaly"]
                & observations["physical_anomaly"],

                observations["physical_anomaly"],

                observations["ai_anomaly"],

                observations["ai_evaluated"]
                & observations["physical_evaluated"],

                observations["ai_evaluated"]
                | observations["physical_evaluated"],
            ],
            [
                "hybrid",
                "physical",
                "ai",
                "none",
                "partial",
            ],
            default="not_evaluated",
        )

        # 5. Visualization colors

        observations["color"] = [
            [220, 38, 38, 255]
            if anomaly
            else [22, 163, 74, 255]
            if source == "none"
            else [156, 163, 175, 255]

            for anomaly, source in zip(
                observations["hybrid_anomaly"],
                observations["detection_source"],
            )
        ]

        observations = observations.sort_values(
            ["vessel_id_int", "trip_id", "timestamp_sec"]
        ).reset_index(drop=True)

        return observations, pd.DataFrame(window_results)