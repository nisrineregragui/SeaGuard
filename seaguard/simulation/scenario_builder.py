import numpy as np
import pandas as pd

from seaguard.simulation.traffic_generator import TrafficGenerator
from seaguard.simulation.anomaly_injector import AnomalyInjector
from seaguard.simulation.feature_builder import FeatureBuilder


class ScenarioBuilder:

    def __init__(self, reference_path, seed=42):

        self.seed = seed
        self.reference_path = reference_path

        self.generator = TrafficGenerator(
            n_vessels=30,
            seed=seed
        )

        self.injector = AnomalyInjector()
        self.feature_builder = FeatureBuilder()

    def build_features(self, df):

        builder = self.feature_builder

        df = builder.build_kinematics(df)
        df = builder.build_weather(
            df,
            self.reference_path,
            seed=self.seed
        )
        df = builder.build_geography(df)
        df = builder.build_context(df)
        df = builder.build_quality(df)

        return df

    def build(self):

        # 1. Generate normal maritime traffic
        original = self.generator.generate()

        rng = np.random.default_rng(self.seed)

        vessel_ids = original["vessel_id_int"].unique()

        # 2. Select five distinct vessels
        selected_vessels = rng.choice(
            vessel_ids,
            size=5,
            replace=False
        )

        anomaly_types = self.injector.ANOMALY_TYPES

        assignments = dict(
            zip(selected_vessels, anomaly_types)
        )

        modified_groups = []
        ground_truth_groups = []
        events = []

        # 3. Inject anomalies into raw AIS data
        for vessel_id, group in original.groupby(
            "vessel_id_int"
        ):

            group = group.copy()

            if vessel_id in assignments:

                anomaly_type = assignments[vessel_id]

                # Stagger events during the replay
                event_index = anomaly_types.index(
                    anomaly_type
                )

                offset_minutes = 45 + event_index * 30

                start_timestamp = int(
                    self.generator.start_timestamp
                    + offset_minutes * 60
                )

                _, modified, ground_truth = (
                    self.injector.inject(
                        df=group,
                        anomaly_type=anomaly_type,
                        start_timestamp=start_timestamp,
                        duration=300
                    )
                )

                modified_groups.append(modified)

                ground_truth_groups.append(
                    ground_truth
                )

                events.append({
                    "vessel_id_int": int(vessel_id),
                    "anomaly_type": anomaly_type,
                    "start_timestamp": start_timestamp,
                    "affected_observations": len(
                        ground_truth
                    ),
                })

            else:

                modified_groups.append(group)

        modified = pd.concat(
            modified_groups,
            ignore_index=True
        )

        ground_truth = pd.concat(
            ground_truth_groups,
            ignore_index=True
        )

        events = pd.DataFrame(events)

        # 4. Rebuild all model features
        original_features = self.build_features(
            original.copy()
        )

        modified_features = self.build_features(
            modified.copy()
        )

        # 5. Prevent ground truth leakage
        assert "injected_anomaly" not in (
            modified_features.columns
        )

        return {
            "original": original_features,
            "modified": modified_features,
            "ground_truth": ground_truth,
            "events": events,
        }