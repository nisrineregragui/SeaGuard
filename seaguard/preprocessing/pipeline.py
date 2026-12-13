from .normalizer import MaritimeNormalizer
from .resampler import TemporalResampler
from .window_builder import WindowBuilder


class MaritimePreprocessingPipeline:

    def __init__(self, stats_path="configs/global_stats.json"):

        self.normalizer = MaritimeNormalizer(stats_path)

        self.resampler = TemporalResampler(interval=30)

        self.window_builder = WindowBuilder(
            window_size=60,
            stride=30,
            min_reliability=0.40,
        )

    def transform(self, df):

        windows = []

        required_columns = [
            "vessel_id_int",
            "trip_id",
            "timestamp_sec",
            "vessel_superclass_id",
        ]

        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")

        # Séparer les navires et leurs trajets
        groups = df.groupby(["vessel_id_int", "trip_id"])

        for (vessel_id, trip_id), group in groups:

            group = group.sort_values("timestamp_sec")

            group = group.drop_duplicates(
                subset=["timestamp_sec"],
                keep="first",
            )

            if len(group) < 5:
                continue

            timestamps = group["timestamp_sec"].to_numpy()

            if timestamps[-1] - timestamps[0] < 1800:
                continue

            superclass_id = int(
                group["vessel_superclass_id"].iloc[0]
            )

            # 1. Normalisation
            features = self.normalizer.transform(
                group, superclass_id
            )

            # 2. Rééchantillonnage temporel
            uniform_ts, features = self.resampler.transform(
                timestamps, features
            )

            # 3. Construction des fenêtres
            vessel_windows = self.window_builder.transform(
                uniform_ts, features
            )

            # 4. Ajouter les métadonnées
            for window in vessel_windows:

                window["vessel_id_int"] = int(vessel_id)
                window["trip_id"] = str(trip_id)
                window["superclass_id"] = superclass_id

                windows.append(window)

        return windows