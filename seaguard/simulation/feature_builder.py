import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

from shapely.geometry import box


class FeatureBuilder:

    # ==========================================
    # 1. KINEMATIC FEATURES
    # ==========================================

    def build_kinematics(self, df):

        results = []

        for _, group in df.groupby(
            ["vessel_id_int", "trip_id"]
        ):

            group = group.sort_values(
                "timestamp_sec"
            ).copy()

            speed = group["speed_raw"].to_numpy(dtype=float)
            course = group["course_raw"].to_numpy(dtype=float)

            lat = group["lat_raw"].to_numpy(dtype=float)
            lon = group["lon_raw"].to_numpy(dtype=float)

            timestamps = group["timestamp_sec"].to_numpy(
                dtype=float
            )

            dt = np.diff(
                timestamps,
                prepend=timestamps[0]
            )

            valid = (dt > 0) & (dt <= 900)
            safe_dt = np.where(valid, dt, 1.0)

            course_change = (
                np.diff(course, prepend=course[0])
                + 180
            ) % 360 - 180

            acceleration = np.where(
                valid,
                np.diff(speed, prepend=speed[0])
                / safe_dt,
                0.0
            )

            turn_rate = np.where(
                valid,
                course_change / safe_dt,
                0.0
            )

            jerk = np.where(
                valid,
                np.diff(
                    acceleration,
                    prepend=acceleration[0]
                ) / safe_dt,
                0.0
            )

            delta_lat = np.diff(
                lat,
                prepend=lat[0]
            )

            delta_lon = (
                np.diff(lon, prepend=lon[0]) + 180
            ) % 360 - 180

            delta_x = np.where(
                valid,
                delta_lon
                * np.cos(np.radians(lat))
                * 60,
                0.0
            )

            delta_y = np.where(
                valid,
                delta_lat * 60,
                0.0
            )

            gps_speed = np.where(
                valid,
                np.sqrt(delta_x**2 + delta_y**2)
                * 3600 / safe_dt,
                speed
            )

            ratio = np.where(
                speed >= 0.5,
                turn_rate / (speed + 1e-4),
                0.0
            )

            ratio = np.clip(ratio, -50, 50)

            # Match original Navisight convention
            group["actual_speed_knots"] = speed

            # Independent GPS speed for physical checks
            group["gps_speed_knots"] = gps_speed

            group["course_change"] = course_change
            group["acceleration"] = acceleration
            group["turn_rate"] = turn_rate
            group["jerk"] = jerk

            group["delta_x_nm"] = delta_x
            group["delta_y_nm"] = delta_y

            group["course_sin"] = np.sin(
                np.radians(course)
            )

            group["course_cos"] = np.cos(
                np.radians(course)
            )

            group["log_time_diff"] = np.log1p(
                np.maximum(dt, 0)
            )

            group["turn_rate_speed_ratio"] = ratio

            results.append(group)

        return pd.concat(
            results,
            ignore_index=True
        )

    # ==========================================
    # 2. WEATHER FEATURES
    # ==========================================

    def build_weather(self, df, reference_path, seed=42):

        rng = np.random.default_rng(seed)

        reference = pd.read_parquet(reference_path)

        weather_columns = [
            "wind_speed",
            "wind_direction",
            "temperature",
            "visibility",
            "gust_factor",
            "pressure",
            "humidity",
        ]

        reference = reference.loc[
            reference["speed_raw"] >= 5,
            weather_columns
        ].dropna()

        reference = reference.loc[
            np.isfinite(
                reference[weather_columns].to_numpy()
            ).all(axis=1)
        ]

        if reference.empty:
            raise ValueError(
                "No valid reference weather profiles found."
            )

        results = []

        for _, group in df.groupby(
            ["vessel_id_int", "trip_id"]
        ):

            group = group.copy()

            idx = rng.integers(0, len(reference))
            weather = reference.iloc[idx]

            for column in weather_columns:

                group[column] = float(weather[column])

            relative_angle = np.radians(
                group["wind_direction"]
                - group["course_raw"]
            )

            group["headwind_component"] = (
                group["wind_speed"]
                * np.cos(relative_angle)
            )

            # Corrected Navisight sign convention
            group["crosswind_component"] = (
                -group["wind_speed"]
                * np.sin(relative_angle)
            )

            results.append(group)

        return pd.concat(
            results,
            ignore_index=True
        )

    # ==========================================
    # 3. GEOGRAPHIC UTILITIES
    # ==========================================

    @staticmethod
    def haversine_nm(lat1, lon1, lat2, lon2):

        earth_radius_nm = 3440.065

        lat1 = np.radians(lat1)
        lon1 = np.radians(lon1)

        lat2 = np.radians(lat2)
        lon2 = np.radians(lon2)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            np.sin(dlat / 2)**2
            + np.cos(lat1)
            * np.cos(lat2)
            * np.sin(dlon / 2)**2
        )

        a = np.clip(a, 0.0, 1.0)

        return (
            2
            * earth_radius_nm
            * np.arcsin(np.sqrt(a))
        )

    @staticmethod
    def bearing(lat1, lon1, lat2, lon2):

        lat1 = np.radians(lat1)
        lon1 = np.radians(lon1)

        lat2 = np.radians(lat2)
        lon2 = np.radians(lon2)

        dlon = lon2 - lon1

        y = np.sin(dlon) * np.cos(lat2)

        x = (
            np.cos(lat1) * np.sin(lat2)
            - np.sin(lat1)
            * np.cos(lat2)
            * np.cos(dlon)
        )

        return (
            np.degrees(np.arctan2(y, x))
            + 360
        ) % 360

    # ==========================================
    # 4. GEOGRAPHIC FEATURES
    # ==========================================

    def build_geography(
        self,
        df,
        land_path="data/geography/land/ne_10m_land.shp"
    ):

        df = df.copy()

        lat = df["lat_raw"].to_numpy(dtype=float)
        lon = df["lon_raw"].to_numpy(dtype=float)

        # Approximate regional port anchors:
        # Heraklion, Souda and Ierapetra
        ports = np.array([
            [35.343, 25.145],
            [35.487, 24.073],
            [35.005, 25.738],
        ])

        # Approximate terminal anchors
        terminals = np.array([
            [35.345, 25.151],
            [35.488, 24.079],
            [35.006, 25.740],
        ])

        port_distances = np.column_stack([
            self.haversine_nm(
                lat,
                lon,
                port_lat,
                port_lon
            )
            for port_lat, port_lon in ports
        ])

        nearest_port = np.argmin(
            port_distances,
            axis=1
        )

        df["distance_to_port_nm"] = np.min(
            port_distances,
            axis=1
        )

        df["bearing_to_port"] = self.bearing(
            lat,
            lon,
            ports[nearest_port, 0],
            ports[nearest_port, 1]
        )

        terminal_distances = np.column_stack([
            self.haversine_nm(
                lat,
                lon,
                terminal_lat,
                terminal_lon
            )
            for terminal_lat, terminal_lon in terminals
        ])

        df["distance_to_terminal_nm"] = np.min(
            terminal_distances,
            axis=1
        )

        # Original Navisight proximity formula
        df["harbor_basin_proximity"] = np.exp(
            -(
                df["distance_to_terminal_nm"] / 0.25
            ) * np.log(2)
        )

        # Load actual land polygons
        print("\nLoading geographic land polygons...")

        land = gpd.read_file(land_path)
        land = land.to_crs("EPSG:4326")

        # Restrict computation to Eastern Mediterranean
        region = box(18, 28, 33, 40)

        land = land[
            land.geometry.intersects(region)
        ].copy()

        if land.empty:
            raise ValueError(
                "No land polygons found in simulation region."
            )

        land["geometry"] = land.geometry.intersection(
            region
        )

        # Local metric projection for distance calculations
        local_crs = (
            "+proj=aeqd +lat_0=34 +lon_0=25 "
            "+datum=WGS84 +units=m +no_defs"
        )

        land_metric = land.to_crs(local_crs)

        land_union = shapely.union_all(
            land_metric.geometry.to_numpy()
        )

        points = gpd.GeoSeries(
            gpd.points_from_xy(lon, lat),
            crs="EPSG:4326"
        ).to_crs(local_crs)

        point_geometries = points.to_numpy()

        # Distance from each vessel to land
        distances_m = shapely.distance(
            point_geometries,
            land_union
        )

        distances_nm = distances_m / 1852.0

        land_ingress = shapely.intersects(
            point_geometries,
            land_union
        )

        df["distance_to_coast_nm"] = distances_nm

        df["distance_to_land_raster"] = distances_nm

        df["flag_land_ingress"] = land_ingress.astype(int)

        print("Geographic distances calculated.")

        return df

    # ==========================================
    # 5. TEMPORAL & VOYAGE CONTEXT
    # ==========================================

    def build_context(self, df):

        df = df.copy()

        datetime = pd.to_datetime(
            df["timestamp_sec"],
            unit="s",
            utc=True
        )

        # Match Navisight hourly encoding
        hour_angle = (
            datetime.dt.hour / 24.0
        ) * 2 * np.pi

        # Polars weekday convention: Monday=1
        weekday = datetime.dt.day_of_week + 1

        day_angle = (
            weekday / 7.0
        ) * 2 * np.pi

        df["hour_sin"] = np.sin(hour_angle)
        df["hour_cos"] = np.cos(hour_angle)

        df["day_sin"] = np.sin(day_angle)
        df["day_cos"] = np.cos(day_angle)

        speed = df["speed_raw"]

        df["voyage_phase_anchoring"] = (
            speed < 1.0
        ).astype(int)

        df["voyage_phase_cruising"] = (
            speed >= 5.0
        ).astype(int)

        df["voyage_phase_maneuvering"] = (
            (speed >= 1.0) & (speed < 5.0)
        ).astype(int)

        df["voyage_phase_departure"] = 0

        return df

    # ==========================================
    # 6. QUALITY FEATURES
    # ==========================================

    def build_quality(self, df):

        df = df.sort_values([
            "vessel_id_int",
            "trip_id",
            "timestamp_sec",
        ]).copy()

        groups = df.groupby([
            "vessel_id_int",
            "trip_id",
        ])

        previous_lat = groups["lat_raw"].shift(1)
        previous_lon = groups["lon_raw"].shift(1)

        # Speed anomaly
        df["flag_speed_anomaly"] = (
            df["actual_speed_knots"] > 45.0
        ).astype(int)

        # Position jump: original Navisight convention
        df["flag_position_jump"] = (
            (df["actual_speed_knots"] > 90.0)
            |
            (df["acceleration"].abs() > 15.0)
        ).astype(int)

        # Frozen GPS position
        df["flag_frozen_position"] = (
            (df["lat_raw"] == previous_lat)
            &
            (df["lon_raw"] == previous_lon)
            &
            (df["speed_raw"] > 2.0)
        ).astype(int)

        # Missing course
        df["flag_null_course"] = (
            df["course_raw"].isna()
        ).astype(int)

        # Composite reliability score
        penalty = (
            0.30 * df["flag_speed_anomaly"]
            + 0.50 * df["flag_position_jump"]
            + 0.20 * df["flag_frozen_position"]
            + 0.05 * df["flag_null_course"]
            + 0.10 * (
                df["log_time_diff"] > 7.5
            ).astype(int)
            + 0.80 * df["flag_land_ingress"]
        )

        df["reliability_score"] = (
            1.0 - penalty
        ).clip(0.0, 1.0)

        return df.reset_index(drop=True)

# ==========================================
# TEST FEATURE BUILDER
# ==========================================

if __name__ == "__main__":

    from seaguard.simulation.traffic_generator import (
        TrafficGenerator
    )

    from backend.replay_service import REPLAY_PATH

    from seaguard.models.features import (
        ALL_FEATURES,
        PHYSICS_FEATURES,
        WEATHER_FEATURES,
        CONTEXT_FEATURES,
        QUALITY_FEATURES,
    )

    generator = TrafficGenerator()
    builder = FeatureBuilder()

    raw = generator.generate()

    print("=== SEAGUARD FEATURE BUILDER ===")

    # 1. Kinematics
    df = builder.build_kinematics(raw)

    speed_error = np.abs(
        df["speed_raw"] - df["gps_speed_knots"]
    )

    assert speed_error.max() < 0.1

    print("\nKINEMATIC FEATURES READY")
    print("GPS speed max error:", speed_error.max())

    # 2. Weather
    df = builder.build_weather(
        df,
        REPLAY_PATH
    )

    wind_speed = np.sqrt(
        df["headwind_component"]**2
        + df["crosswind_component"]**2
    )

    wind_error = np.abs(
        wind_speed - df["wind_speed"]
    )

    assert wind_error.max() < 1e-6

    print("\nWEATHER FEATURES READY")
    print("Wind max error:", wind_error.max())

    # 3. Geography
    df = builder.build_geography(df)

    geographic_features = [
        "distance_to_port_nm",
        "bearing_to_port",
        "distance_to_coast_nm",
        "distance_to_terminal_nm",
        "harbor_basin_proximity",
        "distance_to_land_raster",
    ]

    print("\n=== GEOGRAPHIC FEATURES ===")

    print(
        df[geographic_features]
        .describe()
        .T
        .to_string()
    )

    land_points = int(
        df["flag_land_ingress"].sum()
    )

    print("\nPositions on land:", land_points)

    if land_points > 0:

        print("WARNING: Some vessels cross land.")

        print(
            df.loc[
                df["flag_land_ingress"] == 1,
                "vessel_id_int"
            ].unique()
        )

    else:

        print("All sampled vessel positions are at sea.")

    # 4. Context
    df = builder.build_context(df)

    phase_columns = [
        "voyage_phase_anchoring",
        "voyage_phase_cruising",
        "voyage_phase_departure",
        "voyage_phase_maneuvering",
    ]

    assert (
        df[phase_columns].sum(axis=1) == 1
    ).all()

    print("\n=== VOYAGE PHASES ===")
    print(df[phase_columns].sum())

    # 5. Quality features
    df = builder.build_quality(df)

    print("\n=== QUALITY FEATURES ===")
    print(df[QUALITY_FEATURES].describe().T.to_string())

    print("\n--- QUALITY FLAGS ---")
    for feature in QUALITY_FEATURES:
        if feature.startswith("flag_"):
            print(feature, ":", int(df[feature].sum()))
            assert df[feature].isin([0, 1]).all()
            assert df[feature].sum() == 0, feature

    assert df["reliability_score"].between(0, 1).all()
    assert np.allclose(df["reliability_score"], 1.0)
    assert all(feature in df.columns for feature in ALL_FEATURES)

    print("\nQUALITY FEATURES READY")

    # 6. Validate generated features
    available = [
        feature
        for feature in ALL_FEATURES
        if feature in df.columns
    ]

    missing = [
        feature
        for feature in ALL_FEATURES
        if feature not in df.columns
    ]

    assert len(df) == len(raw)

    assert np.isfinite(
        df[available].to_numpy()
    ).all()

    print("\n=== FEATURE BUILDER SUMMARY ===")

    print("Vessels:", df["vessel_id_int"].nunique())
    print("Observations:", len(df))

    print(
        "Physics:",
        sum(f in df.columns for f in PHYSICS_FEATURES),
        "/ 14"
    )

    print(
        "Weather:",
        sum(f in df.columns for f in WEATHER_FEATURES),
        "/ 9"
    )

    print(
        "Context:",
        sum(f in df.columns for f in CONTEXT_FEATURES),
        "/ 12"
    )

    print(
        "Quality:",
        sum(f in df.columns for f in QUALITY_FEATURES),
        "/ 6"
    )

    print(
        "Total model features:",
        len(available),
        "/ 41"
    )

    assert not missing, f"Missing features: {missing}"
    print("\nRemaining features: 0")

    print("\nFEATURE BUILDER TEST PASSED")