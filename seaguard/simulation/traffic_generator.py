import numpy as np
import pandas as pd
import geopandas as gpd
import shapely

from shapely.geometry import box, LineString


class TrafficGenerator:

    def __init__(
        self,
        n_vessels=30,
        duration_hours=4,
        interval=30,
        seed=42,
        land_path="data/geography/land/ne_10m_land.shp",
        max_attempts=100,
    ):

        self.n_vessels = n_vessels
        self.duration_hours = duration_hours
        self.interval = interval
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.land_path = land_path
        self.max_attempts = max_attempts

        self.start_timestamp = 1575950400

        self.rejected_trajectories = 0

        self.land_geometry = self.load_land_geometry()

    # ==========================================
    # 1. LOAD GEOGRAPHIC DATA
    # ==========================================

    def load_land_geometry(self):

        print("Loading land geometry...")

        land = gpd.read_file(self.land_path)

        land = land.to_crs("EPSG:4326")

        # Eastern Mediterranean region
        region = box(18, 28, 33, 40)

        land = land[
            land.geometry.intersects(region)
        ].copy()

        if land.empty:

            raise ValueError(
                "No land geometry found."
            )

        land["geometry"] = land.geometry.intersection(
            region
        )

        geometry = shapely.union_all(
            land.geometry.to_numpy()
        )

        # Optimize repeated intersection checks
        shapely.prepare(geometry)

        print("Land geometry ready.")

        return geometry

    # ==========================================
    # 2. VALIDATE COMPLETE TRAJECTORY
    # ==========================================

    def is_valid_trajectory(self, records):

        coordinates = [
            (
                record["lon_raw"],
                record["lat_raw"]
            )
            for record in records
        ]

        trajectory = LineString(coordinates)

        # Ensure the trajectory remains within
        # the region covered by geographic validation
        region = box(18, 28, 33, 40)

        if not region.covers(trajectory):

            return False

        # Reject any trajectory intersecting land
        if shapely.intersects(
            self.land_geometry,
            trajectory
        ):

            return False

        return True

    # ==========================================
    # 3. GENERATE ONE VESSEL
    # ==========================================

    def generate_vessel(self, vessel_id, superclass_id):

        records = []

        trip_id = f"{vessel_id}_0"

        n_steps = int(
            self.duration_hours * 3600
            / self.interval
        ) + 1

        if n_steps < 2:
            raise ValueError(
                "Simulation requires at least two observations."
            )

        # Initial positions south of Crete
        lat = self.rng.uniform(33.8, 34.3)
        lon = self.rng.uniform(23.5, 26.0)

        # Speed ranges according to vessel category
        speed_ranges = {
            10: (8, 18),  # Passenger
            11: (8, 15),  # Cargo
            12: (9, 12),  # Tanker
        }

        vessel_types = {
            10: "Passenger",
            11: "Cargo",
            12: "Tanker",
        }

        min_speed, max_speed = speed_ranges[superclass_id]

        base_speed = self.rng.uniform(
            min_speed,
            max_speed
        )

        base_course = self.rng.uniform(0, 360)

        phase = self.rng.uniform(0, 2 * np.pi)

        profile = self.rng.choice([
            "straight",
            "curved",
            "gradual_turn",
            "slowdown",
        ])

        for step in range(n_steps):

            progress = step / (n_steps - 1)

            timestamp = (
                self.start_timestamp
                + step * self.interval
            )

            speed = base_speed
            course = base_course

            if profile == "straight":

                course += 2 * np.sin(
                    progress * 2 * np.pi + phase
                )

            elif profile == "curved":

                course += 20 * np.sin(
                    progress * 2 * np.pi + phase
                )

            elif profile == "gradual_turn":

                course += 60 * progress

            elif profile == "slowdown":

                speed *= (
                    1 - 0.4 * np.sin(np.pi * progress)
                )

            # Natural speed variations
            speed += self.rng.normal(0, 0.1)

            speed = max(speed, 0.5)

            course %= 360

            # Distance traveled in nautical miles
            distance_nm = (
                speed * self.interval / 3600
            )

            course_rad = np.radians(course)

            if step > 0:

                lat += (
                    distance_nm
                    * np.cos(course_rad)
                    / 60
                )

                lon += (
                    distance_nm
                    * np.sin(course_rad)
                    / (
                        60
                        * np.cos(np.radians(lat))
                    )
                )

            records.append({
                "vessel_id_int": vessel_id,
                "trip_id": trip_id,
                "timestamp_sec": timestamp,
                "lat_raw": lat,
                "lon_raw": lon,
                "speed_raw": speed,
                "course_raw": course,
                "navigation_profile": profile,
                "vessel_superclass_id": superclass_id,
                "vessel_type": vessel_types[superclass_id],
            })

        return records
    # ==========================================
    # 4. GENERATE VALID MARITIME TRAFFIC
    # ==========================================

    def generate(self):

        records = []

        # Ensure reproducibility
        self.rng = np.random.default_rng(self.seed)
        category_rng = np.random.default_rng(self.seed)

        self.rejected_trajectories = 0

        # Assign vessel categories before generating trajectories
        if self.n_vessels == 30:

            categories = np.array(
                [11] * 15
                + [12] * 10
                + [10] * 5
            )

            category_rng.shuffle(categories)

        else:

            categories = category_rng.choice(
                [11, 12, 10],
                size=self.n_vessels,
                p=[0.5, 1/3, 1/6]
            )

        for i in range(self.n_vessels):

            vessel_id = 900000001 + i

            superclass_id = int(categories[i])

            for attempt in range(self.max_attempts):

                vessel_records = self.generate_vessel(
                    vessel_id,
                    superclass_id
                )

                if self.is_valid_trajectory(
                    vessel_records
                ):

                    records.extend(vessel_records)

                    break

                self.rejected_trajectories += 1

                print(
                    f"Vessel {vessel_id}: "
                    f"invalid trajectory rejected "
                    f"(attempt {attempt + 1})"
                )

            else:

                raise RuntimeError(
                    f"Unable to generate a valid "
                    f"trajectory for vessel {vessel_id} "
                    f"after {self.max_attempts} attempts."
                )

        df = pd.DataFrame(records)

        return df

# ==========================================
# TEST TRAFFIC GENERATOR
# ==========================================

if __name__ == "__main__":

    generator = TrafficGenerator()

    df = generator.generate()

    print("\n=== SEAGUARD TRAFFIC GENERATOR ===")

    print("Vessels:", df["vessel_id_int"].nunique())
    print("Observations:", len(df))
    print("Trips:", df["trip_id"].nunique())

    print(
        "Rejected trajectories:",
        generator.rejected_trajectories
    )

    print("\n--- NAVIGATION PROFILES ---")

    print(
        df.groupby("navigation_profile")[
            "vessel_id_int"
        ].nunique()
    )

    print("\n--- SPEED STATISTICS ---")

    print(df["speed_raw"].describe())

    # Validate all accepted trajectories
    invalid_trajectories = 0

    for _, group in df.groupby(
        ["vessel_id_int", "trip_id"]
    ):

        group = group.sort_values(
            "timestamp_sec"
        )

        if not generator.is_valid_trajectory(
            group.to_dict("records")
        ):

            invalid_trajectories += 1

    print("\n--- GEOGRAPHIC VALIDATION ---")

    print(
        "Invalid accepted trajectories:",
        invalid_trajectories
    )

    expected_observations = (
        generator.n_vessels
        * (
            int(
                generator.duration_hours
                * 3600
                / generator.interval
            ) + 1
        )
    )

    assert invalid_trajectories == 0

    assert (
        df["vessel_id_int"].nunique()
        == generator.n_vessels
    )

    assert len(df) == expected_observations

    print("\n--- SAMPLE ---")

    print(df.head().to_string(index=False))

    print("\nTRAFFIC GENERATION TEST PASSED")