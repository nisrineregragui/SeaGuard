import math
from itertools import combinations


class CollisionDetector:

    def __init__(
        self,
        max_cpa_nm=1.0,
        max_tcpa_minutes=30,
        max_data_age_seconds=120,
    ):
        self.max_cpa_nm = max_cpa_nm
        self.max_tcpa_minutes = max_tcpa_minutes
        self.max_data_age_seconds = max_data_age_seconds

    @staticmethod
    def relative_position(a, b):
        """Relative position in nautical miles."""

        mean_lat = math.radians(
            (a["latitude"] + b["latitude"]) / 2
        )

        delta_lon = (
            (b["longitude"] - a["longitude"] + 180)
            % 360
        ) - 180

        dx = delta_lon * 60 * math.cos(mean_lat)

        dy = (
            b["latitude"] - a["latitude"]
        ) * 60

        return dx, dy

    @staticmethod
    def velocity(vessel):
        """Velocity components in knots."""

        course = math.radians(vessel["course"])
        speed = vessel["speed"]

        vx = speed * math.sin(course)
        vy = speed * math.cos(course)

        return vx, vy

    def is_valid(self, vessel, timestamp):

        fields = [
            "latitude",
            "longitude",
            "speed",
            "course",
            "timestamp",
        ]

        try:
            if not all(
                math.isfinite(vessel[field])
                for field in fields
            ):
                return False

        except (KeyError, TypeError, ValueError):
            return False

        age = timestamp - vessel["timestamp"]

        return (
            0 <= age <= self.max_data_age_seconds
            and -90 <= vessel["latitude"] <= 90
            and -180 <= vessel["longitude"] <= 180
            and vessel["speed"] >= 0
            and 0 <= vessel["course"] < 360
        )

    @staticmethod
    def align_position(vessel, timestamp):
        """Project vessel position to a given timestamp."""

        result = vessel.copy()

        elapsed_hours = (
            timestamp - vessel["timestamp"]
        ) / 3600

        vx, vy = CollisionDetector.velocity(vessel)

        cos_lat = math.cos(
            math.radians(vessel["latitude"])
        )

        if abs(cos_lat) < 1e-6:
            return None

        result["latitude"] += (
            vy * elapsed_hours / 60
        )

        result["longitude"] += (
            vx * elapsed_hours / (60 * cos_lat)
        )

        result["longitude"] = (
            (result["longitude"] + 180) % 360
        ) - 180

        if not -90 <= result["latitude"] <= 90:
            return None

        result["timestamp"] = timestamp

        return result

    def calculate_cpa(self, a, b):

        rx, ry = self.relative_position(a, b)

        ax, ay = self.velocity(a)
        bx, by = self.velocity(b)

        vx = bx - ax
        vy = by - ay

        relative_speed_squared = vx**2 + vy**2

        current_distance = math.hypot(rx, ry)

        if relative_speed_squared < 1e-8:
            return current_distance, None, current_distance

        tcpa_hours = -(
            rx * vx + ry * vy
        ) / relative_speed_squared

        closest_x = rx + vx * tcpa_hours
        closest_y = ry + vy * tcpa_hours

        cpa_nm = math.hypot(
            closest_x,
            closest_y,
        )

        tcpa_minutes = tcpa_hours * 60

        return cpa_nm, tcpa_minutes, current_distance

    @staticmethod
    def classify_risk(cpa, tcpa):

        if cpa <= 0.2 and tcpa <= 5:
            return "critical"

        if cpa <= 0.5 and tcpa <= 15:
            return "high"

        return "warning"

    def detect(self, vessels, timestamp):

        valid_vessels = {}

        # Keep latest valid AIS observation per vessel
        for vessel in vessels:

            if not self.is_valid(vessel, timestamp):
                continue

            vessel_id = str(vessel["vessel_id"])

            previous = valid_vessels.get(vessel_id)

            if (
                previous is None
                or vessel["timestamp"] > previous["timestamp"]
            ):
                valid_vessels[vessel_id] = vessel

        # Synchronize vessel positions
        aligned_vessels = []

        for vessel in valid_vessels.values():

            aligned = self.align_position(
                vessel,
                timestamp,
            )

            if aligned is not None:
                aligned_vessels.append(aligned)

        alerts = []

        # Compare all vessel pairs
        for a, b in combinations(aligned_vessels, 2):

            cpa, tcpa, distance = self.calculate_cpa(a, b)

            # Immediate dangerous proximity
            if distance <= 0.2:

                risk = "critical"
                alert_type = "dangerous_proximity"

            # Future dangerous approach
            elif (
                tcpa is not None
                and 0 <= tcpa <= self.max_tcpa_minutes
                and cpa <= self.max_cpa_nm
            ):

                risk = self.classify_risk(cpa, tcpa)
                alert_type = "collision_risk"

            else:
                continue

            # ==========================================
            # FUTURE POSITION PROJECTION
            # ==========================================

            projection_minutes = (
                max(0.0, min(tcpa, self.max_tcpa_minutes))
                if tcpa is not None
                else 0.0
            )

            prediction_timestamp = (
                timestamp + projection_minutes * 60
            )

            predicted_a = self.align_position(
                a,
                prediction_timestamp,
            )

            predicted_b = self.align_position(
                b,
                prediction_timestamp,
            )

            if predicted_a is None or predicted_b is None:
                continue

            # ==========================================
            # PREDICTED CLOSEST APPROACH CENTER
            # ==========================================

            delta_lon = (
                (
                    predicted_b["longitude"]
                    - predicted_a["longitude"]
                    + 180
                ) % 360
            ) - 180

            center_lon = (
                predicted_a["longitude"]
                + delta_lon / 2
                + 180
            ) % 360 - 180

            center_lat = (
                predicted_a["latitude"]
                + predicted_b["latitude"]
            ) / 2

            # ==========================================
            # COLLISION ALERT
            # ==========================================

            alerts.append({

                "vessel_a": str(a["vessel_id"]),
                "vessel_b": str(b["vessel_id"]),

                "timestamp": timestamp,

                "current_distance_nm": round(distance, 4),

                "cpa_nm": round(cpa, 4),

                "tcpa_minutes": (
                    round(tcpa, 2)
                    if tcpa is not None and tcpa >= 0
                    else None
                ),

                "risk_level": risk,

                "alert_type": alert_type,

                # Current positions
                "position_a": [
                    a["longitude"],
                    a["latitude"],
                ],

                "position_b": [
                    b["longitude"],
                    b["latitude"],
                ],

                # Predicted positions
                "predicted_position_a": [
                    predicted_a["longitude"],
                    predicted_a["latitude"],
                ],

                "predicted_position_b": [
                    predicted_b["longitude"],
                    predicted_b["latitude"],
                ],

                # Center of predicted encounter
                "collision_center": [
                    center_lon,
                    center_lat,
                ],

                # Projection information
                "prediction_timestamp": prediction_timestamp,

                "projection_minutes": projection_minutes,

                # Navigation information
                "speed_a": a["speed"],
                "speed_b": b["speed"],

                "course_a": a["course"],
                "course_b": b["course"],

            })

        # Sort alerts by severity
        priority = {
            "critical": 0,
            "high": 1,
            "warning": 2,
        }

        alerts.sort(
            key=lambda alert: (
                priority[alert["risk_level"]],
                alert["current_distance_nm"],
            )
        )

        return alerts
