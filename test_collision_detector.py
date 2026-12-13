from seaguard.safety.collision_detector import CollisionDetector

detector = CollisionDetector()
TIMESTAMP = 1575950400


def vessel(
    vessel_id,
    latitude,
    longitude,
    speed,
    course,
    timestamp=TIMESTAMP,
):
    return {
        "vessel_id": vessel_id,
        "latitude": latitude,
        "longitude": longitude,
        "speed": speed,
        "course": course,
        "timestamp": timestamp,
    }


def run_test(name, vessels, expected_alert, expected_risk=None):

    alerts = detector.detect(vessels, TIMESTAMP)

    print(f"\n{'=' * 50}")
    print(name)
    print(f"{'=' * 50}")

    print(f"Alerts: {len(alerts)}")

    for alert in alerts:
        print(f"Vessels: {alert['vessel_a']} / {alert['vessel_b']}")
        print(f"Distance: {alert['current_distance_nm']} NM")
        print(f"CPA: {alert['cpa_nm']} NM")
        print(f"TCPA: {alert['tcpa_minutes']} min")
        print(f"Risk: {alert['risk_level']}")
        print(f"Type: {alert['alert_type']}")

    assert bool(alerts) == expected_alert

    if expected_risk:
        assert alerts[0]["risk_level"] == expected_risk

    print("TEST PASSED")


# 1. Head-on encounter
run_test(
    "HEAD-ON COLLISION RISK",
    [
        vessel("A", 34.0, 25.0, 12, 0),
        vessel("B", 34.05, 25.0, 12, 180),
    ],
    expected_alert=True,
    expected_risk="high",
)


# 2. Crossing trajectories
run_test(
    "CROSSING COLLISION RISK",
    [
        vessel("A", 34.0, 25.0, 12, 0),
        vessel("B", 34.04, 24.95175, 12, 90),
    ],
    expected_alert=True,
    expected_risk="high",
)


# 3. Parallel trajectories
run_test(
    "PARALLEL VESSELS",
    [
        vessel("A", 34.0, 25.0, 12, 0),
        vessel("B", 34.0, 25.05, 12, 0),
    ],
    expected_alert=False,
)


# 4. Diverging vessels
run_test(
    "DIVERGING VESSELS",
    [
        vessel("A", 34.0, 25.0, 12, 180),
        vessel("B", 34.05, 25.0, 12, 0),
    ],
    expected_alert=False,
)


# 5. Immediate dangerous proximity
run_test(
    "DANGEROUS PROXIMITY",
    [
        vessel("A", 34.0, 25.0, 10, 0),
        vessel("B", 34.002, 25.0, 10, 0),
    ],
    expected_alert=True,
    expected_risk="critical",
)


# 6. Outdated AIS observation
run_test(
    "STALE AIS DATA",
    [
        vessel("A", 34.0, 25.0, 12, 0),
        vessel(
            "B", 34.05, 25.0, 12, 180,
            timestamp=TIMESTAMP - 300,
        ),
    ],
    expected_alert=False,
)


# 7. Future AIS observation
run_test(
    "FUTURE AIS DATA",
    [
        vessel("A", 34.0, 25.0, 12, 0),
        vessel(
            "B", 34.05, 25.0, 12, 180,
            timestamp=TIMESTAMP + 30,
        ),
    ],
    expected_alert=False,
)


print("\n" + "=" * 50)
print("ALL COLLISION DETECTION TESTS PASSED")
print("=" * 50)