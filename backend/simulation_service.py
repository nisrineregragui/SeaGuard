from functools import lru_cache

from backend.replay_service import REPLAY_PATH

from seaguard.simulation.scenario_builder import ScenarioBuilder
from seaguard.inference.hybrid_engine import HybridDetectionEngine


@lru_cache(maxsize=1)
def load_simulation():

    print("Building SeaGuard simulation...")

    builder = ScenarioBuilder(
        reference_path=REPLAY_PATH,
        seed=42
    )

    scenario = builder.build()

    engine = HybridDetectionEngine()

    observations, windows = engine.detect(
        scenario["modified"]
    )

    print("Simulation ready.")

    return {
        "observations": observations,
        "windows": windows,
        "ground_truth": scenario["ground_truth"],
        "events": scenario["events"],
    }