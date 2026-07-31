"""
Scenario generator: defines robot trajectory commands
and sensor failure injection patterns for each test scenario.
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ScenarioConfig:
    """Configuration for a simulation scenario."""
    name: str
    duration_s: float          # Total trajectory duration (s)
    base_scenario: str         # 'normal', 'moderate', 'severe'

    # Trajectory: list of (v, omega, duration_s) segments
    trajectory: List[Tuple[float, float, float]] = None

    # Failure injection timings (start_s, end_s)
    wheel_slip_window: Tuple[float, float] = None
    camera_failure_window: Tuple[float, float] = None
    imu_drift_window: Tuple[float, float] = None
    ultrasonic_fault_window: Tuple[float, float] = None


def make_trajectory(config: ScenarioConfig, dt: float = 0.05):
    """
    Generate (v, omega) command sequence from scenario config.

    Returns list of (v, omega) tuples, one per timestep.
    """
    if config.trajectory is None:
        # Default: mixed straight and curved
        config.trajectory = [
            (0.3, 0.0, 3.0),
            (0.3, 0.4, 2.0),
            (0.4, 0.0, 3.0),
            (0.3, -0.3, 2.0),
            (0.3, 0.0, 2.0),
            (0.2, 0.6, 1.5),
            (0.3, 0.0, 2.0),
        ]

    commands = []
    for v, omega, dur in config.trajectory:
        n_steps = int(dur / dt)
        commands.extend([(v, omega)] * n_steps)
    return commands


# -----------------------------------------------------------------------
# Pre-defined scenarios
# -----------------------------------------------------------------------

NORMAL_SCENARIO = ScenarioConfig(
    name="normal",
    duration_s=15.0,
    base_scenario="normal",
    trajectory=[
        (0.3, 0.0,  3.0),
        (0.3, 0.3,  2.0),
        (0.4, 0.0,  3.0),
        (0.3, -0.3, 2.0),
        (0.3, 0.0,  3.0),
        (0.2, 0.5,  2.0),
    ],
)

MODERATE_SCENARIO = ScenarioConfig(
    name="moderate",
    duration_s=15.0,
    base_scenario="moderate",
    trajectory=[
        (0.3, 0.0,  3.0),
        (0.3, 0.3,  2.0),
        (0.4, 0.0,  3.0),
        (0.3, -0.3, 2.0),
        (0.3, 0.0,  3.0),
        (0.2, 0.5,  2.0),
    ],
    wheel_slip_window=(4.0, 7.0),
)

SEVERE_SCENARIO = ScenarioConfig(
    name="severe",
    duration_s=15.0,
    base_scenario="severe",
    trajectory=[
        (0.3, 0.0,  3.0),
        (0.3, 0.3,  2.0),
        (0.4, 0.0,  3.0),
        (0.3, -0.3, 2.0),
        (0.3, 0.0,  3.0),
        (0.2, 0.5,  2.0),
    ],
    wheel_slip_window=(3.0, 7.0),
    camera_failure_window=(8.0, 12.0),
    imu_drift_window=(5.0, 9.0),
)

# Individual failure scenarios for targeted evaluation
WHEEL_SLIP_ONLY = ScenarioConfig(
    name="wheel_slip",
    duration_s=15.0,
    base_scenario="normal",
    trajectory=[
        (0.3, 0.0,  5.0),
        (0.3, 0.3,  3.0),
        (0.4, 0.0,  4.0),
        (0.2, -0.3, 3.0),
    ],
    wheel_slip_window=(5.0, 10.0),
)

IMU_DRIFT_ONLY = ScenarioConfig(
    name="imu_drift",
    duration_s=15.0,
    base_scenario="normal",
    trajectory=[
        (0.3, 0.2,  5.0),
        (0.3, -0.2, 4.0),
        (0.4, 0.0,  3.0),
        (0.2, 0.4,  3.0),
    ],
    imu_drift_window=(4.0, 12.0),
)

CAMERA_FAILURE_ONLY = ScenarioConfig(
    name="camera_failure",
    duration_s=15.0,
    base_scenario="normal",
    trajectory=[
        (0.3, 0.0,  5.0),
        (0.3, 0.3,  3.0),
        (0.4, -0.1, 4.0),
        (0.2, 0.0,  3.0),
    ],
    camera_failure_window=(5.0, 12.0),
)

ALL_SCENARIOS = [NORMAL_SCENARIO, MODERATE_SCENARIO, SEVERE_SCENARIO]
FAILURE_SCENARIOS = [WHEEL_SLIP_ONLY, IMU_DRIFT_ONLY, CAMERA_FAILURE_ONLY]
