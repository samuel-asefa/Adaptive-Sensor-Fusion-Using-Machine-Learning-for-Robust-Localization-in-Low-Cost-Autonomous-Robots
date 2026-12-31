import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

Window = Optional[Tuple[float, float]]


@dataclass(frozen=True)
class BaseCondition:
    name: str
    slip_prob: float
    encoder_noise_std: float
    drift_step_prob: float
    reflection_prob: float
    lighting_range: Tuple[float, float]
    occlusion_range: Tuple[float, float]


BASE_CONDITIONS = {
    "normal": BaseCondition("normal", 0.02, 0.005, 0.00, 0.03, (0.80, 1.00), (0.00, 0.10)),
    "moderate": BaseCondition("moderate", 0.08, 0.010, 0.10, 0.12, (0.50, 0.85), (0.05, 0.30)),
    "severe": BaseCondition("severe", 0.20, 0.020, 0.35, 0.25, (0.10, 0.55), (0.15, 0.75)),
}

FAULT_TYPES = ("wheel_slip", "imu_drift", "camera_failure", "ultrasonic_fault")


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    base_scenario: str

    trajectory: Tuple[Tuple[float, float, float], ...]
    initial_pose: Tuple[float, float, float]

    wheel_slip_window: Window = None
    camera_failure_window: Window = None
    imu_drift_window: Window = None
    ultrasonic_fault_window: Window = None

    fault_slip_prob: float = 0.25
    fault_lighting: float = 0.10
    fault_occlusion: float = 0.80
    fault_reflection_prob: float = 0.60

    @property
    def duration_s(self) -> float:
        return float(sum(seg[2] for seg in self.trajectory))

    def fault_windows(self) -> dict:
        return {
            "wheel_slip": self.wheel_slip_window,
            "imu_drift": self.imu_drift_window,
            "camera_failure": self.camera_failure_window,
            "ultrasonic_fault": self.ultrasonic_fault_window,
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["trajectory"] = [list(seg) for seg in self.trajectory]
        d["initial_pose"] = list(self.initial_pose)
        for key in ("wheel_slip_window", "camera_failure_window", "imu_drift_window", "ultrasonic_fault_window"):
            d[key] = list(d[key]) if d[key] is not None else None
        d["duration_s"] = self.duration_s
        d["base_condition"] = asdict(BASE_CONDITIONS[self.base_scenario])
        return d


def make_trajectory(config: ScenarioConfig, dt: float = 0.05) -> np.ndarray:
    commands = []
    for v, omega, dur in config.trajectory:
        n_steps = int(round(dur / dt))
        commands.extend([(v, omega)] * n_steps)
    return np.array(commands, dtype=float)


def window_steps(window: Window, dt: float) -> Optional[Tuple[int, int]]:
    if window is None:
        return None
    return int(round(window[0] / dt)), int(round(window[1] / dt))


def window_mask(window: Window, n_steps: int, dt: float) -> np.ndarray:
    mask = np.zeros(n_steps, dtype=bool)
    steps = window_steps(window, dt)
    if steps is None:
        return mask
    k = np.arange(1, n_steps + 1)
    mask[(k > steps[0]) & (k <= steps[1])] = True
    return mask


_MAIN_TRAJECTORY = (
    (0.3, 0.0,  3.0),
    (0.3, 0.3,  2.0),
    (0.4, 0.0,  3.0),
    (0.3, -0.3, 2.0),
    (0.3, 0.0,  3.0),
    (0.2, 0.5,  2.0),
)
_MAIN_START = (0.8, 3.2, -0.35)

NORMAL_SCENARIO = ScenarioConfig(
    name="normal",
    base_scenario="normal",
    trajectory=_MAIN_TRAJECTORY,
    initial_pose=_MAIN_START,
)

MODERATE_SCENARIO = ScenarioConfig(
    name="moderate",
    base_scenario="moderate",
    trajectory=_MAIN_TRAJECTORY,
    initial_pose=_MAIN_START,
    wheel_slip_window=(4.0, 7.0),
)

SEVERE_SCENARIO = ScenarioConfig(
    name="severe",
    base_scenario="severe",
    trajectory=_MAIN_TRAJECTORY,
    initial_pose=_MAIN_START,
    wheel_slip_window=(3.0, 7.0),
    camera_failure_window=(8.0, 12.0),
    imu_drift_window=(5.0, 9.0),
)

WHEEL_SLIP_ONLY = ScenarioConfig(
    name="wheel_slip",
    base_scenario="normal",
    trajectory=(
        (0.3, 0.0,  5.0),
        (0.3, 0.3,  3.0),
        (0.4, 0.0,  4.0),
        (0.2, -0.3, 3.0),
    ),
    initial_pose=(0.9, 3.2, -0.4),
    wheel_slip_window=(5.0, 10.0),
)

IMU_DRIFT_ONLY = ScenarioConfig(
    name="imu_drift",
    base_scenario="normal",
    trajectory=(
        (0.3, 0.2,  5.0),
        (0.3, -0.2, 4.0),
        (0.4, 0.0,  3.0),
        (0.2, 0.4,  3.0),
    ),
    initial_pose=(0.9, 3.3, -0.6),
    imu_drift_window=(4.0, 12.0),
)

CAMERA_FAILURE_ONLY = ScenarioConfig(
    name="camera_failure",
    base_scenario="normal",
    trajectory=(
        (0.3, 0.0,  5.0),
        (0.3, 0.3,  3.0),
        (0.4, -0.1, 4.0),
        (0.2, 0.0,  3.0),
    ),
    initial_pose=(0.85, 3.5, -0.6),
    camera_failure_window=(5.0, 12.0),
)

HELDOUT_MIXED = ScenarioConfig(
    name="heldout_mixed",
    base_scenario="moderate",
    trajectory=(
        (0.5, 0.0, 2.0),
        (0.5, 0.8, 2.0),
        (0.5, 0.0, 2.0),
        (0.5, 0.8, 2.0),
        (0.5, 0.0, 2.0),
        (0.5, 0.8, 2.0),
        (0.5, 0.0, 3.0),
    ),
    initial_pose=(2.5, 1.8, 0.0),
    ultrasonic_fault_window=(3.0, 8.0),
    imu_drift_window=(7.0, 12.0),
)

ALL_SCENARIOS = [NORMAL_SCENARIO, MODERATE_SCENARIO, SEVERE_SCENARIO]
FAILURE_SCENARIOS = [WHEEL_SLIP_ONLY, IMU_DRIFT_ONLY, CAMERA_FAILURE_ONLY]
HELDOUT_SCENARIOS = [HELDOUT_MIXED]
SCENARIOS_BY_NAME = {s.name: s for s in ALL_SCENARIOS + FAILURE_SCENARIOS + HELDOUT_SCENARIOS}
