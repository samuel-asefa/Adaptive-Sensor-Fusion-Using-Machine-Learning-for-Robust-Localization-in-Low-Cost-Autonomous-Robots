"""
Simulation environment for the differential-drive robot.

Manages the world state, obstacles, true robot trajectory,
and sensor measurement generation.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ..robot.differential_drive import DifferentialDrive
from ..sensors.encoder import WheelEncoder
from ..sensors.imu import IMUSensor
from ..sensors.ultrasonic import UltrasonicSensor
from ..sensors.camera import CameraSensor


@dataclass
class StepData:
    """All data for a single simulation step."""
    t: float
    true_state: np.ndarray          # [px, py, theta]
    v: float
    omega: float

    # Raw measurements
    encoder_ds: float
    imu_omega: float
    ult_distance: float
    cam_px: float
    cam_py: float
    cam_valid: bool

    # Environmental conditions
    lighting: float
    occlusion: float
    slip_magnitude: float
    imu_bias: float
    reflection_error: float
    cam_features: int

    # Scenario label
    scenario: str = "normal"


class SimEnvironment:
    """
    Robot simulation environment.

    Handles:
    - Trajectory generation (straight, curved, mixed)
    - Sensor measurement simulation
    - Scenario management (normal / moderate / severe)
    """

    DT = 0.05  # 20 Hz

    def __init__(self, seed: int = 0):
        self._rng = np.random.RandomState(seed)
        self.robot = DifferentialDrive(dt=self.DT)
        self.encoder = WheelEncoder(seed=seed)
        self.imu = IMUSensor(seed=seed + 10)
        self.ultrasonic = UltrasonicSensor(seed=seed + 20)
        self.camera = CameraSensor(seed=seed + 30)
        self.reset()

    def reset(self, initial_state: np.ndarray = None):
        self.true_state = (initial_state if initial_state is not None
                           else np.zeros(3)).astype(float)
        self.t = 0.0
        self.encoder.reset()
        self.imu.reset()

    def _true_obstacle_distance(self) -> float:
        """Compute distance to nearest wall in a bounded arena (5m x 5m)."""
        px, py, theta = self.true_state
        # Distance to nearest wall
        dist = min(
            abs(5.0 - px),  # right wall
            abs(px),         # left wall
            abs(5.0 - py),  # top wall
            abs(py),         # bottom wall
        )
        return max(0.05, dist)

    def step(
        self,
        v: float,
        omega: float,
        scenario: str = "normal",
        override_lighting: float = None,
        override_occlusion: float = None,
        override_slip_prob: float = None,
        override_refl_prob: float = None,
        drift_active: bool = False,
    ) -> StepData:
        """
        Advance simulation by one timestep.

        Args:
            v: Commanded linear velocity (m/s).
            omega: Commanded angular velocity (rad/s).
            scenario: 'normal', 'moderate', or 'severe'.
            override_*: Force specific failure conditions.

        Returns:
            StepData for this timestep.
        """
        # -- Scenario parameters --
        if scenario == "normal":
            slip_prob = override_slip_prob or 0.02
            enc_noise = WheelEncoder.SIGMA_NORMAL
            drift = drift_active
            refl_prob = override_refl_prob or 0.03
            lighting = override_lighting if override_lighting is not None else self._rng.uniform(0.8, 1.0)
            occlusion = override_occlusion if override_occlusion is not None else self._rng.uniform(0.0, 0.1)
        elif scenario == "moderate":
            slip_prob = override_slip_prob or 0.08
            enc_noise = WheelEncoder.SIGMA_DEGRADED * 0.5
            drift = drift_active or (self._rng.random() < 0.1)
            refl_prob = override_refl_prob or 0.12
            lighting = override_lighting if override_lighting is not None else self._rng.uniform(0.5, 0.85)
            occlusion = override_occlusion if override_occlusion is not None else self._rng.uniform(0.05, 0.30)
        else:  # severe
            slip_prob = override_slip_prob or 0.20
            enc_noise = WheelEncoder.SIGMA_DEGRADED
            drift = drift_active or (self._rng.random() < 0.35)
            refl_prob = override_refl_prob or 0.25
            lighting = override_lighting if override_lighting is not None else self._rng.uniform(0.1, 0.55)
            occlusion = override_occlusion if override_occlusion is not None else self._rng.uniform(0.15, 0.75)

        # -- True state propagation (without added noise for ground truth) --
        prev_state = self.true_state.copy()
        self.true_state = self.robot.predict(
            self.true_state, v, omega, add_noise=False
        )

        # -- Sensor measurements --
        enc_meas = self.encoder.measure(v, self.DT, slip_prob=slip_prob, noise_std=enc_noise)
        imu_meas = self.imu.measure(omega, drift_active=drift)
        true_dist = self._true_obstacle_distance()
        ult_meas = self.ultrasonic.measure(true_dist, reflection_prob=refl_prob)
        cam_meas = self.camera.measure(
            self.true_state[0], self.true_state[1],
            lighting=lighting, occlusion=occlusion,
        )

        self.t += self.DT

        return StepData(
            t=self.t,
            true_state=self.true_state.copy(),
            v=v,
            omega=omega,
            encoder_ds=enc_meas.delta_s,
            imu_omega=imu_meas.omega_measured,
            ult_distance=ult_meas.distance_measured,
            cam_px=cam_meas.px_measured if cam_meas.is_valid else self.true_state[0],
            cam_py=cam_meas.py_measured if cam_meas.is_valid else self.true_state[1],
            cam_valid=cam_meas.is_valid,
            lighting=lighting,
            occlusion=occlusion,
            slip_magnitude=enc_meas.slip_magnitude,
            imu_bias=imu_meas.bias,
            reflection_error=ult_meas.reflection_error,
            cam_features=cam_meas.feature_count,
            scenario=scenario,
        )
