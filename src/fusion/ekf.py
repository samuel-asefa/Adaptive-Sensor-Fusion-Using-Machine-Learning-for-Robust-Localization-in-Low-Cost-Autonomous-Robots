from collections import Counter

import numpy as np
from scipy.stats import chi2

from ..robot.differential_drive import wrap_angle
from .models import (
    IDX_THETA, SENSOR_DIM, STATE_DIM, NoiseParams, camera_measurement, encoder_measurement,
    imu_measurement, motion_jacobians, predict_mean, ultrasonic_measurement,
)


class ExtendedKalmanFilter:
    def __init__(self, noise: NoiseParams, initial_pose: np.ndarray, gate_probability: float = None):
        self.noise = noise
        self.state = np.zeros(STATE_DIM)
        self.state[:3] = np.asarray(initial_pose, dtype=float)
        self.P = noise.initial_covariance()
        self.gate_probability = gate_probability
        self._gate = None if gate_probability is None else {
            d: float(chi2.ppf(gate_probability, d)) for d in (1, 2)}
        self._v_cmd = 0.0
        self._omega_cmd = 0.0
        self._dt = 0.0
        self.counts = Counter()

    @property
    def pose(self) -> np.ndarray:
        return self.state[:3].copy()

    def predict(self, v_cmd: float, omega_cmd: float, dt: float) -> np.ndarray:
        rho = self.noise.actuator.rho(dt)
        F, G = motion_jacobians(self.state, v_cmd, omega_cmd, dt, rho)
        self.state = predict_mean(self.state, v_cmd, omega_cmd, dt, rho)
        self.state[IDX_THETA] = float(wrap_angle(self.state[IDX_THETA]))
        Q = G @ self.noise.process_noise(dt) @ G.T
        Q[0, 0] += self.noise.q_position_floor
        Q[1, 1] += self.noise.q_position_floor
        Q[2, 2] += self.noise.q_heading_floor
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self._v_cmd, self._omega_cmd, self._dt = v_cmd, omega_cmd, dt
        self._check_finite()
        return self.state.copy()

    def measurement_R(self, sensor: str, innovation: np.ndarray, HPHt: np.ndarray) -> np.ndarray:
        return np.eye(SENSOR_DIM[sensor]) * self.noise.base_R(sensor)

    def _update(self, sensor: str, z: np.ndarray, h: np.ndarray, H: np.ndarray) -> bool:
        y = z - h
        HPHt = H @ self.P @ H.T
        R = self.measurement_R(sensor, y, HPHt)
        S = HPHt + R
        S = 0.5 * (S + S.T)
        if self._gate is not None:
            nis = float(y @ np.linalg.solve(S, y))
            if nis > self._gate[len(y)]:
                self.counts[f"{sensor}_gated"] += 1
                return False
        K = np.linalg.solve(S, H @ self.P).T
        self.state = self.state + K @ y
        self.state[IDX_THETA] = float(wrap_angle(self.state[IDX_THETA]))
        I_KH = np.eye(STATE_DIM) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self._check_finite()
        self.counts[f"{sensor}_applied"] += 1
        return True

    def _check_finite(self) -> None:
        if not (np.all(np.isfinite(self.state)) and np.all(np.isfinite(self.P))):
            raise FloatingPointError("non-finite state or covariance")

    def update_encoder(self, delta_s: float) -> bool:
        h, H = encoder_measurement(self.state, self._v_cmd, self._dt)
        return self._update("encoder", np.array([delta_s]), h, H)

    def update_imu(self, omega_measured: float) -> bool:
        h, H = imu_measurement(self.state, self._omega_cmd)
        return self._update("imu", np.array([omega_measured]), h, H)

    def update_ultrasonic(self, distance_measured: float) -> bool:
        geom, h, H = ultrasonic_measurement(self.state)
        if not geom.valid:
            self.counts[f"ultrasonic_skipped_{geom.reason}"] += 1
            return False
        return self._update("ultrasonic", np.array([distance_measured]), h, H)

    def update_camera(self, px_measured: float, py_measured: float) -> bool:
        h, H = camera_measurement(self.state)
        return self._update("camera", np.array([px_measured, py_measured]), h, H)

    def before_updates(self, meas) -> None:
        return None

    def step(self, meas) -> np.ndarray:
        self.predict(meas.v_cmd, meas.omega_cmd, meas.dt)
        self.before_updates(meas)
        self.update_encoder(meas.encoder_ds)
        self.update_imu(meas.gyro_omega)
        if meas.us_valid:
            self.update_ultrasonic(meas.us_range)
        if meas.cam_valid:
            self.update_camera(meas.cam_px, meas.cam_py)
        return self.pose
