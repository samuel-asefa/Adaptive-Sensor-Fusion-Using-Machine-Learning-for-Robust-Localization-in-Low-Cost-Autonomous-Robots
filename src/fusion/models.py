from dataclasses import dataclass, field

import numpy as np

from ..geometry import ARENA, Arena, RangeGeometry, forward_range
from ..robot.differential_drive import ActuatorParams
from ..robot.state import INITIAL_HEADING_STD, INITIAL_POSITION_STD

STATE_DIM = 5
IDX_PX, IDX_PY, IDX_THETA, IDX_EV, IDX_EW = range(STATE_DIM)
SENSORS = ("encoder", "imu", "ultrasonic", "camera")
SENSOR_DIM = {"encoder": 1, "imu": 1, "ultrasonic": 1, "camera": 2}


@dataclass(frozen=True)
class NoiseParams:
    r_encoder: float
    r_imu: float
    r_ultrasonic: float
    r_camera: float
    actuator: ActuatorParams = field(default_factory=ActuatorParams)
    q_position_floor: float = 1e-8
    q_heading_floor: float = 1e-8
    initial_position_std: float = INITIAL_POSITION_STD
    initial_heading_std: float = INITIAL_HEADING_STD
    calibration: dict = field(default_factory=dict)

    def base_R(self, sensor: str) -> float:
        return {
            "encoder": self.r_encoder,
            "imu": self.r_imu,
            "ultrasonic": self.r_ultrasonic,
            "camera": self.r_camera,
        }[sensor]

    def initial_covariance(self) -> np.ndarray:
        return np.diag([
            self.initial_position_std ** 2,
            self.initial_position_std ** 2,
            self.initial_heading_std ** 2,
            self.actuator.sigma_v ** 2,
            self.actuator.sigma_omega ** 2,
        ])

    def process_noise(self, dt: float) -> np.ndarray:
        rho = self.actuator.rho(dt)
        return np.diag([
            (1.0 - rho ** 2) * self.actuator.sigma_v ** 2,
            (1.0 - rho ** 2) * self.actuator.sigma_omega ** 2,
        ])

    def to_dict(self) -> dict:
        return {
            "r_encoder_m2": self.r_encoder,
            "r_imu_rad2_per_s2": self.r_imu,
            "r_ultrasonic_m2": self.r_ultrasonic,
            "r_camera_m2_per_axis": self.r_camera,
            "actuator": self.actuator.to_dict(),
            "q_position_floor_m2": self.q_position_floor,
            "q_heading_floor_rad2": self.q_heading_floor,
            "initial_position_std_m": self.initial_position_std,
            "initial_heading_std_rad": self.initial_heading_std,
            "calibration": self.calibration,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NoiseParams":
        act = d["actuator"]
        return cls(
            r_encoder=float(d["r_encoder_m2"]),
            r_imu=float(d["r_imu_rad2_per_s2"]),
            r_ultrasonic=float(d["r_ultrasonic_m2"]),
            r_camera=float(d["r_camera_m2_per_axis"]),
            actuator=ActuatorParams(float(act["tau_s"]), float(act["sigma_v"]), float(act["sigma_omega"])),
            q_position_floor=float(d["q_position_floor_m2"]),
            q_heading_floor=float(d["q_heading_floor_rad2"]),
            initial_position_std=float(d["initial_position_std_m"]),
            initial_heading_std=float(d["initial_heading_std_rad"]),
            calibration=dict(d.get("calibration", {})),
        )


def predict_mean(x: np.ndarray, v_cmd: float, omega_cmd: float, dt: float, rho: float) -> np.ndarray:
    e_v = rho * x[IDX_EV]
    e_w = rho * x[IDX_EW]
    v = v_cmd + e_v
    omega = omega_cmd + e_w
    phi = x[IDX_THETA] + 0.5 * omega * dt
    out = np.empty(STATE_DIM)
    out[IDX_PX] = x[IDX_PX] + v * dt * np.cos(phi)
    out[IDX_PY] = x[IDX_PY] + v * dt * np.sin(phi)
    out[IDX_THETA] = x[IDX_THETA] + omega * dt
    out[IDX_EV] = e_v
    out[IDX_EW] = e_w
    return out


def motion_jacobians(x: np.ndarray, v_cmd: float, omega_cmd: float, dt: float, rho: float):
    v = v_cmd + rho * x[IDX_EV]
    omega = omega_cmd + rho * x[IDX_EW]
    phi = x[IDX_THETA] + 0.5 * omega * dt
    c, s = np.cos(phi), np.sin(phi)
    d = v * dt
    F = np.eye(STATE_DIM)
    F[IDX_PX, IDX_THETA] = -d * s
    F[IDX_PY, IDX_THETA] = d * c
    F[IDX_PX, IDX_EV] = rho * dt * c
    F[IDX_PY, IDX_EV] = rho * dt * s
    F[IDX_PX, IDX_EW] = -d * s * 0.5 * rho * dt
    F[IDX_PY, IDX_EW] = d * c * 0.5 * rho * dt
    F[IDX_THETA, IDX_EW] = rho * dt
    F[IDX_EV, IDX_EV] = rho
    F[IDX_EW, IDX_EW] = rho
    G = np.zeros((STATE_DIM, 2))
    G[IDX_PX, 0] = dt * c
    G[IDX_PY, 0] = dt * s
    G[IDX_PX, 1] = -d * s * 0.5 * dt
    G[IDX_PY, 1] = d * c * 0.5 * dt
    G[IDX_THETA, 1] = dt
    G[IDX_EV, 0] = 1.0
    G[IDX_EW, 1] = 1.0
    return F, G


def encoder_measurement(x: np.ndarray, v_cmd: float, dt: float):
    H = np.zeros((1, STATE_DIM))
    H[0, IDX_EV] = dt
    return np.array([(v_cmd + x[IDX_EV]) * dt]), H


def imu_measurement(x: np.ndarray, omega_cmd: float):
    H = np.zeros((1, STATE_DIM))
    H[0, IDX_EW] = 1.0
    return np.array([omega_cmd + x[IDX_EW]]), H


def ultrasonic_measurement(x: np.ndarray, arena: Arena = ARENA):
    geom: RangeGeometry = forward_range(x[IDX_PX], x[IDX_PY], x[IDX_THETA], arena)
    H = np.zeros((1, STATE_DIM))
    H[0, :3] = geom.jacobian
    return geom, np.array([geom.range_m]), H


def camera_measurement(x: np.ndarray):
    H = np.zeros((2, STATE_DIM))
    H[0, IDX_PX] = 1.0
    H[1, IDX_PY] = 1.0
    return x[[IDX_PX, IDX_PY]].copy(), H
