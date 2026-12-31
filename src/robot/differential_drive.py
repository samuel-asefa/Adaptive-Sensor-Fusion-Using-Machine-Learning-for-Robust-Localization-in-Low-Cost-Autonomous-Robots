from dataclasses import dataclass

import numpy as np


def wrap_angle(angle):
    return np.mod(np.asarray(angle, dtype=float) + np.pi, 2.0 * np.pi) - np.pi


def integrate_pose(pose, delta_s: float, delta_theta: float) -> np.ndarray:
    px, py, theta = pose
    phi = theta + 0.5 * delta_theta
    return np.array([
        px + delta_s * np.cos(phi),
        py + delta_s * np.sin(phi),
        float(wrap_angle(theta + delta_theta)),
    ])


@dataclass(frozen=True)
class ActuatorParams:
    tau_s: float = 1.0
    sigma_v: float = 0.03
    sigma_omega: float = 0.05

    def rho(self, dt: float) -> float:
        return float(np.exp(-dt / self.tau_s))

    def to_dict(self) -> dict:
        return {"tau_s": self.tau_s, "sigma_v": self.sigma_v, "sigma_omega": self.sigma_omega}


class DifferentialDrive:
    def __init__(self, dt: float = 0.05, actuator: ActuatorParams = ActuatorParams(), rng: np.random.Generator = None):
        self.dt = dt
        self.actuator = actuator
        self._rng = rng if rng is not None else np.random.default_rng()
        self._rho = actuator.rho(dt)
        self.e_v = float(self._rng.normal(0.0, actuator.sigma_v))
        self.e_omega = float(self._rng.normal(0.0, actuator.sigma_omega))

    def step(self, pose: np.ndarray, v_cmd: float, omega_cmd: float):
        innov = np.sqrt(1.0 - self._rho ** 2)
        n_v, n_w = self._rng.normal(0.0, 1.0, size=2)
        self.e_v = self._rho * self.e_v + innov * self.actuator.sigma_v * n_v
        self.e_omega = self._rho * self.e_omega + innov * self.actuator.sigma_omega * n_w
        v_actual = v_cmd + self.e_v
        omega_actual = omega_cmd + self.e_omega
        new_pose = integrate_pose(pose, v_actual * self.dt, omega_actual * self.dt)
        return new_pose, v_actual, omega_actual

    @property
    def state_dim(self) -> int:
        return 3
