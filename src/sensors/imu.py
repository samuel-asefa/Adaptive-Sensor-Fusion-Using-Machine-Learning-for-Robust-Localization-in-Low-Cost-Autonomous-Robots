import numpy as np
from dataclasses import dataclass


@dataclass
class IMUMeasurement:
    omega_measured: float
    omega_true: float
    bias: float
    is_valid: bool = True


class IMUSensor:
    SIGMA_NORMAL = 0.005
    SIGMA_DEGRADED = 0.03
    SIGMA_BIAS_WALK = 0.0005
    SIGMA_BIAS_WALK_DRIFT = 0.005
    INITIAL_BIAS_STD = 0.001
    BIAS_LIMIT = 0.5

    def __init__(self, rng: np.random.Generator, noise_std: float = None):
        self._rng = rng
        self.noise_std = noise_std if noise_std is not None else self.SIGMA_NORMAL
        self.bias = float(self._rng.normal(0.0, self.INITIAL_BIAS_STD))

    def measure(self, omega_true: float, drift_active: bool = False, noise_std: float = None) -> IMUMeasurement:
        sigma = self.noise_std if noise_std is None else noise_std
        walk, noise = self._rng.normal(0.0, 1.0, size=2)
        walk_std = self.SIGMA_BIAS_WALK_DRIFT if drift_active else self.SIGMA_BIAS_WALK
        self.bias = float(np.clip(self.bias + walk_std * walk, -self.BIAS_LIMIT, self.BIAS_LIMIT))
        measured = omega_true + self.bias + sigma * noise
        return IMUMeasurement(
            omega_measured=float(measured),
            omega_true=float(omega_true),
            bias=self.bias,
            is_valid=True,
        )
