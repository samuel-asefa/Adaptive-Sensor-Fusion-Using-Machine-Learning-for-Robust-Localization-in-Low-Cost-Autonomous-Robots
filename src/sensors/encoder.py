import numpy as np
from dataclasses import dataclass


@dataclass
class EncoderMeasurement:
    delta_s: float
    delta_s_true: float
    slip_magnitude: float
    is_valid: bool = True


class WheelEncoder:
    SIGMA_NORMAL = 0.005
    SIGMA_DEGRADED = 0.020
    SCALE_ERROR_STD = 0.02
    SLIP_MIN = 0.05
    SLIP_MAX = 0.30
    SLIP_DECAY = 0.8
    SLIP_PROBABILITY_NORMAL = 0.02
    SLIP_PROBABILITY_DEGRADED = 0.15

    def __init__(self, rng: np.random.Generator, noise_std: float = None):
        self._rng = rng
        self.noise_std = noise_std if noise_std is not None else self.SIGMA_NORMAL
        self.scale_error = float(self._rng.normal(0.0, self.SCALE_ERROR_STD))
        self._slip_lambda = 0.0

    def measure(self, delta_s_true: float, slip_prob: float, noise_std: float = None) -> EncoderMeasurement:
        sigma = self.noise_std if noise_std is None else noise_std
        u = self._rng.random()
        new_lambda = self._rng.uniform(self.SLIP_MIN, self.SLIP_MAX)
        noise = self._rng.normal(0.0, 1.0)
        if u < slip_prob:
            self._slip_lambda = new_lambda
        else:
            self._slip_lambda *= self.SLIP_DECAY
        measured = (1.0 + self.scale_error) * (1.0 - self._slip_lambda) * delta_s_true + sigma * noise
        return EncoderMeasurement(
            delta_s=float(measured),
            delta_s_true=float(delta_s_true),
            slip_magnitude=float(self._slip_lambda),
            is_valid=True,
        )
