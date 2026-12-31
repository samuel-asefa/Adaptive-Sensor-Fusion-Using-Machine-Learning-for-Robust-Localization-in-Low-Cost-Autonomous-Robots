import numpy as np
from dataclasses import dataclass

from ..geometry import RANGE_LIMITS, RangeGeometry


@dataclass
class UltrasonicMeasurement:
    distance_measured: float
    distance_true: float
    reflection_error: float
    is_valid: bool = True
    status: str = "ok"


class UltrasonicSensor:
    SIGMA_NORMAL = 0.03
    SIGMA_DEGRADED = 0.08
    REFLECTION_PROB_NORMAL = 0.03
    REFLECTION_PROB_DEGRADED = 0.20
    REFLECTION_MAGNITUDE_MIN = 0.1
    REFLECTION_MAGNITUDE_MAX = 0.6
    MAX_RANGE = RANGE_LIMITS.max_range
    MIN_RANGE = RANGE_LIMITS.min_range

    def __init__(self, rng: np.random.Generator, noise_std: float = None):
        self._rng = rng
        self.noise_std = noise_std if noise_std is not None else self.SIGMA_NORMAL

    def measure(self, geometry: RangeGeometry, reflection_prob: float, noise_std: float = None) -> UltrasonicMeasurement:
        sigma = self.noise_std if noise_std is None else noise_std
        noise = self._rng.normal(0.0, 1.0)
        u = self._rng.random()
        magnitude = self._rng.uniform(self.REFLECTION_MAGNITUDE_MIN, self.REFLECTION_MAGNITUDE_MAX)
        sign = 1.0 if self._rng.random() < 0.5 else -1.0
        reflection = sign * magnitude if u < reflection_prob else 0.0
        true_range = geometry.range_m if geometry.valid else float("nan")
        if not geometry.valid:
            return UltrasonicMeasurement(float("nan"), true_range, reflection, False, geometry.reason)
        measured = geometry.range_m + sigma * noise + reflection
        if measured < self.MIN_RANGE or measured > self.MAX_RANGE:
            return UltrasonicMeasurement(float("nan"), true_range, reflection, False, "return_out_of_range")
        return UltrasonicMeasurement(float(measured), true_range, reflection, True, "ok")
