import numpy as np
from dataclasses import dataclass


@dataclass
class CameraMeasurement:
    px_measured: float
    py_measured: float
    feature_count: int
    noise_std: float
    is_valid: bool = True


class CameraSensor:
    SIGMA_BASE = 0.02
    SIGMA_POOR = 0.20
    F_MAX = 150
    F_MIN = 10

    def __init__(self, rng: np.random.Generator):
        self._rng = rng

    def measure(self, px_true: float, py_true: float, lighting: float = 1.0, occlusion: float = 0.0) -> CameraMeasurement:
        lighting = float(np.clip(lighting, 0.0, 1.0))
        occlusion = float(np.clip(occlusion, 0.0, 1.0))
        feature_count = int(self.F_MAX * lighting * (1.0 - occlusion))
        sigma = self.noise_from_features(feature_count)
        noise_x, noise_y = self._rng.normal(0.0, 1.0, size=2)
        if feature_count < self.F_MIN:
            return CameraMeasurement(float("nan"), float("nan"), feature_count, sigma, False)
        return CameraMeasurement(
            px_measured=float(px_true + sigma * noise_x),
            py_measured=float(py_true + sigma * noise_y),
            feature_count=feature_count,
            noise_std=sigma,
            is_valid=True,
        )

    def noise_from_features(self, feature_count: int) -> float:
        ratio = float(np.clip(feature_count / self.F_MAX, 0.0, 1.0))
        return self.SIGMA_BASE + (self.SIGMA_POOR - self.SIGMA_BASE) * (1.0 - ratio)
