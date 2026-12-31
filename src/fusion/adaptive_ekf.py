import numpy as np

from .ekf import ExtendedKalmanFilter
from .models import SENSOR_DIM, SENSORS, NoiseParams


class AdaptiveEKF(ExtendedKalmanFilter):
    GAMMA = 0.08
    R_MIN_SCALE = 0.2
    R_MAX_SCALE = 20.0

    def __init__(self, noise: NoiseParams, initial_pose: np.ndarray, **kwargs):
        super().__init__(noise, initial_pose, **kwargs)
        self.R_adaptive = {s: np.full(SENSOR_DIM[s], noise.base_R(s)) for s in SENSORS}

    def measurement_R(self, sensor: str, innovation: np.ndarray, HPHt: np.ndarray) -> np.ndarray:
        base = self.noise.base_R(sensor)
        r_prev = self.R_adaptive[sensor]
        r_new = (1.0 - self.GAMMA) * r_prev + self.GAMMA * (innovation ** 2 - np.diag(HPHt))
        r_new = np.clip(r_new, base * self.R_MIN_SCALE, base * self.R_MAX_SCALE)
        self.R_adaptive[sensor] = r_new
        return np.diag(r_new)
