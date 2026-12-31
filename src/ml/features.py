from collections import deque
from dataclasses import dataclass

import numpy as np

from ..geometry import forward_range
from ..sensors.camera import CameraSensor

FEATURE_SCHEMA_VERSION = "2.0"
FEATURE_NAMES = (
    "encoder_cmd_residual", "imu_cmd_residual", "ultrasonic_residual",
    "camera_residual_x", "camera_residual_y", "camera_valid", "commanded_speed",
    "position_std", "camera_feature_fraction", "ultrasonic_usable",
    "encoder_residual_ms", "imu_residual_ms",
)
FEATURE_UNITS = (
    "m", "rad/s", "m", "m", "m", "-", "m/s", "m", "-", "-", "m^2", "(rad/s)^2",
)
HISTORY_WINDOW = 20
CLIP_VALUE = 5.0
MIN_SCALE = 1e-6


@dataclass
class Normalizer:
    mean: np.ndarray
    scale: np.ndarray
    clip: float = CLIP_VALUE

    @classmethod
    def fit(cls, raw: np.ndarray) -> "Normalizer":
        raw = np.asarray(raw, dtype=np.float64)
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        scale = np.where(std < MIN_SCALE, 1.0, std)
        return cls(mean=mean, scale=scale)

    def apply(self, raw: np.ndarray) -> np.ndarray:
        z = (np.asarray(raw, dtype=np.float64) - self.mean) / self.scale
        return np.clip(z, -self.clip, self.clip).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": [float(v) for v in self.mean], "scale": [float(v) for v in self.scale], "clip": float(self.clip)}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls(mean=np.asarray(d["mean"], dtype=np.float64), scale=np.asarray(d["scale"], dtype=np.float64),
                   clip=float(d["clip"]))


def schema_dict() -> dict:
    return {
        "version": FEATURE_SCHEMA_VERSION,
        "names": list(FEATURE_NAMES),
        "units": list(FEATURE_UNITS),
        "history_window": HISTORY_WINDOW,
        "clip": CLIP_VALUE,
        "min_scale": MIN_SCALE,
    }


class FeatureExtractor:
    FEATURE_DIM = 12

    def __init__(self, normalizer: Normalizer = None, window: int = HISTORY_WINDOW):
        self.normalizer = normalizer
        self.window = window
        self.reset()

    def reset(self) -> None:
        self._enc = deque(maxlen=self.window)
        self._imu = deque(maxlen=self.window)

    def compute(self, meas, x_prior: np.ndarray, P_prior: np.ndarray):
        enc_res = meas.encoder_ds - meas.v_cmd * meas.dt
        imu_res = meas.gyro_omega - meas.omega_cmd
        self._enc.append(enc_res)
        self._imu.append(imu_res)

        us_res, us_usable = 0.0, 0.0
        if meas.us_valid:
            geom = forward_range(x_prior[0], x_prior[1], x_prior[2])
            if geom.valid:
                us_res = abs(meas.us_range - geom.range_m)
                us_usable = 1.0

        cam_res_x, cam_res_y, cam_v = 0.0, 0.0, 0.0
        if meas.cam_valid:
            cam_res_x = abs(meas.cam_px - x_prior[0])
            cam_res_y = abs(meas.cam_py - x_prior[1])
            cam_v = 1.0

        raw = np.array([
            abs(enc_res),
            abs(imu_res),
            us_res,
            cam_res_x,
            cam_res_y,
            cam_v,
            abs(meas.v_cmd),
            float(np.sqrt(max(P_prior[0, 0] + P_prior[1, 1], 0.0))),
            float(np.clip(meas.cam_features / CameraSensor.F_MAX, 0.0, 1.0)),
            us_usable,
            float(np.mean(np.square(self._enc))),
            float(np.mean(np.square(self._imu))),
        ], dtype=np.float64)
        normalized = None if self.normalizer is None else self.normalizer.apply(raw)
        return raw, normalized
