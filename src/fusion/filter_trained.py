import json
from pathlib import Path

import numpy as np

from .ekf import ExtendedKalmanFilter
from .models import SENSOR_DIM, SENSORS, NoiseParams
from ..ml.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, FeatureExtractor, Normalizer
from ..sensors.camera import CameraSensor

_INDEX = {s: i for i, s in enumerate(SENSORS)}
FORMAT = "filter_trained_covariance_v1"


class CovariancePolicy:
    def __init__(self, layers, log_scale_min: float, log_scale_max: float, normalizer: Normalizer):
        self.layers = [(np.asarray(l["weight"], dtype=np.float64), np.asarray(l["bias"], dtype=np.float64)) for l in layers]
        self.lo, self.hi = float(log_scale_min), float(log_scale_max)
        self.normalizer = normalizer

    def log_scales(self, raw: np.ndarray) -> np.ndarray:
        n = self.normalizer
        h = np.clip((raw - n.mean) / n.scale, -n.clip, n.clip)
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return np.clip(h, self.lo, self.hi)


class ConstantPolicy:
    def __init__(self, log_scales):
        self.values = np.asarray(log_scales, dtype=np.float64)

    def log_scales(self, raw: np.ndarray) -> np.ndarray:
        return self.values


class FilterTrainedFusion(ExtendedKalmanFilter):
    def __init__(self, policy, noise: NoiseParams, initial_pose: np.ndarray, **kwargs):
        super().__init__(noise, initial_pose, **kwargs)
        self.policy = policy
        self.feature_extractor = FeatureExtractor()
        self.last_features = None
        self.scales = np.ones(4)

    def before_updates(self, meas) -> None:
        self.last_features, _ = self.feature_extractor.compute(meas, self.state, self.P)
        self.scales = np.exp(self.policy.log_scales(self.last_features))

    def measurement_R(self, sensor: str, innovation: np.ndarray, HPHt: np.ndarray) -> np.ndarray:
        return np.eye(SENSOR_DIM[sensor]) * self.noise.base_R(sensor) * self.scales[_INDEX[sensor]]


class CameraRuleEKF(ExtendedKalmanFilter):
    def before_updates(self, meas) -> None:
        ratio = min(meas.cam_features / CameraSensor.F_MAX, 1.0)
        self._camera_var = (CameraSensor.SIGMA_BASE + (CameraSensor.SIGMA_POOR - CameraSensor.SIGMA_BASE) * (1.0 - ratio)) ** 2

    def measurement_R(self, sensor: str, innovation: np.ndarray, HPHt: np.ndarray) -> np.ndarray:
        if sensor == "camera":
            return np.eye(2) * self._camera_var
        return super().measurement_R(sensor, innovation, HPHt)


def load_policies(path) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("format") != FORMAT or d["feature_schema"]["version"] != FEATURE_SCHEMA_VERSION or tuple(
            d["feature_schema"]["names"]) != FEATURE_NAMES:
        raise ValueError(f"{path} does not match the current feature schema")
    normalizer = Normalizer.from_dict(d["normalizer"])
    return {
        "networks": {r["seed"]: CovariancePolicy(r["layers"], d["log_scale_min"], d["log_scale_max"], normalizer)
                     for r in d["runs"]},
        "selected_seed": d["selected_seed"],
        "tuned": ConstantPolicy(d["tuned_constants"]["log_scales"]),
        "meta": d,
    }
