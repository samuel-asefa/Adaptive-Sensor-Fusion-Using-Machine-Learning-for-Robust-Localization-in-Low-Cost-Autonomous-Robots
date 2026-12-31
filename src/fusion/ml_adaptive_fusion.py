import numpy as np
import torch

from .ekf import ExtendedKalmanFilter
from .models import SENSOR_DIM, SENSORS, NoiseParams
from ..ml.confidence_net import ConfidenceNet
from ..ml.features import FeatureExtractor

EPSILON = 1e-3
MAX_COVARIANCE_SCALE = 50.0
_SENSOR_INDEX = {s: i for i, s in enumerate(SENSORS)}


class MLAdaptiveFusion(ExtendedKalmanFilter):
    def __init__(self, model: ConfidenceNet, feature_extractor: FeatureExtractor, noise: NoiseParams,
                 initial_pose: np.ndarray, **kwargs):
        super().__init__(noise, initial_pose, **kwargs)
        self.model = model
        self.model.eval()
        self.feature_extractor = feature_extractor
        self.feature_extractor.reset()
        self.last_confidences = np.ones(4)
        self.last_features = None

    def predict_confidences(self, normalized_features: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            out = self.model(torch.from_numpy(np.ascontiguousarray(normalized_features, dtype=np.float32)[None, :]))
        return out[0].double().numpy()

    def before_updates(self, meas) -> None:
        raw, normalized = self.feature_extractor.compute(meas, self.state, self.P)
        self.last_features = raw
        self.last_confidences = self.predict_confidences(normalized)

    def covariance_scale(self, sensor: str) -> float:
        c = max(float(self.last_confidences[_SENSOR_INDEX[sensor]]), EPSILON)
        return min(1.0 / c, MAX_COVARIANCE_SCALE)

    def measurement_R(self, sensor: str, innovation: np.ndarray, HPHt: np.ndarray) -> np.ndarray:
        return np.eye(SENSOR_DIM[sensor]) * self.noise.base_R(sensor) * self.covariance_scale(sensor)
