"""
ML-Adaptive EKF: Proposed method combining EKF with neural confidence estimation.

Uses a trained MLP to predict per-sensor confidence c_i ∈ [0,1].
Adapts measurement covariance via:
    R_i_adaptive = R_i_base / (c_i + epsilon)

Low confidence → high R → reduced sensor influence in EKF update.
"""
import numpy as np
import torch
from .ekf import ExtendedKalmanFilter
from ..ml.confidence_net import ConfidenceNet
from ..ml.features import FeatureExtractor

EPSILON = 1e-3          # Prevents division by zero
MAX_COVARIANCE_SCALE = 50.0   # Limits maximum R inflation


class MLAdaptiveFusion(ExtendedKalmanFilter):
    """
    Proposed adaptive sensor fusion method.

    Wraps a standard EKF with ML-predicted confidence values
    that dynamically rescale measurement covariance matrices.
    """

    def __init__(self, model: ConfidenceNet, feature_extractor: FeatureExtractor, **ekf_kwargs):
        """
        Args:
            model: Trained ConfidenceNet model.
            feature_extractor: Feature extraction helper.
            **ekf_kwargs: Arguments passed to ExtendedKalmanFilter.
        """
        super().__init__(**ekf_kwargs)
        self.model = model
        self.model.eval()
        self.feature_extractor = feature_extractor

        # Store latest confidence estimates for logging/visualisation
        self.last_confidences = np.array([1.0, 1.0, 1.0, 1.0])

        # Recent measurement history for feature extraction
        self._history = {
            "encoder_ds": [],
            "imu_omega": [],
            "ult_dist": [],
            "cam_px": [],
            "cam_py": [],
        }

    def predict_confidences(
        self,
        encoder_ds: float,
        imu_omega: float,
        ult_dist: float,
        cam_px: float,
        cam_py: float,
        cam_valid: bool,
        v: float,
        lighting: float,
        occlusion: float,
    ) -> np.ndarray:
        """
        Predict sensor confidence values from current measurements.

        Returns:
            Array of 4 confidence values: [encoder, imu, ultrasonic, camera].
        """
        # Build feature vector
        features = self.feature_extractor.extract(
            encoder_ds=encoder_ds,
            imu_omega=imu_omega,
            ult_dist=ult_dist,
            cam_px=cam_px if cam_valid else 0.0,
            cam_py=cam_py if cam_valid else 0.0,
            cam_valid=float(cam_valid),
            v=v,
            lighting=lighting,
            occlusion=occlusion,
            state=self.state,
            P=self.P,
            history=self._history,
        )

        # Update measurement history
        self._history["encoder_ds"].append(encoder_ds)
        self._history["imu_omega"].append(imu_omega)
        self._history["ult_dist"].append(ult_dist)
        self._history["cam_px"].append(cam_px if cam_valid else float(self.state[0]))
        self._history["cam_py"].append(cam_py if cam_valid else float(self.state[1]))
        for k in self._history:
            if len(self._history[k]) > 20:
                self._history[k].pop(0)

        with torch.no_grad():
            x_tensor = torch.FloatTensor(features).unsqueeze(0)
            confidences = self.model(x_tensor).squeeze().numpy()

        # Force camera confidence low if measurement is invalid
        if not cam_valid:
            confidences[3] = EPSILON

        self.last_confidences = np.clip(confidences, EPSILON, 1.0)
        return self.last_confidences

    def _adaptive_R(self, base_R: float, confidence: float) -> float:
        """Scale measurement variance by inverse of confidence."""
        c = max(confidence, EPSILON)
        scale = 1.0 / c
        scale = min(scale, MAX_COVARIANCE_SCALE)
        return base_R * scale

    def update_encoder(self, delta_s: float, v: float, dt: float, confidence: float = 1.0) -> None:
        r = self._adaptive_R(self.R_encoder, confidence)
        super().update_encoder(delta_s, v, dt, R_override=r)

    def update_imu(self, omega_measured: float, omega_cmd: float, dt: float, confidence: float = 1.0) -> None:
        r = self._adaptive_R(self.R_imu, confidence)
        super().update_imu(omega_measured, omega_cmd, dt, R_override=r)

    def update_ultrasonic(self, distance_measured: float, true_distance: float, confidence: float = 1.0) -> None:
        r = self._adaptive_R(self.R_ultrasonic, confidence)
        super().update_ultrasonic(distance_measured, true_distance, R_override=r)

    def update_camera(self, px_measured: float, py_measured: float, confidence: float = 1.0) -> None:
        r = self._adaptive_R(self.R_camera, confidence)
        super().update_camera(px_measured, py_measured, R_override=r)
