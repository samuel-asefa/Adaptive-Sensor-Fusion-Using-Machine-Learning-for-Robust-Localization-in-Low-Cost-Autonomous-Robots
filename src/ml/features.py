"""
Feature extraction for the confidence prediction network.

Computes a 12-dimensional feature vector from:
  1.  encoder_residual        — |encoder_ds - predicted_ds|
  2.  imu_residual            — |omega_measured - omega_cmd|
  3.  ultrasonic_residual     — |dist_measured - dist_predicted|
  4.  camera_residual_x       — |cam_px - state_px|
  5.  camera_residual_y       — |cam_py - state_py|
  6.  camera_valid            — 0 or 1
  7.  robot_velocity          — |v|
  8.  state_uncertainty       — trace(P) / 3 (mean diagonal)
  9.  lighting                — [0, 1]
 10.  occlusion               — [0, 1]
 11.  encoder_variance        — var of recent encoder history
 12.  imu_variance            — var of recent IMU history
"""
import numpy as np
from typing import Optional


class FeatureExtractor:
    """
    Extracts 12 normalised features for the confidence network.

    All features are clipped and normalized to improve training stability.
    """

    FEATURE_DIM = 12

    # Normalization statistics (set from training data or sensible priors)
    _mean = np.array([
        0.01, 0.01, 0.05, 0.02, 0.02,   # residuals
        0.7,                              # cam_valid (expected mostly valid)
        0.3,                              # robot velocity
        0.05,                             # state uncertainty
        0.8, 0.1,                         # lighting, occlusion
        1e-5, 1e-5,                       # variances
    ], dtype=np.float32)

    _std = np.array([
        0.05, 0.05, 0.15, 0.1, 0.1,
        0.45,
        0.2,
        0.1,
        0.2, 0.2,
        5e-5, 5e-5,
    ], dtype=np.float32)

    def extract(
        self,
        encoder_ds: float,
        imu_omega: float,
        ult_dist: float,
        cam_px: float,
        cam_py: float,
        cam_valid: float,
        v: float,
        lighting: float,
        occlusion: float,
        state: np.ndarray,
        P: np.ndarray,
        history: dict,
        omega_cmd: float = 0.0,
        predicted_ds: float = None,
    ) -> np.ndarray:
        """
        Extract 12 features for the confidence predictor.

        Args:
            encoder_ds: Current encoder displacement (m).
            imu_omega: IMU angular velocity (rad/s).
            ult_dist: Ultrasonic distance (m).
            cam_px/py: Camera position estimate.
            cam_valid: 1.0 if camera valid, 0.0 otherwise.
            v: Robot commanded linear velocity.
            lighting/occlusion: Environmental conditions.
            state: Current EKF state estimate [px, py, theta].
            P: Current EKF covariance (3x3).
            history: Dict of recent measurement lists.
            omega_cmd: Commanded angular velocity.
            predicted_ds: Predicted displacement (v*dt).

        Returns:
            Normalized 12-element feature vector.
        """
        if predicted_ds is None:
            predicted_ds = encoder_ds  # fallback

        px, py, theta = state

        # Feature 1: encoder residual
        enc_res = abs(encoder_ds - predicted_ds)

        # Feature 2: IMU residual
        imu_res = abs(imu_omega - omega_cmd)

        # Feature 3: ultrasonic residual
        predicted_dist = np.sqrt(px**2 + py**2) + 1e-6
        ult_res = abs(ult_dist - predicted_dist)

        # Features 4-5: camera residuals
        cam_res_x = abs(cam_px - px)
        cam_res_y = abs(cam_py - py)

        # Feature 6: camera valid flag
        cam_v = float(cam_valid)

        # Feature 7: robot speed
        robot_speed = abs(v)

        # Feature 8: state uncertainty (mean diagonal of P)
        state_unc = np.trace(P) / 3.0

        # Features 9-10: environment
        light = float(lighting)
        occ = float(occlusion)

        # Feature 11-12: variance of recent measurements
        enc_hist = history.get("encoder_ds", [encoder_ds])
        imu_hist = history.get("imu_omega", [imu_omega])
        enc_var = float(np.var(enc_hist)) if len(enc_hist) > 1 else 0.0
        imu_var = float(np.var(imu_hist)) if len(imu_hist) > 1 else 0.0

        raw = np.array([
            enc_res, imu_res, ult_res, cam_res_x, cam_res_y,
            cam_v, robot_speed, state_unc,
            light, occ,
            enc_var, imu_var,
        ], dtype=np.float32)

        # Normalize
        normalized = (raw - self._mean) / (self._std + 1e-8)
        return np.clip(normalized, -5.0, 5.0)

    @classmethod
    def from_statistics(cls, mean: np.ndarray, std: np.ndarray) -> "FeatureExtractor":
        """Create extractor with custom statistics from training data."""
        fe = cls()
        fe._mean = mean.astype(np.float32)
        fe._std = std.astype(np.float32)
        return fe
