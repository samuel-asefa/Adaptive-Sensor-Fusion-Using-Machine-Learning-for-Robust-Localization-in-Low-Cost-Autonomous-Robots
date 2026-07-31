"""
Innovation-based Adaptive Extended Kalman Filter.

Adapts measurement covariance based on measurement residuals.
Uses the approach:
    R_k = R_{k-1} + gamma * (r_k * r_k^T - S_k)

where r_k = innovation, S_k = innovation covariance, gamma = learning rate.

This represents the classical adaptive EKF baseline.
"""
import numpy as np
from .ekf import ExtendedKalmanFilter


class AdaptiveEKF(ExtendedKalmanFilter):
    """
    Innovation-based adaptive EKF that adjusts R matrices online.

    Each sensor has a sliding window of innovations used to
    estimate the current measurement covariance.
    """

    WINDOW = 15          # Samples used for covariance estimation
    GAMMA = 0.08         # Adaptation rate
    R_MIN_SCALE = 0.2    # Minimum scale factor relative to base R
    R_MAX_SCALE = 20.0   # Maximum scale factor

    def __init__(self, **ekf_kwargs):
        super().__init__(**ekf_kwargs)

        # Innovation history per sensor
        self._innovations = {
            "encoder": [],
            "imu": [],
            "ultrasonic": [],
            "camera_x": [],
            "camera_y": [],
        }

        # Adaptive R values (start at base values)
        self.R_enc_adaptive = self.R_encoder
        self.R_imu_adaptive = self.R_imu
        self.R_ult_adaptive = self.R_ultrasonic
        self.R_cam_adaptive = self.R_camera

    def _adapt_scalar_R(self, sensor_key: str, innovation: float, base_R: float) -> float:
        """
        Adapt a scalar measurement covariance using innovation statistics.

        Args:
            sensor_key: Key into innovation history dict.
            innovation: Latest measurement innovation.
            base_R: Base measurement covariance.

        Returns:
            Updated adaptive covariance value.
        """
        hist = self._innovations[sensor_key]
        hist.append(innovation)
        if len(hist) > self.WINDOW:
            hist.pop(0)

        if len(hist) < 3:
            return base_R

        # Estimate innovation variance from window
        innov_var = float(np.var(hist))

        # Adaptation step: move R toward innovation variance
        r_new = (1 - self.GAMMA) * base_R + self.GAMMA * innov_var

        # Clip to safe range
        r_new = np.clip(r_new, base_R * self.R_MIN_SCALE, base_R * self.R_MAX_SCALE)
        return float(r_new)

    def update_encoder(self, delta_s: float, v: float, dt: float, R_override: float = None) -> None:
        theta = self.state[2]
        H = np.zeros((1, 3))
        H[0, 0] = np.cos(theta)
        H[0, 1] = np.sin(theta)
        h = np.array([H[0, :] @ self.state])
        innovation = float(delta_s - h[0])
        self.R_enc_adaptive = self._adapt_scalar_R("encoder", innovation, self.R_encoder)
        super().update_encoder(delta_s, v, dt, R_override=self.R_enc_adaptive)

    def update_imu(self, omega_measured: float, omega_cmd: float, dt: float, R_override: float = None) -> None:
        innovation = (omega_measured - omega_cmd) * dt
        self.R_imu_adaptive = self._adapt_scalar_R("imu", innovation, self.R_imu)
        super().update_imu(omega_measured, omega_cmd, dt, R_override=self.R_imu_adaptive)

    def update_ultrasonic(self, distance_measured: float, true_distance: float, R_override: float = None) -> None:
        predicted_dist = np.sqrt(self.state[0]**2 + self.state[1]**2)
        innovation = distance_measured - predicted_dist
        self.R_ult_adaptive = self._adapt_scalar_R("ultrasonic", innovation, self.R_ultrasonic)
        super().update_ultrasonic(distance_measured, true_distance, R_override=self.R_ult_adaptive)

    def update_camera(self, px_measured: float, py_measured: float, R_override: float = None) -> None:
        innov_x = px_measured - self.state[0]
        innov_y = py_measured - self.state[1]
        r_x = self._adapt_scalar_R("camera_x", innov_x, self.R_camera)
        r_y = self._adapt_scalar_R("camera_y", innov_y, self.R_camera)
        self.R_cam_adaptive = (r_x + r_y) / 2.0
        super().update_camera(px_measured, py_measured, R_override=self.R_cam_adaptive)
