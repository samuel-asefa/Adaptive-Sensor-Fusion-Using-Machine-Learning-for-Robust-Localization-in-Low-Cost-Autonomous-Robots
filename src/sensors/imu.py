"""
IMU sensor model with gyroscope bias drift.

Measures angular velocity ω.
Failure mode: bias drift causes heading estimate to diverge over time.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class IMUMeasurement:
    omega_measured: float    # Measured angular velocity (rad/s)
    omega_true: float        # True angular velocity (rad/s)
    bias: float              # Current gyro bias (rad/s)
    is_valid: bool = True


class IMUSensor:
    """
    Inertial Measurement Unit model for gyroscope measurements.

    Normal operation:
        z_imu = ω + b + n
        n ~ N(0, σ²)

    Bias drift (random walk):
        b_k = b_{k-1} + w_b
        w_b ~ N(0, σ_b²)
    """

    SIGMA_NORMAL = 0.005         # rad/s — noise std
    SIGMA_DEGRADED = 0.03        # rad/s — degraded noise std
    SIGMA_BIAS_WALK = 0.0005     # rad/s per step — bias walk std
    SIGMA_BIAS_WALK_DRIFT = 0.005  # rad/s per step — severe drift std
    INITIAL_BIAS_STD = 0.001     # rad/s — initial bias uncertainty

    def __init__(self, noise_std: float = None, seed: int = None):
        self._rng = np.random.RandomState(seed)
        self.noise_std = noise_std if noise_std is not None else self.SIGMA_NORMAL
        self.bias = self._rng.normal(0, self.INITIAL_BIAS_STD)
        self._drift_active = False

    def measure(
        self,
        omega: float,
        bias_walk_std: float = None,
        noise_std: float = None,
        drift_active: bool = False,
    ) -> IMUMeasurement:
        """
        Generate an IMU angular velocity measurement.

        Args:
            omega: True angular velocity (rad/s).
            bias_walk_std: Override bias random walk std (for drift simulation).
            noise_std: Override noise level.
            drift_active: If True, apply severe bias drift.

        Returns:
            IMUMeasurement with measured omega and current bias.
        """
        sigma = noise_std if noise_std is not None else self.noise_std

        if drift_active:
            bw_std = self.SIGMA_BIAS_WALK_DRIFT
        else:
            bw_std = bias_walk_std if bias_walk_std is not None else self.SIGMA_BIAS_WALK

        # Update bias via random walk
        self.bias += self._rng.normal(0, bw_std)
        # Clip bias to physically plausible range
        self.bias = np.clip(self.bias, -0.5, 0.5)

        # Add noise to measurement
        noise = self._rng.normal(0, sigma)
        measured_omega = omega + self.bias + noise

        return IMUMeasurement(
            omega_measured=measured_omega,
            omega_true=omega,
            bias=self.bias,
            is_valid=True,
        )

    @property
    def base_covariance(self) -> float:
        return self.SIGMA_NORMAL ** 2

    def reset(self):
        """Reset sensor state."""
        self.bias = self._rng.normal(0, self.INITIAL_BIAS_STD)
