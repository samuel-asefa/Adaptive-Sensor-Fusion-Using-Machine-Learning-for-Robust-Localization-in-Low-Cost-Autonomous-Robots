"""
Camera sensor model with feature availability and position correction.

Provides [px, py] landmark-based position estimate.
Reliability depends on:
  - lighting quality L ∈ [0, 1]
  - occlusion fraction O ∈ [0, 1]
  - number of visible features F

Failure mode: poor lighting or heavy occlusion → few features → high uncertainty.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class CameraMeasurement:
    px_measured: float      # Estimated x position (m)
    py_measured: float      # Estimated y position (m)
    feature_count: int      # Number of tracked visual features
    lighting: float         # Lighting quality [0, 1]
    occlusion: float        # Occlusion fraction [0, 1]
    confidence: float       # Raw measurement confidence [0, 1]
    is_valid: bool = True   # False if measurement is completely unavailable


class CameraSensor:
    """
    Camera-based landmark localisation sensor.

    Measurement model:
        z_c = h(px, py, θ) + n_c
        n_c ~ N(0, σ_c²)  with σ_c depending on feature availability

    Feature availability:
        F = F_max * L * (1 - O)
        where L = lighting, O = occlusion

    Measurement noise scales inversely with feature count.
    """

    SIGMA_BASE = 0.02            # m — noise at full features
    SIGMA_POOR = 0.20            # m — noise at minimal features
    F_MAX = 150                  # Maximum feature count
    F_MIN = 10                   # Minimum features for valid measurement
    SIGMA_MEAS = 0.05            # m — base position noise

    def __init__(self, noise_std: float = None, seed: int = None):
        self._rng = np.random.RandomState(seed)
        self.noise_std = noise_std if noise_std is not None else self.SIGMA_BASE

    def measure(
        self,
        px_true: float,
        py_true: float,
        lighting: float = 1.0,
        occlusion: float = 0.0,
        additional_noise_std: float = 0.0,
    ) -> CameraMeasurement:
        """
        Generate a camera position measurement.

        Args:
            px_true: True x position (m).
            py_true: True y position (m).
            lighting: Lighting quality [0=dark, 1=full light].
            occlusion: Fraction of view occluded [0=clear, 1=fully blocked].
            additional_noise_std: Extra noise for degradation scenarios.

        Returns:
            CameraMeasurement.
        """
        lighting = np.clip(lighting, 0.0, 1.0)
        occlusion = np.clip(occlusion, 0.0, 1.0)

        # Compute available feature count
        feature_count = int(self.F_MAX * lighting * (1.0 - occlusion))

        # Measurement validity
        if feature_count < self.F_MIN:
            # Insufficient features — return invalid measurement
            return CameraMeasurement(
                px_measured=px_true,
                py_measured=py_true,
                feature_count=feature_count,
                lighting=lighting,
                occlusion=occlusion,
                confidence=0.0,
                is_valid=False,
            )

        # Noise scales with inverse of normalised feature count
        feature_ratio = feature_count / self.F_MAX
        sigma = self.SIGMA_BASE + (self.SIGMA_POOR - self.SIGMA_BASE) * (1.0 - feature_ratio)
        sigma += additional_noise_std

        # Add position measurement noise
        noise_x = self._rng.normal(0, sigma)
        noise_y = self._rng.normal(0, sigma)

        measured_px = px_true + noise_x
        measured_py = py_true + noise_y

        confidence = feature_ratio * lighting * (1.0 - occlusion * 0.5)
        confidence = float(np.clip(confidence, 0.0, 1.0))

        return CameraMeasurement(
            px_measured=measured_px,
            py_measured=measured_py,
            feature_count=feature_count,
            lighting=lighting,
            occlusion=occlusion,
            confidence=confidence,
            is_valid=True,
        )

    def noise_from_features(self, feature_count: int) -> float:
        """Compute measurement noise std given feature count."""
        ratio = np.clip(feature_count / self.F_MAX, 0.0, 1.0)
        return self.SIGMA_BASE + (self.SIGMA_POOR - self.SIGMA_BASE) * (1.0 - ratio)

    @property
    def base_covariance(self) -> float:
        return self.SIGMA_BASE ** 2
