"""
Wheel encoder sensor model with realistic slip simulation.

Measures linear displacement Δs per timestep.
Failure mode: wheel slip reduces effective movement measurement.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class EncoderMeasurement:
    delta_s: float          # Measured displacement (m)
    delta_s_true: float     # True displacement (m)
    slip_magnitude: float   # Slip fraction [0, 1]
    is_valid: bool = True


class WheelEncoder:
    """
    Wheel encoder model for a differential-drive robot.

    Normal operation:
        z_e = Δs + b_e + n_e
        n_e ~ N(0, σ_e²)

    Slip condition:
        Δs_actual = (1 - λ) * Δs    where λ ∈ [0, 0.3] is slip magnitude
    """

    # Base noise parameters
    SIGMA_NORMAL = 0.005          # m — normal operation noise std
    SIGMA_DEGRADED = 0.020        # m — degraded operation noise std
    BIAS_STD = 0.001              # m — encoder bias std
    SLIP_MAX = 0.30               # Maximum slip fraction
    SLIP_PROBABILITY_NORMAL = 0.02
    SLIP_PROBABILITY_DEGRADED = 0.15

    def __init__(self, noise_std: float = None, seed: int = None):
        self._rng = np.random.RandomState(seed)
        self.noise_std = noise_std if noise_std is not None else self.SIGMA_NORMAL
        self.bias = self._rng.normal(0, self.BIAS_STD)
        self._slip_active = False
        self._slip_lambda = 0.0

    def measure(
        self,
        v: float,
        dt: float,
        slip_prob: float = None,
        noise_std: float = None,
    ) -> EncoderMeasurement:
        """
        Generate an encoder measurement.

        Args:
            v: True linear velocity (m/s).
            dt: Timestep (s).
            slip_prob: Probability of wheel slip occurring this step.
            noise_std: Override noise level (for degradation scenarios).

        Returns:
            EncoderMeasurement with measured and true displacement.
        """
        sigma = noise_std if noise_std is not None else self.noise_std
        if slip_prob is None:
            slip_prob = self.SLIP_PROBABILITY_NORMAL

        true_ds = v * dt

        # Determine if slip occurs
        if self._rng.random() < slip_prob:
            self._slip_lambda = self._rng.uniform(0.05, self.SLIP_MAX)
            self._slip_active = True
        else:
            self._slip_lambda = max(0.0, self._slip_lambda * 0.8)  # decay
            self._slip_active = self._slip_lambda > 0.01

        # Apply slip to effective displacement
        effective_ds = (1.0 - self._slip_lambda) * true_ds

        # Add bias and Gaussian noise
        noise = self._rng.normal(0, sigma)
        measured_ds = effective_ds + self.bias + noise

        return EncoderMeasurement(
            delta_s=measured_ds,
            delta_s_true=true_ds,
            slip_magnitude=self._slip_lambda,
            is_valid=True,
        )

    @property
    def base_covariance(self) -> float:
        """Return base measurement variance (σ²)."""
        return self.SIGMA_NORMAL ** 2

    def reset(self):
        self._slip_active = False
        self._slip_lambda = 0.0
