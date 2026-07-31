"""
Ultrasonic sensor model with reflection error simulation.

Measures distance to nearest obstacle.
Failure mode: acoustic reflections cause sporadic large measurement spikes.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class UltrasonicMeasurement:
    distance_measured: float    # Measured distance (m)
    distance_true: float        # True distance (m)
    reflection_error: float     # Additional error from reflection (m)
    is_valid: bool = True


class UltrasonicSensor:
    """
    Ultrasonic distance sensor model.

    Normal operation:
        z_u = d + n_u
        n_u ~ N(0, σ_u²)

    Reflection error:
        z_u = d + n_u + δ
        δ represents spurious reflection spike.
    """

    SIGMA_NORMAL = 0.03          # m — noise std
    SIGMA_DEGRADED = 0.08        # m — degraded noise std
    REFLECTION_PROB_NORMAL = 0.03
    REFLECTION_PROB_DEGRADED = 0.20
    REFLECTION_MAGNITUDE_MIN = 0.1   # m
    REFLECTION_MAGNITUDE_MAX = 0.6   # m
    MAX_RANGE = 4.0              # m — sensor maximum range
    MIN_RANGE = 0.02             # m — sensor minimum range

    def __init__(self, noise_std: float = None, seed: int = None):
        self._rng = np.random.RandomState(seed)
        self.noise_std = noise_std if noise_std is not None else self.SIGMA_NORMAL

    def measure(
        self,
        true_distance: float,
        reflection_prob: float = None,
        noise_std: float = None,
    ) -> UltrasonicMeasurement:
        """
        Generate an ultrasonic distance measurement.

        Args:
            true_distance: True distance to obstacle (m).
            reflection_prob: Probability of reflection error this step.
            noise_std: Override noise level.

        Returns:
            UltrasonicMeasurement.
        """
        sigma = noise_std if noise_std is not None else self.noise_std
        if reflection_prob is None:
            reflection_prob = self.REFLECTION_PROB_NORMAL

        # Clip true distance to sensor range
        true_distance = np.clip(true_distance, self.MIN_RANGE, self.MAX_RANGE)

        # Normal Gaussian noise
        noise = self._rng.normal(0, sigma)

        # Reflection error
        reflection = 0.0
        if self._rng.random() < reflection_prob:
            reflection = self._rng.uniform(
                self.REFLECTION_MAGNITUDE_MIN,
                self.REFLECTION_MAGNITUDE_MAX,
            )
            # Reflections can add or subtract distance
            reflection *= self._rng.choice([-1, 1])

        measured = true_distance + noise + reflection
        measured = np.clip(measured, self.MIN_RANGE, self.MAX_RANGE + 0.5)

        return UltrasonicMeasurement(
            distance_measured=measured,
            distance_true=true_distance,
            reflection_error=reflection,
            is_valid=True,
        )

    @property
    def base_covariance(self) -> float:
        return self.SIGMA_NORMAL ** 2
