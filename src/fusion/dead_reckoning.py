"""
Dead Reckoning baseline estimator.

Integrates only wheel encoder measurements to estimate position.
No correction step — error accumulates unboundedly over time.
"""
import numpy as np


class DeadReckoning:
    """
    Dead reckoning localisation using wheel odometry only.

    State: [px, py, theta]
    Updates via encoder displacement and IMU heading.
    """

    def __init__(self, initial_state: np.ndarray = None):
        if initial_state is None:
            initial_state = np.zeros(3)
        self.state = initial_state.copy().astype(float)
        self._update_times: list[float] = []

    def update(self, delta_s: float, omega: float, dt: float) -> np.ndarray:
        """
        Integrate motion to update state estimate.

        Args:
            delta_s: Encoder displacement measurement (m).
            omega: IMU angular velocity measurement (rad/s).
            dt: Timestep (s).

        Returns:
            Updated state [px, py, theta].
        """
        theta = self.state[2]
        self.state[0] += delta_s * np.cos(theta)
        self.state[1] += delta_s * np.sin(theta)
        self.state[2] += omega * dt
        return self.state.copy()

    def reset(self, state: np.ndarray = None):
        self.state = (state if state is not None else np.zeros(3)).astype(float)
