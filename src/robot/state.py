"""
State representation for differential-drive robot.
State vector: [px, py, theta]
"""
import numpy as np


class RobotState:
    """Represents the full state of a differential-drive robot."""

    def __init__(self, px: float = 0.0, py: float = 0.0, theta: float = 0.0):
        self.px = px
        self.py = py
        self.theta = theta

    @property
    def vector(self) -> np.ndarray:
        """Return state as column vector [px, py, theta]."""
        return np.array([self.px, self.py, self.theta])

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "RobotState":
        return cls(float(vec[0]), float(vec[1]), float(vec[2]))

    def __repr__(self):
        return f"RobotState(px={self.px:.3f}, py={self.py:.3f}, theta={np.degrees(self.theta):.2f}°)"
