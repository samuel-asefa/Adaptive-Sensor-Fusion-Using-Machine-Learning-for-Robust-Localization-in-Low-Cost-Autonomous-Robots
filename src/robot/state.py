import numpy as np


class RobotState:
    def __init__(self, px: float = 0.0, py: float = 0.0, theta: float = 0.0):
        self.px = px
        self.py = py
        self.theta = theta

    @property
    def vector(self) -> np.ndarray:
        return np.array([self.px, self.py, self.theta])

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> "RobotState":
        return cls(float(vec[0]), float(vec[1]), float(vec[2]))

    def __repr__(self):
        return f"RobotState(px={self.px:.3f}, py={self.py:.3f}, theta={np.degrees(self.theta):.2f}°)"


INITIAL_POSITION_STD = 0.05
INITIAL_HEADING_STD = 0.035
