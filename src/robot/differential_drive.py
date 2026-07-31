"""
Differential-drive robot kinematic model.
Propagates robot state given linear and angular velocity commands.
"""
import numpy as np
from .state import RobotState


class DifferentialDrive:
    """
    Differential-drive robot kinematic model.

    State: x = [px, py, theta]
    Control: u = [v, omega]  (linear velocity m/s, angular velocity rad/s)

    Motion equations (discrete):
        px_k   = px_{k-1}   + v * dt * cos(theta_{k-1})
        py_k   = py_{k-1}   + v * dt * sin(theta_{k-1})
        theta_k = theta_{k-1} + omega * dt

    Process noise models wheel slip and actuator uncertainty.
    """

    def __init__(self, dt: float = 0.05, process_noise_std: float = 0.02):
        """
        Args:
            dt: Simulation timestep in seconds.
            process_noise_std: Standard deviation of process noise (m / rad).
        """
        self.dt = dt
        self.process_noise_std = process_noise_std

        # Process noise covariance matrix Q
        q = process_noise_std ** 2
        self.Q = np.diag([q * 0.5, q * 0.5, q * 0.1])

    def predict(
        self,
        state: np.ndarray,
        v: float,
        omega: float,
        add_noise: bool = True,
    ) -> np.ndarray:
        """
        Propagate state forward by one timestep.

        Args:
            state: Current state vector [px, py, theta].
            v: Linear velocity (m/s).
            omega: Angular velocity (rad/s).
            add_noise: If True, add process noise.

        Returns:
            Predicted next state vector.
        """
        px, py, theta = state

        dx = v * self.dt * np.cos(theta)
        dy = v * self.dt * np.sin(theta)
        dtheta = omega * self.dt

        noise = np.zeros(3)
        if add_noise:
            noise = np.random.multivariate_normal(np.zeros(3), self.Q)

        new_state = np.array([
            px + dx + noise[0],
            py + dy + noise[1],
            theta + dtheta + noise[2],
        ])
        return new_state

    def jacobian_F(self, state: np.ndarray, v: float) -> np.ndarray:
        """
        Compute Jacobian of motion model with respect to state.
        Used in EKF covariance prediction.

        Args:
            state: Current state vector [px, py, theta].
            v: Linear velocity (m/s).

        Returns:
            3x3 Jacobian matrix F.
        """
        _, _, theta = state
        F = np.eye(3)
        F[0, 2] = -v * self.dt * np.sin(theta)
        F[1, 2] = v * self.dt * np.cos(theta)
        return F

    @property
    def state_dim(self) -> int:
        return 3
