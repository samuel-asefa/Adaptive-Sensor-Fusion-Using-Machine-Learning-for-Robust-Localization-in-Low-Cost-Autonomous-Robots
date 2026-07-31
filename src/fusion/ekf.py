"""
Standard Extended Kalman Filter for robot localization.

State: x = [px, py, theta]
Fuses: encoder displacement, IMU angular velocity, ultrasonic distance,
       camera position measurements.

Fixed measurement covariance matrices (no adaptation).
"""
import numpy as np


class ExtendedKalmanFilter:
    """
    EKF with fixed measurement noise covariance.

    The EKF runs the standard predict-correct cycle.
    Measurement covariances are fixed and set at initialisation.
    """

    def __init__(
        self,
        initial_state: np.ndarray = None,
        initial_P: np.ndarray = None,
        Q: np.ndarray = None,
        R_encoder: float = 2.5e-5,
        R_imu: float = 2.5e-5,
        R_ultrasonic: float = 9e-4,
        R_camera: float = 4e-4,
    ):
        """
        Args:
            initial_state: Initial state estimate [px, py, theta].
            initial_P: Initial state covariance (3x3).
            Q: Process noise covariance (3x3).
            R_encoder: Encoder measurement variance (scalar, m²).
            R_imu: IMU angular velocity measurement variance (scalar, rad²/s²).
            R_ultrasonic: Ultrasonic measurement variance (scalar, m²).
            R_camera: Camera measurement variance (scalar, m²) — applied to both px, py.
        """
        if initial_state is None:
            initial_state = np.zeros(3)
        if initial_P is None:
            initial_P = np.diag([0.1, 0.1, 0.05])
        if Q is None:
            Q = np.diag([4e-4, 4e-4, 1e-4])

        self.state = initial_state.copy().astype(float)
        self.P = initial_P.copy().astype(float)
        self.Q = Q.copy()

        # Fixed measurement variances
        self.R_encoder = float(R_encoder)
        self.R_imu = float(R_imu)
        self.R_ultrasonic = float(R_ultrasonic)
        self.R_camera = float(R_camera)

    # ------------------------------------------------------------------
    # Prediction step
    # ------------------------------------------------------------------

    def predict(self, v: float, omega: float, dt: float, F: np.ndarray = None) -> np.ndarray:
        """
        EKF prediction step using differential-drive motion model.

        Args:
            v: Linear velocity (m/s).
            omega: Angular velocity (rad/s).
            dt: Timestep (s).
            F: Pre-computed motion Jacobian (optional).

        Returns:
            Predicted state.
        """
        px, py, theta = self.state

        # Propagate state
        self.state = np.array([
            px + v * dt * np.cos(theta),
            py + v * dt * np.sin(theta),
            theta + omega * dt,
        ])

        # Motion Jacobian
        if F is None:
            F = np.eye(3)
            F[0, 2] = -v * dt * np.sin(theta)
            F[1, 2] = v * dt * np.cos(theta)

        # Propagate covariance
        self.P = F @ self.P @ F.T + self.Q
        return self.state.copy()

    # ------------------------------------------------------------------
    # Generic measurement update helper
    # ------------------------------------------------------------------

    def _update(self, z: np.ndarray, h: np.ndarray, H: np.ndarray, R: np.ndarray) -> None:
        """
        Generic EKF measurement correction.

        Args:
            z: Measurement vector.
            h: Expected measurement given current state.
            H: Measurement Jacobian.
            R: Measurement noise covariance matrix.
        """
        y = z - h                                   # Innovation
        S = H @ self.P @ H.T + R                    # Innovation covariance
        K = self.P @ H.T @ np.linalg.inv(S)        # Kalman gain
        self.state = self.state + K @ y
        I_KH = np.eye(len(self.state)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form for stability

    # ------------------------------------------------------------------
    # Sensor-specific update steps
    # ------------------------------------------------------------------

    def update_encoder(self, delta_s: float, v: float, dt: float, R_override: float = None) -> None:
        """
        Update state with wheel encoder displacement measurement.

        Measurement model: z = Δs (predicted from v*dt)
        """
        R_val = R_override if R_override is not None else self.R_encoder
        predicted_ds = v * dt
        # Measurement matrix: Δs relates to [px, py, theta] through velocity
        # We use a 1D measurement for displacement magnitude
        H = np.zeros((1, 3))
        theta = self.state[2]
        H[0, 0] = np.cos(theta)
        H[0, 1] = np.sin(theta)

        z = np.array([delta_s])
        h = np.array([H[0, :] @ self.state])
        R = np.array([[R_val]])
        self._update(z, h, H, R)

    def update_imu(self, omega_measured: float, omega_cmd: float, dt: float, R_override: float = None) -> None:
        """
        Update heading with IMU angular velocity measurement.

        Measurement model: theta_k = theta_{k-1} + omega_measured * dt
        We update using heading directly.
        """
        R_val = R_override if R_override is not None else self.R_imu
        # Heading update: theta = theta_cmd + noise
        # H maps state [px, py, theta] to heading
        H = np.array([[0.0, 0.0, 1.0]])
        z = np.array([self.state[2] + (omega_measured - omega_cmd) * dt])
        h = np.array([self.state[2]])
        R = np.array([[R_val * dt**2]])
        self._update(z, h, H, R)

    def update_ultrasonic(
        self, distance_measured: float, true_distance: float, R_override: float = None
    ) -> None:
        """
        Update with ultrasonic range measurement.

        Uses the measured distance directly relative to predicted distance.
        The ultrasonic reading provides an absolute range constraint.
        H = [0, 0, 0] → treated as independent position offset correction.
        """
        R_val = R_override if R_override is not None else self.R_ultrasonic
        # Ultrasonic measures distance along robot heading
        theta = self.state[2]
        H = np.array([[np.cos(theta), np.sin(theta), 0.0]])
        predicted_dist = np.sqrt(self.state[0]**2 + self.state[1]**2)
        h = np.array([predicted_dist])
        z = np.array([distance_measured])
        R = np.array([[R_val]])
        self._update(z, h, H, R)

    def update_camera(self, px_measured: float, py_measured: float, R_override: float = None) -> None:
        """
        Update position using camera landmark measurement.

        Directly observes [px, py].
        """
        R_val = R_override if R_override is not None else self.R_camera
        H = np.array([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        z = np.array([px_measured, py_measured])
        h = H @ self.state
        R = np.diag([R_val, R_val])
        self._update(z, h, H, R)

    def reset(self, state: np.ndarray = None, P: np.ndarray = None):
        self.state = (state if state is not None else np.zeros(3)).astype(float)
        self.P = (P if P is not None else np.diag([0.1, 0.1, 0.05])).astype(float)
