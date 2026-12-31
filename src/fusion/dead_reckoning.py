import numpy as np

from ..robot.differential_drive import integrate_pose


class DeadReckoning:
    def __init__(self, initial_state: np.ndarray = None):
        if initial_state is None:
            initial_state = np.zeros(3)
        self.state = np.asarray(initial_state, dtype=float).copy()

    @property
    def pose(self) -> np.ndarray:
        return self.state.copy()

    def update(self, delta_s: float, omega: float, dt: float) -> np.ndarray:
        self.state = integrate_pose(self.state, delta_s, omega * dt)
        return self.state.copy()

    def step(self, meas) -> np.ndarray:
        return self.update(meas.encoder_ds, meas.gyro_omega, meas.dt)

    def reset(self, state: np.ndarray = None):
        self.state = (state if state is not None else np.zeros(3)).astype(float)
