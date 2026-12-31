import numpy as np
import torch

from src.fusion.models import NoiseParams


def nominal_noise() -> NoiseParams:
    return NoiseParams(r_encoder=0.005 ** 2, r_imu=0.005 ** 2, r_ultrasonic=0.03 ** 2, r_camera=0.02 ** 2)


class ConstantConfidence(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)

    def forward(self, x):
        return self.values.expand(x.shape[0], 4)


def finite_difference(f, x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    f0 = np.atleast_1d(f(x))
    J = np.zeros((f0.size, x.size))
    for j in range(x.size):
        dx = np.zeros_like(x)
        dx[j] = eps
        J[:, j] = (np.atleast_1d(f(x + dx)) - np.atleast_1d(f(x - dx))) / (2 * eps)
    return J
