"""
Confidence prediction neural network.

Architecture: MLP  12 → 32 → 16 → 4 (Sigmoid output)
Input:  12 features describing current sensor state
Output: 4 confidence values [encoder, imu, ultrasonic, camera] ∈ [0,1]

Activation: ReLU in hidden layers, Sigmoid at output.
"""
import torch
import torch.nn as nn


class ConfidenceNet(nn.Module):
    """
    Lightweight MLP that predicts per-sensor reliability.

    Table I from paper:
    ┌─────────────────┬─────────┬────────────┐
    │ Layer           │ Neurons │ Activation │
    ├─────────────────┼─────────┼────────────┤
    │ Input           │ 12      │ —          │
    │ Hidden Layer 1  │ 32      │ ReLU       │
    │ Hidden Layer 2  │ 16      │ ReLU       │
    │ Output          │ 4       │ Sigmoid    │
    └─────────────────┴─────────┴────────────┘
    """

    INPUT_DIM = 12
    OUTPUT_DIM = 4  # [encoder, imu, ultrasonic, camera]

    def __init__(self, input_dim: int = None, dropout: float = 0.1):
        super().__init__()
        in_dim = input_dim if input_dim is not None else self.INPUT_DIM

        self.network = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, self.OUTPUT_DIM),
            nn.Sigmoid(),
        )

        # Initialize weights using Kaiming initialization for ReLU
        self._init_weights()

    def _init_weights(self):
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            Confidence tensor of shape (batch_size, 4).
        """
        return self.network(x)

    def predict_numpy(self, features: "np.ndarray") -> "np.ndarray":
        """Convenience wrapper for inference with numpy arrays."""
        import numpy as np
        self.eval()
        with torch.no_grad():
            x = torch.FloatTensor(features)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            out = self(x).squeeze().numpy()
        return out
