import numpy as np
import torch
import torch.nn as nn


class ConfidenceNet(nn.Module):
    INPUT_DIM = 12
    HIDDEN_DIMS = (32, 16)
    OUTPUT_DIM = 4

    def __init__(self, input_dim: int = None, dropout: float = 0.1):
        super().__init__()
        in_dim = input_dim if input_dim is not None else self.INPUT_DIM
        self.input_dim = in_dim
        self.dropout = dropout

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

        self._init_weights()

    def _init_weights(self):
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def architecture(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": list(self.HIDDEN_DIMS),
            "output_dim": self.OUTPUT_DIM,
            "dropout": self.dropout,
            "hidden_activation": "ReLU",
            "output_activation": "Sigmoid",
            "batch_norm": True,
        }

    def predict_numpy(self, features: np.ndarray) -> np.ndarray:
        self.eval()
        with torch.no_grad():
            x = torch.as_tensor(np.asarray(features, dtype=np.float32))
            if x.dim() == 1:
                x = x.unsqueeze(0)
            out = self(x).numpy()
        return out
