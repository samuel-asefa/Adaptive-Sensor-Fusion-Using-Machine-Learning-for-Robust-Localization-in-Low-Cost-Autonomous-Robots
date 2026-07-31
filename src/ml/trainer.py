"""
Training loop for the ConfidenceNet model.

Optimiser: Adam (lr=0.001)
Loss: Mean Squared Error (MSE)
Early stopping: validation loss plateau
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional
import json

from .confidence_net import ConfidenceNet


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.best_state = None

    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def train_model(
    model: ConfidenceNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 100,
    lr: float = 1e-3,
    patience: int = 12,
    device: str = "cpu",
    save_path: Optional[Path] = None,
) -> dict:
    """
    Train the ConfidenceNet model.

    Args:
        model: ConfidenceNet instance.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        n_epochs: Maximum training epochs.
        lr: Adam learning rate.
        patience: Early stopping patience.
        device: 'cpu' or 'cuda'.
        save_path: Where to save the best model checkpoint.

    Returns:
        Training history dict with train/val loss per epoch.
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    stopper = EarlyStopping(patience=patience)

    history = {"train_loss": [], "val_loss": [], "lr": []}

    print(f"\n{'='*60}")
    print(f"Training ConfidenceNet  |  device: {device}")
    print(f"{'='*60}")

    for epoch in range(1, n_epochs + 1):
        # ----- Training -----
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))

        # ----- Validation -----
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_losses.append(loss.item())

        val_loss = float(np.mean(val_losses))
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        scheduler.step(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{n_epochs}  |  "
                  f"train_loss: {train_loss:.6f}  |  "
                  f"val_loss: {val_loss:.6f}  |  "
                  f"lr: {current_lr:.6f}")

        if stopper(val_loss, model):
            print(f"\n[Early stopping at epoch {epoch}]  Best val_loss: {stopper.best_loss:.6f}")
            stopper.restore_best(model)
            break

    # Save model
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "history": history,
            "final_val_loss": stopper.best_loss,
        }, save_path)
        print(f"Model saved → {save_path}")

    print(f"\nFinal best val_loss: {stopper.best_loss:.6f}")
    return history


def evaluate_model(
    model: ConfidenceNet,
    test_loader: DataLoader,
    device: str = "cpu",
) -> dict:
    """
    Evaluate model on test set.

    Returns:
        Dict with MSE loss, MAE per sensor, overall MAE.
    """
    model.eval()
    model.to(device)
    criterion_mse = nn.MSELoss(reduction="none")

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            pred = model(X_batch)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())

    preds = np.vstack(all_preds)
    targets = np.vstack(all_targets)

    mae = np.abs(preds - targets).mean()
    mae_per_sensor = np.abs(preds - targets).mean(axis=0)
    mse = ((preds - targets) ** 2).mean()

    results = {
        "test_mse": float(mse),
        "test_mae_overall": float(mae),
        "test_mae_encoder": float(mae_per_sensor[0]),
        "test_mae_imu": float(mae_per_sensor[1]),
        "test_mae_ultrasonic": float(mae_per_sensor[2]),
        "test_mae_camera": float(mae_per_sensor[3]),
        "predictions": preds,
        "targets": targets,
    }

    print(f"\n[Test Results]")
    print(f"  MSE:              {mse:.6f}")
    print(f"  MAE (overall):    {mae:.4f}")
    print(f"  MAE (encoder):    {mae_per_sensor[0]:.4f}")
    print(f"  MAE (IMU):        {mae_per_sensor[1]:.4f}")
    print(f"  MAE (ultrasonic): {mae_per_sensor[2]:.4f}")
    print(f"  MAE (camera):     {mae_per_sensor[3]:.4f}")

    return results
