import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from .confidence_net import ConfidenceNet

SENSOR_NAMES = ("encoder", "imu", "ultrasonic", "camera")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class EarlyStopping:
    def __init__(self, patience: int = 12, min_delta: float = 1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_state = None
        self._plateau_ref = float("inf")

    def __call__(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if val_loss < self._plateau_ref - self.min_delta:
            self._plateau_ref = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore_best(self, model: nn.Module):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def _mean_loss(model, loader, criterion, device) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            total += criterion(model(X_batch), y_batch).item() * len(X_batch)
            n += len(X_batch)
    return total / n


def train_model(
    model: ConfidenceNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    n_epochs: int = 30,
    lr: float = 1e-3,
    patience: int = 12,
    device: str = "cpu",
    verbose: bool = True,
) -> dict:
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    stopper = EarlyStopping(patience=patience)

    history = {"train_loss": [], "train_loss_eval_mode": [], "val_loss": [], "lr": []}
    stopped_early = False

    if verbose:
        print(f"\n{'='*60}")
        print(f"Training ConfidenceNet  |  device: {device}")
        print(f"{'='*60}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item() * len(X_batch)
            n += len(X_batch)
        train_loss = total / n
        train_eval = _mean_loss(model, train_loader, criterion, device)
        val_loss = _mean_loss(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_loss_eval_mode"].append(train_eval)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)
        scheduler.step(val_loss)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"Epoch {epoch:4d}/{n_epochs}  |  train_loss: {train_loss:.6f}  |  "
                  f"val_loss: {val_loss:.6f}  |  lr: {current_lr:.6f}")

        if stopper(val_loss, model, epoch):
            stopped_early = True
            if verbose:
                print(f"\n[Early stopping at epoch {epoch}]  Best val_loss: {stopper.best_loss:.6f}")
            break

    stopper.restore_best(model)
    history.update({
        "best_epoch": stopper.best_epoch,
        "best_val_loss": stopper.best_loss,
        "epochs_completed": len(history["val_loss"]),
        "max_epochs": n_epochs,
        "stopped_early": stopped_early,
        "patience": patience,
        "train_loss_definition": "mean per-sample MSE over the epoch's minibatches in train mode (dropout active)",
        "train_loss_eval_mode_definition": "per-sample MSE on the training partition in eval mode after the epoch",
        "val_loss_definition": "per-sample MSE on the validation partition in eval mode after the epoch",
    })
    if verbose:
        print(f"\nRestored best checkpoint from epoch {stopper.best_epoch} (val_loss {stopper.best_loss:.6f})")
    return history


def predict_loader(model: ConfidenceNet, loader: DataLoader, device: str = "cpu"):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            preds.append(model(X_batch.to(device)).cpu().numpy())
            targets.append(y_batch.numpy())
    return np.vstack(preds), np.vstack(targets)


def evaluate_model(
    model: ConfidenceNet,
    test_loader: DataLoader,
    train_target_mean: np.ndarray = None,
    device: str = "cpu",
    verbose: bool = True,
) -> dict:
    preds, targets = predict_loader(model, test_loader, device)
    err = preds - targets
    results = {
        "n_test_observations": int(len(targets)),
        "test_mse": float(np.mean(err ** 2)),
        "test_mae_overall": float(np.mean(np.abs(err))),
    }
    for i, name in enumerate(SENSOR_NAMES):
        results[f"test_mse_{name}"] = float(np.mean(err[:, i] ** 2))
        results[f"test_mae_{name}"] = float(np.mean(np.abs(err[:, i])))
        results[f"test_spearman_{name}"] = float(spearmanr(preds[:, i], targets[:, i]).statistic)
        if train_target_mean is not None:
            results[f"constant_baseline_mse_{name}"] = float(np.mean((targets[:, i] - train_target_mean[i]) ** 2))
    if train_target_mean is not None:
        results["constant_baseline_mse"] = float(np.mean((targets - train_target_mean[None, :]) ** 2))
    if verbose:
        print("\n[Test Results]")
        for k, v in results.items():
            print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
    results["predictions"] = preds
    results["targets"] = targets
    return results
