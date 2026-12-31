import copy

import numpy as np
import torch
import torch.nn as nn

from ..fusion.models import NoiseParams
from ..geometry import ARENA, RANGE_LIMITS
from ..sensors.camera import CameraSensor
from .features import CLIP_VALUE, HISTORY_WINDOW, Normalizer

LOG_SCALE_MIN = float(np.log(0.05))
LOG_SCALE_MAX = float(np.log(400.0))
HIDDEN_DIMS = (32, 16)


class CovarianceNet(nn.Module):
    def __init__(self, input_dim: int = 12):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, HIDDEN_DIMS[0]), nn.ReLU(),
            nn.Linear(HIDDEN_DIMS[0], HIDDEN_DIMS[1]), nn.ReLU(),
            nn.Linear(HIDDEN_DIMS[1], 4),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).clamp(LOG_SCALE_MIN, LOG_SCALE_MAX)


class ConstantScales(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_scales = nn.Parameter(torch.zeros(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_scales.clamp(LOG_SCALE_MIN, LOG_SCALE_MAX).expand(x.shape[0], 4)


def _windowed_mean_square(values: np.ndarray, window: int = HISTORY_WINDOW) -> np.ndarray:
    sq = np.concatenate([[0.0], np.cumsum(values ** 2)])
    k = np.arange(1, len(values) + 1)
    lo = np.maximum(k - window, 0)
    return (sq[k] - sq[lo]) / (k - lo)


def episode_batch(episodes) -> dict:
    cols = {k: [] for k in ("v_cmd", "w_cmd", "enc", "gyro", "us", "us_ok", "cx", "cy", "cam_ok", "truth", "x0", "static")}
    for ep in episodes:
        v, w = ep.commands[:, 0], ep.commands[:, 1]
        enc_res = ep.encoder_ds - v * ep.dt
        imu_res = ep.gyro_omega - w
        cols["v_cmd"].append(v)
        cols["w_cmd"].append(w)
        cols["enc"].append(ep.encoder_ds)
        cols["gyro"].append(ep.gyro_omega)
        cols["us"].append(np.nan_to_num(ep.us_range))
        cols["us_ok"].append(ep.us_valid.astype(float))
        cols["cx"].append(np.nan_to_num(ep.cam_px))
        cols["cy"].append(np.nan_to_num(ep.cam_py))
        cols["cam_ok"].append(ep.cam_valid.astype(float))
        cols["truth"].append(ep.true_pose[1:])
        cols["x0"].append(ep.initial_estimate)
        cols["static"].append(np.stack([
            np.abs(enc_res), np.abs(imu_res), np.abs(v),
            np.clip(ep.cam_features / CameraSensor.F_MAX, 0.0, 1.0),
            _windowed_mean_square(enc_res), _windowed_mean_square(imu_res)], axis=1))
    return {k: torch.as_tensor(np.stack(a), dtype=torch.float64) for k, a in cols.items()} | {"dt": episodes[0].dt}


def _forward_range(x: torch.Tensor):
    px, py, th = x[:, 0], x[:, 1], x[:, 2]
    c, s = torch.cos(th), torch.sin(th)
    c = torch.where(c.abs() < 1e-9, torch.full_like(c, 1e-9), c)
    s = torch.where(s.abs() < 1e-9, torch.full_like(s, 1e-9), s)
    tx = torch.where(c > 0, ARENA.x_max - px, ARENA.x_min - px) / c
    ty = torch.where(s > 0, ARENA.y_max - py, ARENA.y_min - py) / s
    on_x = tx <= ty
    r = torch.where(on_x, tx, ty)
    zero = torch.zeros_like(r)
    jac = torch.stack([
        torch.where(on_x, -1.0 / c, zero),
        torch.where(on_x, zero, -1.0 / s),
        torch.where(on_x, r * s / c, -r * c / s),
    ], dim=1)
    facing = torch.where(on_x, c, s).abs().clamp(max=1.0)
    inside = (px > ARENA.x_min) & (px < ARENA.x_max) & (py > ARENA.y_min) & (py < ARENA.y_max)
    ok = (inside & ((tx - ty).abs() >= RANGE_LIMITS.corner_margin)
          & (torch.arccos(facing) <= RANGE_LIMITS.max_incidence_rad)
          & (r >= RANGE_LIMITS.min_range) & (r <= RANGE_LIMITS.max_range))
    return r, jac, ok.double()


def _scalar_update(x, P, z, h, H, R, mask):
    PHt = torch.einsum("bij,bj->bi", P, H)
    S = torch.einsum("bi,bi->b", H, PHt) + R
    x = x + PHt * (mask * (z - h) / S)[:, None]
    P = P - PHt[:, :, None] * PHt[:, None, :] * (mask / S)[:, None, None]
    return x, P


def run_filter(batch: dict, noise: NoiseParams, model: nn.Module, normalizer: Normalizer):
    dt = batch["dt"]
    B, T = batch["v_cmd"].shape
    rho = noise.actuator.rho(dt)
    base = torch.tensor([noise.r_encoder, noise.r_imu, noise.r_ultrasonic, noise.r_camera], dtype=torch.float64)
    Qw = torch.as_tensor(noise.process_noise(dt))
    floor = torch.diag(torch.tensor([noise.q_position_floor, noise.q_position_floor, noise.q_heading_floor, 0.0, 0.0],
                                    dtype=torch.float64))
    mean = torch.as_tensor(normalizer.mean)
    scale = torch.as_tensor(normalizer.scale)
    x = torch.cat([batch["x0"], torch.zeros(B, 2, dtype=torch.float64)], dim=1)
    P = torch.as_tensor(noise.initial_covariance()).expand(B, 5, 5)
    eye = torch.eye(5, dtype=torch.float64)
    unit = {i: eye[i].expand(B, 5) for i in range(5)}
    ones = torch.ones(B, dtype=torch.float64)
    poses, covs, logs = [], [], []
    for k in range(T):
        v_cmd, w_cmd = batch["v_cmd"][:, k], batch["w_cmd"][:, k]
        ev, ew = rho * x[:, 3], rho * x[:, 4]
        d, w = (v_cmd + ev) * dt, w_cmd + ew
        phi = x[:, 2] + 0.5 * w * dt
        c, s = torch.cos(phi), torch.sin(phi)
        z0 = torch.zeros_like(c)
        F = torch.stack([
            torch.stack([ones, z0, -d * s, rho * dt * c, -d * s * 0.5 * rho * dt], 1),
            torch.stack([z0, ones, d * c, rho * dt * s, d * c * 0.5 * rho * dt], 1),
            torch.stack([z0, z0, ones, z0, ones * rho * dt], 1),
            torch.stack([z0, z0, z0, ones * rho, z0], 1),
            torch.stack([z0, z0, z0, z0, ones * rho], 1)], 1)
        G = torch.stack([
            torch.stack([dt * c, -d * s * 0.5 * dt], 1),
            torch.stack([dt * s, d * c * 0.5 * dt], 1),
            torch.stack([z0, ones * dt], 1),
            torch.stack([ones, z0], 1),
            torch.stack([z0, ones], 1)], 1)
        x = torch.stack([x[:, 0] + d * c, x[:, 1] + d * s, x[:, 2] + w * dt, ev, ew], 1)
        P = F @ P @ F.transpose(1, 2) + G @ Qw @ G.transpose(1, 2) + floor

        st = batch["static"][:, k]
        us_ok, cam_ok = batch["us_ok"][:, k], batch["cam_ok"][:, k]
        r0, _, geo_ok = _forward_range(x)
        usable = us_ok * geo_ok
        raw = torch.stack([
            st[:, 0], st[:, 1], (batch["us"][:, k] - r0).abs() * usable,
            (batch["cx"][:, k] - x[:, 0]).abs() * cam_ok, (batch["cy"][:, k] - x[:, 1]).abs() * cam_ok, cam_ok,
            st[:, 2], torch.sqrt((P[:, 0, 0] + P[:, 1, 1]).clamp(min=1e-18)), st[:, 3], usable, st[:, 4], st[:, 5]], 1)
        log_scale = model(((raw - mean) / scale).clamp(-CLIP_VALUE, CLIP_VALUE))
        R = base * torch.exp(log_scale)

        x, P = _scalar_update(x, P, batch["enc"][:, k], (v_cmd + x[:, 3]) * dt, unit[3] * dt, R[:, 0], ones)
        x, P = _scalar_update(x, P, batch["gyro"][:, k], w_cmd + x[:, 4], unit[4], R[:, 1], ones)
        r1, jac, ok1 = _forward_range(x)
        x, P = _scalar_update(x, P, batch["us"][:, k], r1, torch.cat([jac, torch.zeros(B, 2, dtype=torch.float64)], 1),
                              R[:, 2], us_ok * ok1)
        x, P = _scalar_update(x, P, batch["cx"][:, k], x[:, 0], unit[0], R[:, 3], cam_ok)
        x, P = _scalar_update(x, P, batch["cy"][:, k], x[:, 1], unit[1], R[:, 3], cam_ok)
        P = 0.5 * (P + P.transpose(1, 2))
        poses.append(x[:, :3])
        covs.append(P[:, :2, :2])
        logs.append(log_scale)
    return torch.stack(poses, 1), torch.stack(covs, 1), torch.stack(logs, 1)


def episode_losses(poses, covs, truth):
    e = poses[:, :, :2] - truth[:, :, :2]
    rmse = torch.sqrt((e ** 2).sum(-1).mean(1) + 1e-12)
    a, b, c = covs[:, :, 0, 0], covs[:, :, 0, 1], covs[:, :, 1, 1]
    det = (a * c - b * b).clamp(min=1e-18)
    nees = (c * e[:, :, 0] ** 2 - 2 * b * e[:, :, 0] * e[:, :, 1] + a * e[:, :, 1] ** 2) / det
    nll = 0.5 * (nees + torch.log(det)).mean(1)
    return rmse, nll, nees.mean(1)


def objective(rmse, nll, nll_weight: float):
    return torch.log(rmse).mean() + nll_weight * nll.mean()


def select(batch: dict, idx) -> dict:
    return {k: (v[idx] if torch.is_tensor(v) else v) for k, v in batch.items()}


def train_through_filter(model, train_batch, val_batch, noise, normalizer, epochs=60, batch_size=40, lr=3e-3,
                         nll_weight=0.02, seed=0, verbose=True) -> dict:
    model.double()
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)
    n = train_batch["v_cmd"].shape[0]
    history = {"train_loss": [], "val_loss": [], "val_rmse_cm": [], "val_nees": []}

    def validate():
        with torch.no_grad():
            rmse, nll, nees = episode_losses(*run_filter(val_batch, noise, model, normalizer)[:2], val_batch["truth"])
        return float(objective(rmse, nll, nll_weight)), float(rmse.mean() * 100), float(nees.mean())

    v0 = validate()
    history["initial_val_loss"], history["initial_val_rmse_cm"], history["initial_val_nees"] = v0
    best = (v0[0], 0, copy.deepcopy(model.state_dict()))
    for epoch in range(1, epochs + 1):
        order = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = order[i:i + batch_size]
            mb = select(train_batch, idx)
            rmse, nll, _ = episode_losses(*run_filter(mb, noise, model, normalizer)[:2], mb["truth"])
            loss = objective(rmse, nll, nll_weight)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step()
        vl, vr, vn = validate()
        for key, val in zip(("train_loss", "val_loss", "val_rmse_cm", "val_nees"), (total / n, vl, vr, vn)):
            history[key].append(val)
        if vl < best[0]:
            best = (vl, epoch, copy.deepcopy(model.state_dict()))
        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"epoch {epoch:3d}  train {total / n:8.4f}  val {vl:8.4f}  val RMSE {vr:6.3f} cm  NEES {vn:5.2f}", flush=True)
    model.load_state_dict(best[2])
    history.update({"best_epoch": best[1], "best_val_loss": best[0], "epochs": epochs, "batch_size": batch_size,
                    "learning_rate": lr, "nll_weight": nll_weight, "seed": seed})
    return history
