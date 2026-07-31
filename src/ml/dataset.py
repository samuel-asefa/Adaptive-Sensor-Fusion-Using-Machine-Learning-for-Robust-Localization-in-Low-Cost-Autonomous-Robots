"""
Training dataset generation for the confidence prediction network.

Generates 100,000 sensor observations across randomised trajectories.
Each sample contains sensor features and target confidence values.

Target confidence:
    c_i = exp(-alpha * |z_i - z_i_true|)
    where alpha controls sensitivity to measurement error.
"""
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
import json
from tqdm import tqdm

from ..robot.differential_drive import DifferentialDrive
from ..sensors.encoder import WheelEncoder
from ..sensors.imu import IMUSensor
from ..sensors.ultrasonic import UltrasonicSensor
from ..sensors.camera import CameraSensor


ALPHA_ENCODER = 40.0      # Confidence decay rate for encoder (1/m)
ALPHA_IMU = 60.0          # rad/s
ALPHA_ULTRASONIC = 15.0   # 1/m
ALPHA_CAMERA = 10.0       # 1/m


def compute_target_confidence(error: float, alpha: float) -> float:
    """c = exp(-alpha * |error|)"""
    return float(np.exp(-alpha * abs(error)))


class SensorFusionDataset(Dataset):
    """PyTorch dataset of (features, confidence_targets) pairs."""

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        assert len(features) == len(targets)
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def generate_dataset(
    n_samples: int = 100_000,
    dt: float = 0.05,
    seed: int = 42,
    save_dir: Path = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate training data by running the simulation.

    Each sample captures:
        - A 12-dimensional feature vector.
        - 4 target confidence values.

    Args:
        n_samples: Total samples to generate.
        dt: Simulation timestep.
        seed: Random seed for reproducibility.
        save_dir: Optional directory to save generated data.

    Returns:
        (features, targets) arrays.
    """
    rng = np.random.RandomState(seed)
    robot = DifferentialDrive(dt=dt)
    encoder = WheelEncoder(seed=seed)
    imu = IMUSensor(seed=seed + 1)
    ultrasonic = UltrasonicSensor(seed=seed + 2)
    camera = CameraSensor(seed=seed + 3)

    all_features = []
    all_targets = []

    # Recent history buffers for feature extraction
    enc_history = []
    imu_history = []

    # Robot state
    state = np.zeros(3)

    # Scenario selection weights [normal, moderate, severe]
    scenario_weights = [0.40, 0.35, 0.25]

    print(f"Generating {n_samples:,} training samples...")

    for i in tqdm(range(n_samples)):
        # Sample a random scenario every ~200 steps
        if i % 200 == 0:
            scenario = rng.choice(["normal", "moderate", "severe"], p=scenario_weights)
            # Randomise robot motion
            v = rng.uniform(0.05, 0.5)
            omega = rng.uniform(-0.5, 0.5)

        # Set failure parameters by scenario
        if scenario == "normal":
            slip_prob = 0.02
            enc_noise = WheelEncoder.SIGMA_NORMAL
            imu_drift = False
            refl_prob = 0.03
            lighting = rng.uniform(0.7, 1.0)
            occlusion = rng.uniform(0.0, 0.15)
        elif scenario == "moderate":
            slip_prob = 0.08
            enc_noise = WheelEncoder.SIGMA_DEGRADED * 0.5
            imu_drift = rng.random() < 0.15
            refl_prob = 0.10
            lighting = rng.uniform(0.4, 0.9)
            occlusion = rng.uniform(0.0, 0.35)
        else:  # severe
            slip_prob = rng.uniform(0.15, 0.40)
            enc_noise = WheelEncoder.SIGMA_DEGRADED
            imu_drift = rng.random() < 0.4
            refl_prob = rng.uniform(0.15, 0.35)
            lighting = rng.uniform(0.0, 0.6)
            occlusion = rng.uniform(0.1, 0.8)

        # Propagate true state
        true_next = robot.predict(state, v, omega, add_noise=True)

        # True displacement
        true_ds = v * dt

        # --- Sensor measurements ---
        enc_meas = encoder.measure(v, dt, slip_prob=slip_prob, noise_std=enc_noise)
        imu_meas = imu.measure(omega, drift_active=imu_drift)
        ult_dist = abs(true_next[0]) + abs(true_next[1]) + rng.uniform(0.1, 2.0)
        ult_meas = ultrasonic.measure(ult_dist, reflection_prob=refl_prob)
        cam_meas = camera.measure(true_next[0], true_next[1], lighting=lighting, occlusion=occlusion)

        # --- Target confidence values ---
        enc_err = abs(enc_meas.delta_s - true_ds)
        imu_err = abs(imu_meas.omega_measured - omega)
        ult_err = abs(ult_meas.distance_measured - ult_dist)
        cam_err_x = abs(cam_meas.px_measured - true_next[0]) if cam_meas.is_valid else 0.5
        cam_err_y = abs(cam_meas.py_measured - true_next[1]) if cam_meas.is_valid else 0.5
        cam_err = np.sqrt(cam_err_x**2 + cam_err_y**2)

        c_enc = compute_target_confidence(enc_err, ALPHA_ENCODER)
        c_imu = compute_target_confidence(imu_err, ALPHA_IMU)
        c_ult = compute_target_confidence(ult_err, ALPHA_ULTRASONIC)
        c_cam = compute_target_confidence(cam_err, ALPHA_CAMERA) * float(cam_meas.is_valid)

        targets = np.array([c_enc, c_imu, c_ult, c_cam], dtype=np.float32)

        # --- Feature extraction ---
        enc_history.append(enc_meas.delta_s)
        imu_history.append(imu_meas.omega_measured)
        if len(enc_history) > 20:
            enc_history.pop(0)
        if len(imu_history) > 20:
            imu_history.pop(0)

        enc_res = abs(enc_meas.delta_s - true_ds)
        imu_res = abs(imu_meas.omega_measured - omega)
        predicted_dist = np.sqrt(state[0]**2 + state[1]**2) + 1e-6
        ult_res = abs(ult_meas.distance_measured - predicted_dist)
        cam_res_x = abs(cam_meas.px_measured - state[0]) if cam_meas.is_valid else 0.5
        cam_res_y = abs(cam_meas.py_measured - state[1]) if cam_meas.is_valid else 0.5
        cam_v = float(cam_meas.is_valid)

        enc_var = float(np.var(enc_history)) if len(enc_history) > 1 else 0.0
        imu_var = float(np.var(imu_history)) if len(imu_history) > 1 else 0.0

        features = np.array([
            enc_res, imu_res, ult_res, cam_res_x, cam_res_y,
            cam_v, abs(v), 0.05,  # state_uncertainty placeholder
            lighting, occlusion,
            enc_var, imu_var,
        ], dtype=np.float32)

        all_features.append(features)
        all_targets.append(targets)
        state = true_next

    features_arr = np.array(all_features, dtype=np.float32)
    targets_arr = np.array(all_targets, dtype=np.float32)

    # Compute normalization statistics
    feat_mean = features_arr.mean(axis=0)
    feat_std = features_arr.std(axis=0) + 1e-8

    # Normalize features
    features_norm = (features_arr - feat_mean) / feat_std

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_dir / "features.npy", features_norm)
        np.save(save_dir / "targets.npy", targets_arr)
        np.save(save_dir / "feat_mean.npy", feat_mean)
        np.save(save_dir / "feat_std.npy", feat_std)
        print(f"Dataset saved to {save_dir}")

    return features_norm, targets_arr, feat_mean, feat_std


def get_dataloaders(
    features: np.ndarray,
    targets: np.ndarray,
    batch_size: int = 512,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Split data into train / val / test and return DataLoaders.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    dataset = SensorFusionDataset(features, targets)
    n = len(dataset)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Dataset splits: train={n_train:,}, val={n_val:,}, test={n_test:,}")
    return train_loader, val_loader, test_loader
