import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ..fusion.ekf import ExtendedKalmanFilter
from ..fusion.models import NoiseParams
from ..geometry import ARENA
from ..robot.differential_drive import integrate_pose
from ..simulation.environment import DT, Episode, generate_episode
from ..simulation.scenario import ScenarioConfig
from .features import FEATURE_NAMES, FeatureExtractor

ALPHA_ENCODER = 40.0
ALPHA_IMU = 60.0
ALPHA_ULTRASONIC = 15.0
ALPHA_CAMERA = 10.0

PARTITIONS = ("train", "val", "test")
PARTITION_CODES = {name: i for i, name in enumerate(PARTITIONS)}
PARTITION_SEED_BASE = {"train": 1_000_000, "val": 2_000_000, "test": 3_000_000}
DEFAULT_EPISODES = {"train": 280, "val": 60, "test": 60}
DEFAULT_STEPS = 250
SCENARIO_WEIGHTS = (("normal", 0.40), ("moderate", 0.35), ("severe", 0.25))
TRAINING_FAULTS = ("wheel_slip", "imu_drift", "camera_failure")
FAULT_PROBABILITY = 0.35
SPEED_RANGE = (0.10, 0.45)
TURN_RATE_RANGE = (-0.6, 0.6)
SEGMENT_STEPS = (20, 60)
FAULT_LENGTH_STEPS = (40, 100)
NOMINAL_MARGIN_M = 0.5
MIN_TRUE_CLEARANCE_M = 0.05
MAX_ATTEMPTS = 50


def compute_target_confidence(error, alpha: float):
    return np.exp(-alpha * np.abs(error))


class SensorFusionDataset(Dataset):
    def __init__(self, features: np.ndarray, targets: np.ndarray):
        assert len(features) == len(targets)
        self.features = torch.as_tensor(np.asarray(features, dtype=np.float32))
        self.targets = torch.as_tensor(np.asarray(targets, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


def _nominal_clearance(start, commands, dt):
    pose = np.array(start, dtype=float)
    clearance = ARENA.clearance(pose[0], pose[1])
    for v, w in commands:
        pose = integrate_pose(pose, v * dt, w * dt)
        clearance = min(clearance, ARENA.clearance(pose[0], pose[1]))
    return clearance


def random_training_scenario(seed: int, attempt: int, n_steps: int = DEFAULT_STEPS, dt: float = DT) -> ScenarioConfig:
    rng = np.random.default_rng([seed, 7, attempt])
    names = [n for n, _ in SCENARIO_WEIGHTS]
    probs = [p for _, p in SCENARIO_WEIGHTS]
    base = str(rng.choice(names, p=probs))
    for _ in range(2000):
        start = (round(float(rng.uniform(1.0, 5.0)), 3), round(float(rng.uniform(1.0, 5.0)), 3),
                 round(float(rng.uniform(-np.pi, np.pi)), 4))
        segments, total = [], 0
        while total < n_steps:
            k = int(min(rng.integers(SEGMENT_STEPS[0], SEGMENT_STEPS[1] + 1), n_steps - total))
            v = round(float(rng.uniform(*SPEED_RANGE)), 3)
            w = round(float(rng.uniform(*TURN_RATE_RANGE)), 3)
            segments.append((v, w, round(k * dt, 10)))
            total += k
        commands = [(v, w) for v, w, d in segments for _ in range(int(round(d / dt)))]
        if _nominal_clearance(start, commands, dt) >= NOMINAL_MARGIN_M:
            break
    else:
        raise RuntimeError(f"no admissible trajectory for seed {seed}")
    windows = {}
    for fault in TRAINING_FAULTS:
        draw = rng.random()
        s0 = int(rng.integers(20, n_steps - 60))
        length = int(rng.integers(FAULT_LENGTH_STEPS[0], FAULT_LENGTH_STEPS[1] + 1))
        windows[fault] = (round(s0 * dt, 10), round(min(s0 + length, n_steps) * dt, 10)) if draw < FAULT_PROBABILITY else None
    return ScenarioConfig(
        name=f"train_seed_{seed}",
        base_scenario=base,
        trajectory=tuple(segments),
        initial_pose=start,
        wheel_slip_window=windows["wheel_slip"],
        imu_drift_window=windows["imu_drift"],
        camera_failure_window=windows["camera_failure"],
    )


def generate_training_episode(seed: int, n_steps: int = DEFAULT_STEPS, dt: float = DT):
    for attempt in range(MAX_ATTEMPTS):
        scenario = random_training_scenario(seed, attempt, n_steps, dt)
        episode = generate_episode(scenario, seed, dt)
        if episode.min_wall_clearance >= MIN_TRUE_CLEARANCE_M:
            return episode, attempt
    raise RuntimeError(f"episode seed {seed} left the arena in {MAX_ATTEMPTS} attempts")


def _nominal_mask(ep: Episode) -> np.ndarray:
    mask = np.ones(ep.n_steps, dtype=bool)
    for m in ep.fault_active.values():
        mask &= ~m
    mask &= ~ep.truth["drift_active"]
    return mask


def calibrate_noise(episodes) -> NoiseParams:
    enc, gyro, us, cam = [], [], [], []
    n_eps = 0
    for ep in episodes:
        if ep.scenario.base_scenario != "normal":
            continue
        n_eps += 1
        m = _nominal_mask(ep)
        enc.append((ep.encoder_ds - ep.truth["v_actual"] * ep.dt)[m])
        gyro.append((ep.gyro_omega - ep.truth["omega_actual"])[m])
        mu = m & ep.us_valid
        us.append((ep.us_range - ep.truth["us_true_range"])[mu])
        mc = m & ep.cam_valid
        cam.append((ep.cam_px - ep.true_pose[1:, 0])[mc])
        cam.append((ep.cam_py - ep.true_pose[1:, 1])[mc])
    enc, gyro, us, cam = (np.concatenate(a) for a in (enc, gyro, us, cam))
    calibration = {
        "source": "training partition, base condition 'normal', steps with no fault window or drift flag",
        "episodes": n_eps,
        "samples": {"encoder": int(enc.size), "imu": int(gyro.size), "ultrasonic": int(us.size),
                    "camera_axis_values": int(cam.size)},
        "statistic": "mean squared error against ground truth",
    }
    return NoiseParams(
        r_encoder=float(np.mean(enc ** 2)),
        r_imu=float(np.mean(gyro ** 2)),
        r_ultrasonic=float(np.mean(us ** 2)),
        r_camera=float(np.mean(cam ** 2)),
        calibration=calibration,
    )


def episode_targets(ep: Episode) -> np.ndarray:
    c_enc = compute_target_confidence(ep.encoder_ds - ep.truth["v_actual"] * ep.dt, ALPHA_ENCODER)
    c_imu = compute_target_confidence(ep.gyro_omega - ep.truth["omega_actual"], ALPHA_IMU)
    us_err = np.where(ep.us_valid, ep.us_range - ep.truth["us_true_range"], 0.0)
    c_us = np.where(ep.us_valid, compute_target_confidence(us_err, ALPHA_ULTRASONIC), 0.0)
    cam_err = np.where(ep.cam_valid, np.hypot(ep.cam_px - ep.true_pose[1:, 0], ep.cam_py - ep.true_pose[1:, 1]), 0.0)
    c_cam = np.where(ep.cam_valid, compute_target_confidence(cam_err, ALPHA_CAMERA), 0.0)
    return np.stack([c_enc, c_imu, c_us, c_cam], axis=1)


class FeatureRecordingEKF(ExtendedKalmanFilter):
    def __init__(self, noise: NoiseParams, initial_pose: np.ndarray):
        super().__init__(noise, initial_pose)
        self.feature_extractor = FeatureExtractor()
        self.rows = []

    def before_updates(self, meas) -> None:
        raw, _ = self.feature_extractor.compute(meas, self.state, self.P)
        self.rows.append(raw)


def episode_features(ep: Episode, noise: NoiseParams) -> np.ndarray:
    ekf = FeatureRecordingEKF(noise, ep.initial_estimate)
    for meas in ep.measurements():
        ekf.step(meas)
    return np.array(ekf.rows)


def generate_dataset(
    episodes_per_partition: dict = None,
    n_steps: int = DEFAULT_STEPS,
    dt: float = DT,
    save_dir: Path = None,
    verbose: bool = True,
) -> dict:
    counts = dict(DEFAULT_EPISODES if episodes_per_partition is None else episodes_per_partition)
    episodes, meta = [], []
    for part in PARTITIONS:
        it = range(counts[part])
        if verbose:
            it = tqdm(it, desc=f"episodes[{part}]")
        for i in it:
            seed = PARTITION_SEED_BASE[part] + i
            ep, attempt = generate_training_episode(seed, n_steps, dt)
            episodes.append((part, ep))
            m = ep.metadata()
            m.update({"episode_id": len(meta), "partition": part, "trajectory_attempt": attempt,
                      "scenario_config": ep.scenario.to_dict()})
            meta.append(m)

    noise = calibrate_noise([ep for part, ep in episodes if part == "train"])

    feats, targs, ep_ids, parts, steps = [], [], [], [], []
    it = enumerate(episodes)
    if verbose:
        it = tqdm(it, total=len(episodes), desc="features")
    for eid, (part, ep) in it:
        feats.append(episode_features(ep, noise))
        targs.append(episode_targets(ep))
        ep_ids.append(np.full(ep.n_steps, eid))
        parts.append(np.full(ep.n_steps, PARTITION_CODES[part]))
        steps.append(np.arange(1, ep.n_steps + 1))

    data = {
        "raw_features": np.concatenate(feats).astype(np.float32),
        "targets": np.concatenate(targs).astype(np.float32),
        "episode_id": np.concatenate(ep_ids).astype(np.int32),
        "partition": np.concatenate(parts).astype(np.int8),
        "step": np.concatenate(steps).astype(np.int32),
    }
    bundle = {"arrays": data, "episodes": meta, "noise": noise,
              "counts": partition_counts(data["partition"], data["episode_id"])}

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_dir / "dataset.npz", feature_names=np.array(FEATURE_NAMES), **data)
        with open(save_dir / "episodes.json", "w") as f:
            json.dump(meta, f, indent=1)
        with open(save_dir / "noise_calibration.json", "w") as f:
            json.dump(noise.to_dict(), f, indent=2)
        bundle["dataset_sha256"] = sha256_file(save_dir / "dataset.npz")
        if verbose:
            print(f"Dataset saved to {save_dir}")
    return bundle


def partition_counts(partition: np.ndarray, episode_id: np.ndarray) -> dict:
    out = {}
    for name, code in PARTITION_CODES.items():
        m = partition == code
        out[name] = {"observations": int(m.sum()), "episodes": int(np.unique(episode_id[m]).size)}
    out["total"] = {"observations": int(partition.size), "episodes": int(np.unique(episode_id).size)}
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_dataloaders(
    features: np.ndarray,
    targets: np.ndarray,
    partition: np.ndarray,
    batch_size: int = 512,
    seed: int = 0,
):
    loaders = []
    for name in PARTITIONS:
        m = partition == PARTITION_CODES[name]
        ds = SensorFusionDataset(features[m], targets[m])
        if name == "train":
            gen = torch.Generator().manual_seed(seed)
            loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen,
                                      drop_last=(len(ds) % batch_size == 1), num_workers=0))
        else:
            loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0))
    return tuple(loaders)
