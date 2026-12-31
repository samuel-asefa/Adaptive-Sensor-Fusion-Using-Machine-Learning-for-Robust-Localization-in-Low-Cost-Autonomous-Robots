import hashlib
from dataclasses import dataclass, field
from typing import List

import numpy as np

from ..geometry import ARENA, Arena, forward_range
from ..robot.differential_drive import ActuatorParams, DifferentialDrive, wrap_angle
from ..robot.state import INITIAL_HEADING_STD, INITIAL_POSITION_STD
from ..sensors.camera import CameraSensor
from ..sensors.encoder import WheelEncoder
from ..sensors.imu import IMUSensor
from ..sensors.ultrasonic import UltrasonicSensor
from .scenario import BASE_CONDITIONS, ScenarioConfig, make_trajectory, window_mask

DT = 0.05
STREAM_NAMES = ("actuator", "encoder", "imu", "ultrasonic", "camera", "conditions", "initial_estimate")


@dataclass(frozen=True)
class StepMeasurement:
    k: int
    t: float
    dt: float
    v_cmd: float
    omega_cmd: float
    encoder_ds: float
    gyro_omega: float
    us_range: float
    us_valid: bool
    cam_px: float
    cam_py: float
    cam_valid: bool
    cam_features: int


MEASUREMENT_FIELDS = tuple(StepMeasurement.__dataclass_fields__.keys())


@dataclass
class Episode:
    scenario: ScenarioConfig
    seed: int
    dt: float
    t: np.ndarray
    commands: np.ndarray
    true_pose: np.ndarray
    initial_estimate: np.ndarray
    encoder_ds: np.ndarray
    gyro_omega: np.ndarray
    us_range: np.ndarray
    us_valid: np.ndarray
    cam_px: np.ndarray
    cam_py: np.ndarray
    cam_valid: np.ndarray
    cam_features: np.ndarray
    truth: dict = field(default_factory=dict)
    fault_active: dict = field(default_factory=dict)
    encoder_scale_error: float = 0.0
    initial_gyro_bias: float = 0.0
    min_wall_clearance: float = float("nan")

    @property
    def n_steps(self) -> int:
        return len(self.t)

    def measurements(self) -> List[StepMeasurement]:
        return [
            StepMeasurement(
                k=i + 1,
                t=float(self.t[i]),
                dt=self.dt,
                v_cmd=float(self.commands[i, 0]),
                omega_cmd=float(self.commands[i, 1]),
                encoder_ds=float(self.encoder_ds[i]),
                gyro_omega=float(self.gyro_omega[i]),
                us_range=float(self.us_range[i]),
                us_valid=bool(self.us_valid[i]),
                cam_px=float(self.cam_px[i]),
                cam_py=float(self.cam_py[i]),
                cam_valid=bool(self.cam_valid[i]),
                cam_features=int(self.cam_features[i]),
            )
            for i in range(self.n_steps)
        ]

    def observation_digest(self) -> str:
        h = hashlib.sha256()
        for arr in (self.commands, self.encoder_ds, self.gyro_omega, self.us_range, self.us_valid,
                    self.cam_px, self.cam_py, self.cam_valid, self.cam_features, self.initial_estimate):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()

    def fault_steps(self) -> dict:
        out = {}
        for name, mask in self.fault_active.items():
            idx = np.flatnonzero(mask)
            out[name] = None if idx.size == 0 else [int(idx[0] + 1), int(idx[-1] + 1)]
        return out

    def fault_check(self) -> dict:
        tr = self.truth
        mechanism = {
            "wheel_slip": tr["slip_prob"],
            "imu_drift": tr["drift_active"].astype(float),
            "camera_failure": (~self.cam_valid).astype(float),
            "ultrasonic_fault": tr["reflection_prob"],
        }
        out = {}
        for name, window in self.scenario.fault_windows().items():
            if window is None:
                continue
            mask = self.fault_active[name]
            idx = np.flatnonzero(mask)
            sig = mechanism[name]
            out[name] = {
                "window_s": list(window),
                "first_active_t_s": float(self.t[idx[0]]) if idx.size else None,
                "last_active_t_s": float(self.t[idx[-1]]) if idx.size else None,
                "n_active_steps": int(idx.size),
                "expected_active_steps": int(round((window[1] - window[0]) / self.dt)),
                "mechanism_mean_in_window": float(sig[mask].mean()) if mask.any() else None,
                "mechanism_mean_outside_window": float(sig[~mask].mean()) if (~mask).any() else None,
                "slip_fraction_mean_in_window": float(tr["slip"][mask].mean()) if name == "wheel_slip" else None,
                "slip_fraction_mean_outside_window": float(tr["slip"][~mask].mean()) if name == "wheel_slip" else None,
            }
        return out

    def metadata(self) -> dict:
        return {
            "scenario": self.scenario.name,
            "seed": int(self.seed),
            "dt": self.dt,
            "n_steps": self.n_steps,
            "initial_pose": self.true_pose[0].tolist(),
            "initial_estimate": self.initial_estimate.tolist(),
            "fault_windows_s": {k: (list(v) if v is not None else None) for k, v in self.scenario.fault_windows().items()},
            "fault_active_steps": self.fault_steps(),
            "encoder_scale_error": self.encoder_scale_error,
            "initial_gyro_bias": self.initial_gyro_bias,
            "min_wall_clearance_m": self.min_wall_clearance,
            "observation_sha256": self.observation_digest(),
        }


def _streams(seed: int) -> dict:
    children = np.random.SeedSequence(seed).spawn(len(STREAM_NAMES))
    return {name: np.random.default_rng(child) for name, child in zip(STREAM_NAMES, children)}


def generate_episode(config: ScenarioConfig, seed: int, dt: float = DT, arena: Arena = ARENA,
                     actuator: ActuatorParams = ActuatorParams()) -> Episode:
    rng = _streams(seed)
    base = BASE_CONDITIONS[config.base_scenario]
    commands = make_trajectory(config, dt)
    n = len(commands)

    robot = DifferentialDrive(dt=dt, actuator=actuator, rng=rng["actuator"])
    encoder = WheelEncoder(rng["encoder"], noise_std=base.encoder_noise_std)
    imu = IMUSensor(rng["imu"])
    initial_gyro_bias = imu.bias
    ultrasonic = UltrasonicSensor(rng["ultrasonic"])
    camera = CameraSensor(rng["camera"])
    env_rng = rng["conditions"]

    pose = np.array(config.initial_pose, dtype=float)
    init_noise = rng["initial_estimate"].normal(0.0, 1.0, size=3) * np.array(
        [INITIAL_POSITION_STD, INITIAL_POSITION_STD, INITIAL_HEADING_STD])
    initial_estimate = pose + init_noise
    initial_estimate[2] = float(wrap_angle(initial_estimate[2]))

    masks = {name: window_mask(window, n, dt) for name, window in config.fault_windows().items()}

    true_pose = np.zeros((n + 1, 3))
    true_pose[0] = pose
    arrays = {key: np.zeros(n) for key in (
        "encoder_ds", "gyro_omega", "us_range", "cam_px", "cam_py",
        "v_actual", "omega_actual", "slip", "gyro_bias", "us_true_range", "us_reflection",
        "lighting", "occlusion", "cam_sigma", "slip_prob", "reflection_prob")}
    us_valid = np.zeros(n, dtype=bool)
    cam_valid = np.zeros(n, dtype=bool)
    cam_features = np.zeros(n, dtype=int)
    drift_active = np.zeros(n, dtype=bool)
    us_status = []
    clearance = arena.clearance(pose[0], pose[1])

    for i in range(n):
        v_cmd, omega_cmd = commands[i]
        drift_draw = env_rng.random()
        lighting = env_rng.uniform(*base.lighting_range)
        occlusion = env_rng.uniform(*base.occlusion_range)
        slip_prob = config.fault_slip_prob if masks["wheel_slip"][i] else base.slip_prob
        refl_prob = config.fault_reflection_prob if masks["ultrasonic_fault"][i] else base.reflection_prob
        drift = bool(masks["imu_drift"][i] or drift_draw < base.drift_step_prob)
        if masks["camera_failure"][i]:
            lighting, occlusion = config.fault_lighting, config.fault_occlusion

        pose, v_act, omega_act = robot.step(pose, v_cmd, omega_cmd)
        true_pose[i + 1] = pose
        clearance = min(clearance, arena.clearance(pose[0], pose[1]))

        enc = encoder.measure(v_act * dt, slip_prob=slip_prob)
        gyro = imu.measure(omega_act, drift_active=drift)
        geom = forward_range(pose[0], pose[1], pose[2], arena)
        us = ultrasonic.measure(geom, reflection_prob=refl_prob)
        cam = camera.measure(pose[0], pose[1], lighting=lighting, occlusion=occlusion)

        arrays["encoder_ds"][i] = enc.delta_s
        arrays["gyro_omega"][i] = gyro.omega_measured
        arrays["us_range"][i] = us.distance_measured
        arrays["cam_px"][i] = cam.px_measured
        arrays["cam_py"][i] = cam.py_measured
        arrays["v_actual"][i] = v_act
        arrays["omega_actual"][i] = omega_act
        arrays["slip"][i] = enc.slip_magnitude
        arrays["gyro_bias"][i] = gyro.bias
        arrays["us_true_range"][i] = us.distance_true
        arrays["us_reflection"][i] = us.reflection_error
        arrays["lighting"][i] = lighting
        arrays["occlusion"][i] = occlusion
        arrays["cam_sigma"][i] = cam.noise_std
        arrays["slip_prob"][i] = slip_prob
        arrays["reflection_prob"][i] = refl_prob
        us_valid[i] = us.is_valid
        cam_valid[i] = cam.is_valid
        cam_features[i] = cam.feature_count
        drift_active[i] = drift
        us_status.append(us.status)

    truth = {key: arrays[key] for key in (
        "v_actual", "omega_actual", "slip", "gyro_bias", "us_true_range", "us_reflection",
        "lighting", "occlusion", "cam_sigma", "slip_prob", "reflection_prob")}
    truth["drift_active"] = drift_active
    truth["us_status"] = np.array(us_status)

    return Episode(
        scenario=config,
        seed=int(seed),
        dt=dt,
        t=np.arange(1, n + 1) * dt,
        commands=commands,
        true_pose=true_pose,
        initial_estimate=initial_estimate,
        encoder_ds=arrays["encoder_ds"],
        gyro_omega=arrays["gyro_omega"],
        us_range=arrays["us_range"],
        us_valid=us_valid,
        cam_px=arrays["cam_px"],
        cam_py=arrays["cam_py"],
        cam_valid=cam_valid,
        cam_features=cam_features,
        truth=truth,
        fault_active=masks,
        encoder_scale_error=encoder.scale_error,
        initial_gyro_bias=float(initial_gyro_bias),
        min_wall_clearance=float(clearance),
    )
