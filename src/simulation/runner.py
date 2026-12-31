import numpy as np
from tqdm import tqdm

from ..fusion.adaptive_ekf import AdaptiveEKF
from ..fusion.dead_reckoning import DeadReckoning
from ..fusion.ekf import ExtendedKalmanFilter
from ..fusion.ml_adaptive_fusion import MLAdaptiveFusion
from ..fusion.models import NoiseParams
from ..robot.differential_drive import wrap_angle
from .environment import Episode, generate_episode
from .scenario import ScenarioConfig

MAIN_METHODS = ("dead_reckoning", "ekf", "adaptive_ekf", "ml_adaptive")
SUPPLEMENTARY_METHODS = ("ekf_gated",)
METHOD_LABELS = {
    "dead_reckoning": "Dead Reckoning",
    "ekf": "Standard EKF",
    "adaptive_ekf": "Adaptive EKF",
    "ml_adaptive": "ML Adaptive Fusion",
    "ekf_gated": "EKF + 99% innovation gate (ablation)",
}
DIVERGENCE_POSITION_ERROR_M = 10.0
GATE_PROBABILITY = 0.99


def make_estimator(method: str, episode: Episode, noise: NoiseParams, bundle=None):
    x0 = episode.initial_estimate
    if method == "dead_reckoning":
        return DeadReckoning(initial_state=x0)
    if method == "ekf":
        return ExtendedKalmanFilter(noise, x0)
    if method == "ekf_gated":
        return ExtendedKalmanFilter(noise, x0, gate_probability=GATE_PROBABILITY)
    if method == "adaptive_ekf":
        return AdaptiveEKF(noise, x0)
    if method == "ml_adaptive":
        if bundle is None:
            raise ValueError("ml_adaptive requires a trained model bundle")
        return MLAdaptiveFusion(bundle.model, bundle.feature_extractor(), noise, x0)
    raise ValueError(f"unknown method {method}")


def run_method(estimator, measurements, true_pose: np.ndarray) -> dict:
    n = len(measurements)
    est = np.full((n, 3), np.nan)
    conf = np.full((n, 4), np.nan) if isinstance(estimator, MLAdaptiveFusion) else None
    status, diverged_step, reason = "ok", None, None
    for i, meas in enumerate(measurements):
        try:
            estimator.step(meas)
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            status, diverged_step, reason = "diverged", i + 1, type(exc).__name__
            break
        pose = estimator.pose
        if not np.all(np.isfinite(pose)):
            status, diverged_step, reason = "diverged", i + 1, "non_finite_pose"
            break
        est[i] = pose
        if conf is not None:
            conf[i] = estimator.last_confidences
        if np.hypot(*(pose[:2] - true_pose[i, :2])) > DIVERGENCE_POSITION_ERROR_M:
            status, diverged_step, reason = "diverged", i + 1, "position_error_exceeds_10m"
            break
    pos_err = np.hypot(est[:, 0] - true_pose[:, 0], est[:, 1] - true_pose[:, 1])
    head_err = wrap_angle(est[:, 2] - true_pose[:, 2])
    counts = dict(getattr(estimator, "counts", {}))
    return {"status": status, "diverged_step": diverged_step, "divergence_reason": reason,
            "estimate": est, "pos_err": pos_err, "heading_err": head_err,
            "confidences": conf, "counts": counts}


def trial_metrics(run: dict) -> dict:
    ok = run["status"] == "ok"
    pe, he = run["pos_err"], run["heading_err"]
    nan = float("nan")
    counts = run["counts"]
    return {
        "status": run["status"],
        "diverged_step": run["diverged_step"],
        "divergence_reason": run["divergence_reason"],
        "pos_rmse_m": float(np.sqrt(np.mean(pe ** 2))) if ok else nan,
        "heading_rmse_deg": float(np.degrees(np.sqrt(np.mean(he ** 2)))) if ok else nan,
        "peak_pos_err_m": float(np.max(pe)) if ok else nan,
        "final_pos_err_m": float(pe[-1]) if ok else nan,
        "mean_pos_err_m": float(np.mean(pe)) if ok else nan,
        "n_ultrasonic_updates": int(counts.get("ultrasonic_applied", 0)),
        "n_camera_updates": int(counts.get("camera_applied", 0)),
        "n_gated": int(sum(v for k, v in counts.items() if k.endswith("_gated"))),
    }


def run_trial(episode: Episode, noise: NoiseParams, bundle=None, methods=MAIN_METHODS) -> dict:
    measurements = episode.measurements()
    true_pose = episode.true_pose[1:]
    runs = {m: run_method(make_estimator(m, episode, noise, bundle), measurements, true_pose) for m in methods}
    return {"episode": episode, "runs": runs}


def run_batch(
    scenario: ScenarioConfig,
    seeds,
    noise: NoiseParams,
    bundle=None,
    methods=MAIN_METHODS,
    experiment: str = "main",
    keep_series: bool = False,
    verbose: bool = True,
):
    records, series, episodes_meta = [], [], []
    it = list(enumerate(seeds))
    if verbose:
        it = tqdm(it, desc=f"[{experiment}:{scenario.name}]")
    for trial_id, seed in it:
        episode = generate_episode(scenario, int(seed))
        result = run_trial(episode, noise, bundle, methods)
        digest = episode.observation_digest()
        meta = episode.metadata()
        meta.update({"experiment": experiment, "trial_id": trial_id, "fault_check": episode.fault_check()})
        episodes_meta.append(meta)
        for m in methods:
            rec = {"experiment": experiment, "scenario": scenario.name, "trial_id": trial_id,
                   "seed": int(seed), "method": m, "observation_sha256": digest,
                   "min_wall_clearance_m": episode.min_wall_clearance}
            rec.update(trial_metrics(result["runs"][m]))
            records.append(rec)
        if keep_series:
            series.append({
                "trial_id": trial_id, "seed": int(seed), "t": episode.t.copy(),
                "pos_err": {m: result["runs"][m]["pos_err"].astype(np.float32) for m in methods},
                "status": {m: result["runs"][m]["status"] for m in methods},
                "fault_windows": scenario.fault_windows(),
            })
    return records, series, episodes_meta
