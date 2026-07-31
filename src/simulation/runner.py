"""
Simulation runner: executes 500-trial batch experiments for all methods.

Runs each of the four localization approaches on each scenario
and records per-step errors for statistical analysis.
"""
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
from typing import Optional

from .environment import SimEnvironment, StepData
from .scenario import ScenarioConfig, make_trajectory
from ..fusion.dead_reckoning import DeadReckoning
from ..fusion.ekf import ExtendedKalmanFilter
from ..fusion.adaptive_ekf import AdaptiveEKF
from ..fusion.ml_adaptive_fusion import MLAdaptiveFusion
from ..ml.confidence_net import ConfidenceNet
from ..ml.features import FeatureExtractor


def _position_error(true_state: np.ndarray, est_state: np.ndarray) -> float:
    return float(np.sqrt((true_state[0] - est_state[0])**2 + (true_state[1] - est_state[1])**2))


def _heading_error_deg(true_state: np.ndarray, est_state: np.ndarray) -> float:
    diff = abs(true_state[2] - est_state[2])
    diff = min(diff, 2 * np.pi - diff)
    return float(np.degrees(diff))


def run_single_trial(
    scenario: ScenarioConfig,
    model: Optional[ConfidenceNet],
    feature_extractor: Optional[FeatureExtractor],
    seed: int = 0,
    dt: float = 0.05,
) -> dict:
    """
    Run one complete trial for all four methods on a given scenario.

    Returns dict with per-method time-series errors.
    """
    env = SimEnvironment(seed=seed)
    commands = make_trajectory(scenario, dt=dt)

    # -- Initialize all estimators --
    init_state = np.zeros(3)
    dr = DeadReckoning(initial_state=init_state.copy())

    ekf = ExtendedKalmanFilter(initial_state=init_state.copy())
    a_ekf = AdaptiveEKF(initial_state=init_state.copy())

    ml_ekf = None
    if model is not None and feature_extractor is not None:
        ml_ekf = MLAdaptiveFusion(
            model=model,
            feature_extractor=feature_extractor,
            initial_state=init_state.copy(),
        )

    results = {
        "dead_reckoning": {"pos_err": [], "heading_err": []},
        "ekf": {"pos_err": [], "heading_err": []},
        "adaptive_ekf": {"pos_err": [], "heading_err": []},
        "ml_adaptive": {"pos_err": [], "heading_err": []},
        "time": [],
        "confidences": [],
        "scenario": scenario.name,
        "sensor_conditions": [],
    }

    for step_idx, (v, omega) in enumerate(commands):
        t = step_idx * dt

        # -- Determine failure injection at current time --
        drift = (scenario.imu_drift_window is not None and
                 scenario.imu_drift_window[0] <= t < scenario.imu_drift_window[1])
        slip_override = None
        if (scenario.wheel_slip_window is not None and
                scenario.wheel_slip_window[0] <= t < scenario.wheel_slip_window[1]):
            slip_override = 0.25
        refl_override = None
        lighting_override = None
        occlusion_override = None
        if (scenario.camera_failure_window is not None and
                scenario.camera_failure_window[0] <= t < scenario.camera_failure_window[1]):
            lighting_override = 0.10
            occlusion_override = 0.80

        # -- Simulate step --
        step = env.step(
            v=v, omega=omega,
            scenario=scenario.base_scenario,
            override_lighting=lighting_override,
            override_occlusion=occlusion_override,
            override_slip_prob=slip_override,
            drift_active=drift,
        )

        # ---- Dead Reckoning ----
        dr_state = dr.update(step.encoder_ds, step.imu_omega, dt)
        results["dead_reckoning"]["pos_err"].append(_position_error(step.true_state, dr_state))
        results["dead_reckoning"]["heading_err"].append(_heading_error_deg(step.true_state, dr_state))

        # ---- Standard EKF ----
        ekf.predict(v, omega, dt)
        ekf.update_encoder(step.encoder_ds, v, dt)
        ekf.update_imu(step.imu_omega, omega, dt)
        ekf.update_ultrasonic(step.ult_distance, 0.0)
        if step.cam_valid:
            ekf.update_camera(step.cam_px, step.cam_py)
        results["ekf"]["pos_err"].append(_position_error(step.true_state, ekf.state))
        results["ekf"]["heading_err"].append(_heading_error_deg(step.true_state, ekf.state))

        # ---- Adaptive EKF ----
        a_ekf.predict(v, omega, dt)
        a_ekf.update_encoder(step.encoder_ds, v, dt)
        a_ekf.update_imu(step.imu_omega, omega, dt)
        a_ekf.update_ultrasonic(step.ult_distance, 0.0)
        if step.cam_valid:
            a_ekf.update_camera(step.cam_px, step.cam_py)
        results["adaptive_ekf"]["pos_err"].append(_position_error(step.true_state, a_ekf.state))
        results["adaptive_ekf"]["heading_err"].append(_heading_error_deg(step.true_state, a_ekf.state))

        # ---- ML Adaptive Fusion ----
        if ml_ekf is not None:
            ml_ekf.predict(v, omega, dt)
            confidences = ml_ekf.predict_confidences(
                encoder_ds=step.encoder_ds,
                imu_omega=step.imu_omega,
                ult_dist=step.ult_distance,
                cam_px=step.cam_px,
                cam_py=step.cam_py,
                cam_valid=step.cam_valid,
                v=v,
                lighting=step.lighting,
                occlusion=step.occlusion,
            )
            ml_ekf.update_encoder(step.encoder_ds, v, dt, confidence=confidences[0])
            ml_ekf.update_imu(step.imu_omega, omega, dt, confidence=confidences[1])
            ml_ekf.update_ultrasonic(step.ult_distance, 0.0, confidence=confidences[2])
            if step.cam_valid:
                ml_ekf.update_camera(step.cam_px, step.cam_py, confidence=confidences[3])
            results["ml_adaptive"]["pos_err"].append(_position_error(step.true_state, ml_ekf.state))
            results["ml_adaptive"]["heading_err"].append(_heading_error_deg(step.true_state, ml_ekf.state))
            results["confidences"].append(confidences.tolist())
        else:
            results["ml_adaptive"]["pos_err"].append(float("nan"))
            results["ml_adaptive"]["heading_err"].append(float("nan"))
            results["confidences"].append([1.0, 1.0, 1.0, 1.0])

        results["time"].append(step.t)
        results["sensor_conditions"].append({
            "slip": step.slip_magnitude,
            "imu_bias": step.imu_bias,
            "lighting": step.lighting,
            "occlusion": step.occlusion,
            "cam_features": step.cam_features,
        })

    return results


def compute_rmse(errors: list) -> float:
    """Compute root mean square error from a list of position errors."""
    arr = np.array(errors)
    return float(np.sqrt(np.mean(arr ** 2)))


def run_batch_experiment(
    scenario: ScenarioConfig,
    n_trials: int = 500,
    model: Optional[ConfidenceNet] = None,
    feature_extractor: Optional[FeatureExtractor] = None,
    base_seed: int = 100,
    dt: float = 0.05,
    verbose: bool = True,
) -> dict:
    """
    Run N trials and collect aggregate statistics.

    Args:
        scenario: Scenario to evaluate.
        n_trials: Number of independent trials.
        model: Trained ConfidenceNet (or None to skip ML method).
        feature_extractor: Matching FeatureExtractor.
        base_seed: Base random seed.
        dt: Timestep.
        verbose: Show progress bar.

    Returns:
        Dict with per-method RMSE arrays and aggregate stats.
    """
    method_names = ["dead_reckoning", "ekf", "adaptive_ekf", "ml_adaptive"]
    agg = {m: {"rmse": [], "heading_rmse": [], "max_err": []} for m in method_names}

    iterator = tqdm(range(n_trials), desc=f"[{scenario.name}]") if verbose else range(n_trials)

    for i in iterator:
        trial = run_single_trial(
            scenario=scenario,
            model=model,
            feature_extractor=feature_extractor,
            seed=base_seed + i,
            dt=dt,
        )
        for m in method_names:
            pos_errs = trial[m]["pos_err"]
            head_errs = trial[m]["heading_err"]
            # Filter nan
            pos_errs = [e for e in pos_errs if not np.isnan(e)]
            head_errs = [e for e in head_errs if not np.isnan(e)]
            if pos_errs:
                agg[m]["rmse"].append(compute_rmse(pos_errs))
                agg[m]["heading_rmse"].append(float(np.sqrt(np.mean(np.array(head_errs)**2))))
                agg[m]["max_err"].append(float(np.max(pos_errs)))

    # Compute summary statistics
    summary = {}
    for m in method_names:
        rmse_arr = np.array(agg[m]["rmse"]) * 100  # convert m → cm
        head_arr = np.array(agg[m]["heading_rmse"])
        max_arr = np.array(agg[m]["max_err"]) * 100
        summary[m] = {
            "mean_rmse_cm": float(np.mean(rmse_arr)),
            "std_rmse_cm": float(np.std(rmse_arr)),
            "mean_heading_deg": float(np.mean(head_arr)),
            "mean_max_err_cm": float(np.mean(max_arr)),
            "all_rmse_cm": rmse_arr.tolist(),
        }

    return {"scenario": scenario.name, "n_trials": n_trials, "summary": summary}


def measure_recovery_time(
    scenario: ScenarioConfig,
    n_trials: int = 100,
    model: Optional[ConfidenceNet] = None,
    feature_extractor: Optional[FeatureExtractor] = None,
    threshold_m: float = 0.15,
    base_seed: int = 200,
    dt: float = 0.05,
) -> dict:
    """
    Measure average recovery time after sensor failure.

    Recovery = time from failure onset until error falls below threshold.
    """
    method_names = ["ekf", "adaptive_ekf", "ml_adaptive"]
    recovery_times = {m: [] for m in method_names}

    # Identify failure start time from scenario
    failure_start = None
    for attr in ["wheel_slip_window", "camera_failure_window", "imu_drift_window"]:
        w = getattr(scenario, attr, None)
        if w is not None:
            failure_start = w[0]
            break

    if failure_start is None:
        return {}

    for i in tqdm(range(n_trials), desc=f"Recovery [{scenario.name}]"):
        trial = run_single_trial(
            scenario=scenario,
            model=model,
            feature_extractor=feature_extractor,
            seed=base_seed + i,
            dt=dt,
        )
        times = trial["time"]
        for m in method_names:
            errs = trial[m]["pos_err"]
            # Find first time after failure_start where error < threshold
            recovered = None
            for j, (t, e) in enumerate(zip(times, errs)):
                if t > failure_start and not np.isnan(e) and e < threshold_m:
                    recovered = t - failure_start
                    break
            if recovered is not None:
                recovery_times[m].append(recovered)

    summary = {}
    for m in method_names:
        rt = np.array(recovery_times[m])
        summary[m] = {
            "mean_recovery_s": float(np.mean(rt)) if len(rt) > 0 else float("nan"),
            "std_recovery_s": float(np.std(rt)) if len(rt) > 0 else float("nan"),
        }
    return summary
