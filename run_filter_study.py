import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

from src.evaluation.statistics import describe, scenario_analysis
from src.fusion.filter_trained import CameraRuleEKF, FilterTrainedFusion, load_policies
from src.ml.model_io import load_bundle
from src.provenance import environment_info, git_info, sha256_file, sha256_json, source_hashes, utc_now
from src.simulation.environment import generate_episode
from src.simulation.runner import make_estimator, run_method, trial_metrics
from src.simulation.scenario import SCENARIOS_BY_NAME

METHODS = ("dead_reckoning", "ekf", "adaptive_ekf", "ml_adaptive", "ekf_tuned", "ekf_camera_rule", "filter_trained")
LABELS = {
    "dead_reckoning": "Dead reckoning",
    "ekf": "Fixed EKF",
    "adaptive_ekf": "Adaptive EKF",
    "ml_adaptive": "Network taught to grade sensors",
    "ekf_tuned": "EKF with four constants tuned through the filter (control)",
    "ekf_camera_rule": "EKF with a hand-written camera noise rule (control)",
    "filter_trained": "Network taught through the filter",
}
PROTOCOL = {
    "protocol_version": "2026-12-30.1",
    "note": ("Frozen before evaluation. These seeds were not used for training, validation, development or the "
             "2026-10-31 study. All seven methods see the same observations in each trial."),
    "trials": 500,
    "seed_base": {"normal": 200_000_000, "moderate": 210_000_000, "severe": 220_000_000, "wheel_slip": 230_000_000,
                  "imu_drift": 240_000_000, "camera_failure": 250_000_000, "heldout_mixed": 260_000_000},
    "smoke_seed_offset": 90_000_000,
    "primary_comparison": ["filter_trained", "ekf_tuned"],
    "comparisons": [["filter_trained", "ekf_tuned"], ["filter_trained", "ekf"], ["filter_trained", "ml_adaptive"],
                    ["filter_trained", "ekf_camera_rule"], ["ml_adaptive", "ekf"]],
}
_STATE = {}


def _init(model_path, policy_path):
    import torch
    torch.set_num_threads(1)
    _STATE["bundle"] = load_bundle(model_path)
    _STATE["policies"] = load_policies(policy_path)


def _estimator(method, episode):
    bundle, pol = _STATE["bundle"], _STATE["policies"]
    x0, noise = episode.initial_estimate, bundle.noise
    if method == "ekf_tuned":
        return FilterTrainedFusion(pol["tuned"], noise, x0)
    if method == "ekf_camera_rule":
        return CameraRuleEKF(noise, x0)
    if method.startswith("filter_trained"):
        seed = pol["selected_seed"] if method == "filter_trained" else int(method.rsplit("_", 1)[1])
        return FilterTrainedFusion(pol["networks"][seed], noise, x0)
    return make_estimator(method, episode, noise, bundle)


def _nees(estimator, measurements, true_pose):
    total, n = 0.0, 0
    original = estimator.step

    def step(meas):
        nonlocal total, n
        original(meas)
        e = estimator.state[:2] - true_pose[n, :2]
        total += float(e @ np.linalg.solve(estimator.P[:2, :2], e))
        n += 1
    estimator.step = step
    run = run_method(estimator, measurements, true_pose)
    return run, total / max(n, 1)


def trial(args):
    scenario, trial_id, seed, methods = args
    episode = generate_episode(SCENARIOS_BY_NAME[scenario], seed)
    measurements, truth = episode.measurements(), episode.true_pose[1:]
    rows, errors = [], []
    for method in methods:
        est = _estimator(method, episode)
        if method == "dead_reckoning":
            run, nees = run_method(est, measurements, truth), None
        else:
            run, nees = _nees(est, measurements, truth)
        m = trial_metrics(run)
        rows.append({"scenario": scenario, "trial_id": trial_id, "seed": int(seed), "method": method, "status": m["status"],
                     "pos_rmse_m": m["pos_rmse_m"], "heading_rmse_deg": m["heading_rmse_deg"],
                     "peak_pos_err_m": m["peak_pos_err_m"], "final_pos_err_m": m["final_pos_err_m"], "mean_position_nees": nees})
        errors.append(run["estimate"][4::5, :2] - truth[4::5, :2])
    return rows, np.array(errors, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the filter-trained network on fresh seeds")
    parser.add_argument("--model_path", default="models/confidence_net.pth")
    parser.add_argument("--policy_path", default="models/filter_trained.json")
    parser.add_argument("--results_dir", default="results/filter_study")
    parser.add_argument("--trials", type=int, default=PROTOCOL["trials"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    policies = load_policies(args.policy_path)
    extra = tuple(f"filter_trained_seed_{s}" for s in policies["networks"] if s != policies["selected_seed"])
    methods = METHODS + extra
    offset = PROTOCOL["smoke_seed_offset"] if args.smoke else 0
    trials = min(args.trials, 6) if args.smoke else args.trials
    protocol = {**PROTOCOL, "trials": trials, "mode": "smoke" if args.smoke else "full", "methods": list(methods)}
    source = source_hashes()
    run_id = sha256_json({"protocol": protocol, "policy": sha256_file(args.policy_path), "bundle": sha256_file(args.model_path),
                          "source": source["combined_sha256"]})[:16]
    head = {"run_id": run_id, "created_utc": utc_now(), "protocol": protocol, "labels": LABELS,
            "policy_sha256": sha256_file(args.policy_path), "bundle_sha256": sha256_file(args.model_path),
            "source": source, "git": git_info(), "environment": environment_info()}
    (out / "protocol.json").write_text(json.dumps(head, indent=1))

    jobs = [(sc, i, base + offset + i, methods) for sc, base in PROTOCOL["seed_base"].items() for i in range(trials)]
    records, clouds = [], {sc: [] for sc in PROTOCOL["seed_base"]}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.model_path, args.policy_path)) as pool:
        for rows, err in pool.map(trial, jobs, chunksize=8):
            records += rows
            clouds[rows[0]["scenario"]].append(err)
    fields = list(records[0])
    with open(out / "trials.csv", "w") as f:
        f.write(",".join(fields) + "\n")
        for r in records:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in fields) + "\n")
    np.savez_compressed(out / "error_clouds.npz", methods=np.array(methods), sample_steps=np.arange(5, 301, 5),
                        unit="mm",
                        **{k: np.clip(np.round(np.stack(v) * 1000), -32767, 32767).astype(np.int16) for k, v in clouds.items()})

    summary, stats = {}, {}
    for sc in PROTOCOL["seed_base"]:
        table = {m: {} for m in methods}
        summary[sc] = {}
        for m in methods:
            rs = [r for r in records if r["scenario"] == sc and r["method"] == m]
            ok = [r for r in rs if r["status"] == "ok"]
            table[m] = {r["trial_id"]: (r["pos_rmse_m"] if r["status"] == "ok" else float("nan")) for r in rs}
            peaks = [r["peak_pos_err_m"] for r in ok]
            summary[sc][m] = {
                "n_trials": len(rs), "n_diverged": len(rs) - len(ok),
                "pos_rmse_m": describe([r["pos_rmse_m"] for r in ok]),
                "heading_rmse_deg": describe([r["heading_rmse_deg"] for r in ok]),
                "mean_trial_peak_m": float(np.mean(peaks)), "largest_error_m": float(np.max(peaks)),
                "mean_position_nees": None if m == "dead_reckoning" else float(np.mean([r["mean_position_nees"] for r in ok])),
            }
        stats[sc] = scenario_analysis({m: table[m] for m in METHODS}, METHODS, [tuple(c) for c in PROTOCOL["comparisons"]])
    (out / "summary.json").write_text(json.dumps({"run_id": run_id, "scenarios": summary}, indent=1))
    (out / "statistics.json").write_text(json.dumps({"run_id": run_id, "scenarios": stats}, indent=1))
    print(f"run {run_id}  {len(records)} records, diverged {sum(r['status'] != 'ok' for r in records)}")
    print(f"{'position RMSE, cm':18s}" + "".join(f"{m[-16:]:>18s}" for m in methods))
    for sc in summary:
        print(f"{sc:18s}" + "".join(f"{100 * summary[sc][m]['pos_rmse_m']['mean']:18.2f}" for m in methods))
    print("mean position NEES (ideal 2)")
    for sc in summary:
        print(f"{sc:18s}" + "".join(f"{summary[sc][m]['mean_position_nees'] or float('nan'):18.1f}" for m in methods))


if __name__ == "__main__":
    main()
