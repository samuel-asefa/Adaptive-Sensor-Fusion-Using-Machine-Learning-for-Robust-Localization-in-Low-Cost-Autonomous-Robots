import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

from src.evaluation.recovery import classify_recovery, summarize_recovery
from src.evaluation.statistics import scenario_analysis
from src.evaluation.summary import metric_table, summarize_records, write_records_csv
from src.evaluation.timing import benchmark_methods
from src.ml.model_io import load_bundle
from src.provenance import environment_info, git_info, sha256_file, sha256_json, source_hashes, utc_now
from src.simulation.environment import generate_episode
from src.simulation.protocol import get_protocol
from src.simulation.runner import (MAIN_METHODS, METHOD_LABELS, SUPPLEMENTARY_METHODS, run_batch,
                                   run_trial, trial_metrics)
from src.simulation.scenario import SCENARIOS_BY_NAME
from src.sensors.camera import CameraSensor


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _dump(path: Path, obj) -> None:
    with open(path, "w") as f:
        json.dump(_jsonable(obj), f, indent=2, allow_nan=False)


def _aggregate_fault_checks(metas: list) -> dict:
    out = {}
    for name in ("wheel_slip", "imu_drift", "camera_failure", "ultrasonic_fault"):
        checks = [m["fault_check"][name] for m in metas if name in m["fault_check"]]
        if not checks:
            continue
        w = checks[0]["window_s"]
        dt = 0.05
        out[name] = {
            "window_s": w,
            "n_episodes": len(checks),
            "all_active_step_counts_match": all(c["n_active_steps"] == c["expected_active_steps"] for c in checks),
            "all_first_active_at_window_start_plus_dt": all(
                abs(c["first_active_t_s"] - (w[0] + dt)) < 1e-9 for c in checks),
            "all_last_active_at_window_end": all(abs(c["last_active_t_s"] - w[1]) < 1e-9 for c in checks),
            "mechanism_mean_in_window": float(np.mean([c["mechanism_mean_in_window"] for c in checks])),
            "mechanism_mean_outside_window": float(np.mean([c["mechanism_mean_outside_window"] for c in checks])),
            "mechanism": {
                "wheel_slip": "per-step slip-event probability",
                "imu_drift": "fraction of steps with the gyro drift random walk active",
                "camera_failure": "fraction of steps with no valid camera fix",
                "ultrasonic_fault": "per-step reflection probability",
            }[name],
        }
        if name == "wheel_slip":
            out[name]["slip_fraction_mean_in_window"] = float(np.mean([c["slip_fraction_mean_in_window"] for c in checks]))
            out[name]["slip_fraction_mean_outside_window"] = float(
                np.mean([c["slip_fraction_mean_outside_window"] for c in checks]))
    return out


def _single_trial_json(scenario, seed, noise, bundle, methods, run_id) -> dict:
    ep = generate_episode(scenario, seed)
    res = run_trial(ep, noise, bundle, methods)
    out = {
        "label": "illustrative single trial",
        "run_id": run_id,
        "scenario": scenario.name,
        "seed": seed,
        "time": ep.t,
        "fault_windows_s": {k: (list(v) if v else None) for k, v in scenario.fault_windows().items()},
        "fault_active_steps": ep.fault_steps(),
        "camera_valid": ep.cam_valid.astype(int),
        "camera_feature_fraction": ep.cam_features / CameraSensor.F_MAX,
        "ultrasonic_valid": ep.us_valid.astype(int),
        "confidence_labels": ["encoder", "imu", "ultrasonic", "camera"],
        "confidences": res["runs"]["ml_adaptive"]["confidences"] if "ml_adaptive" in res["runs"] else None,
        "observation_sha256": ep.observation_digest(),
        "methods": {},
    }
    for m in methods:
        r = res["runs"][m]
        out["methods"][m] = {
            "label": METHOD_LABELS[m],
            "status": r["status"],
            "pos_err_m": r["pos_err"],
            "heading_err_deg": np.degrees(r["heading_err"]),
            "metrics": trial_metrics(r),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Run Sensor Fusion Simulation")
    parser.add_argument("--model_path", type=str, default="models/confidence_net.pth", help="Path to trained model")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save results")
    parser.add_argument("--smoke", action="store_true", help="Small run on separate smoke-test seeds")
    parser.add_argument("--skip_timing", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    verbose = not args.quiet

    protocol = get_protocol(smoke=args.smoke)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading ML Model ({args.model_path}) ===")
    bundle = load_bundle(args.model_path)
    noise = bundle.noise
    model_sha = sha256_file(args.model_path)
    src_hash = source_hashes()
    run_id = sha256_json({"protocol": protocol, "model": model_sha, "source": src_hash["combined_sha256"]})[:16]
    methods = MAIN_METHODS + SUPPLEMENTARY_METHODS

    _dump(results_dir / "protocol.json", {
        "run_id": run_id,
        "created_utc": utc_now(),
        "protocol": protocol,
        "model_path": args.model_path,
        "model_sha256": model_sha,
        "source_combined_sha256": src_hash["combined_sha256"],
        "git": git_info(),
        "noise_parameters": noise.to_dict(),
        "scenarios": {name: SCENARIOS_BY_NAME[name].to_dict() for name in
                      protocol["main"]["scenarios"] + protocol["recovery"]["scenarios"] + protocol["heldout"]["scenarios"]},
        "method_labels": METHOD_LABELS,
    })

    records, metas = [], []

    print(f"\n=== Main experiment ({protocol['main']['trials']} paired trials per scenario) ===")
    for name in protocol["main"]["scenarios"]:
        seeds = protocol["main"]["seed_base"][name] + np.arange(protocol["main"]["trials"])
        recs, _, m = run_batch(SCENARIOS_BY_NAME[name], seeds, noise, bundle, methods, "main", verbose=verbose)
        records += recs
        metas += m

    print(f"\n=== Recovery experiments ({protocol['recovery']['trials']} paired trials per scenario) ===")
    rc = protocol["recovery"]
    recovery_events, recovery_summary, recovery_npz = [], {}, {}
    for name in rc["scenarios"]:
        scenario = SCENARIOS_BY_NAME[name]
        window = next(w for w in scenario.fault_windows().values() if w is not None)
        seeds = rc["seed_base"][name] + np.arange(rc["trials"])
        recs, series, m = run_batch(scenario, seeds, noise, bundle, methods, "recovery", keep_series=True,
                                    verbose=verbose)
        records += recs
        metas += m
        status = {(r["trial_id"], r["method"]): r["status"] for r in recs}
        recovery_summary[name] = {}
        for label, thr in (("primary", rc["threshold_m"]), ("exploratory", rc["exploratory_threshold_m"])):
            per_method = {meth: [] for meth in methods}
            for s in series:
                for meth in methods:
                    ev = classify_recovery(s["t"], s["pos_err"][meth], window, thr, rc["hold_s"], 0.05,
                                           status[(s["trial_id"], meth)])
                    ev.update({"scenario": name, "trial_id": s["trial_id"], "seed": s["seed"], "method": meth,
                               "status": status[(s["trial_id"], meth)], "fault_start_s": window[0],
                               "fault_end_s": window[1], "threshold_m": thr, "threshold_role": label,
                               "hold_s": rc["hold_s"]})
                    recovery_events.append(ev)
                    per_method[meth].append(ev)
            recovery_summary[name][f"{label}_threshold_{thr:.2f}m"] = {
                meth: summarize_recovery(evs) for meth, evs in per_method.items()}
        recovery_npz[f"{name}__t"] = series[0]["t"]
        recovery_npz[f"{name}__seeds"] = np.array([s["seed"] for s in series])
        recovery_npz[f"{name}__pos_err"] = np.stack(
            [np.stack([s["pos_err"][meth] for meth in methods]) for s in series]).astype(np.float32)
    recovery_npz["methods"] = np.array(methods)
    np.savez_compressed(results_dir / "recovery_errors.npz", **recovery_npz)

    print(f"\n=== Held-out generalization check ({protocol['heldout']['trials']} paired trials) ===")
    for name in protocol["heldout"]["scenarios"]:
        seeds = protocol["heldout"]["seed_base"][name] + np.arange(protocol["heldout"]["trials"])
        recs, _, m = run_batch(SCENARIOS_BY_NAME[name], seeds, noise, bundle, methods, "heldout", verbose=verbose)
        records += recs
        metas += m

    write_records_csv(results_dir / "trial_metrics.csv", records)
    with open(results_dir / "trial_episodes.json", "w") as f:
        json.dump(_jsonable(metas), f)

    ev_fields = ["scenario", "trial_id", "seed", "method", "status", "outcome", "breach_time_s", "recovery_time_s",
                 "recovery_duration_from_breach_s", "recovery_time_minus_fault_removal_s",
                 "above_threshold_at_onset", "fault_start_s", "fault_end_s", "threshold_m", "threshold_role", "hold_s"]
    with open(results_dir / "recovery_events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ev_fields)
        w.writeheader()
        for ev in recovery_events:
            w.writerow({k: ("" if ev.get(k) is None else ev.get(k)) for k in ev_fields})

    print("\n=== Summaries and paired statistics ===")
    batch_summary = summarize_records(records, "main", MAIN_METHODS)
    targeted_summary = summarize_records(records, "recovery", MAIN_METHODS)
    heldout_summary = summarize_records(records, "heldout", MAIN_METHODS)
    ablation_summary = {exp: summarize_records(records, exp, methods) for exp in ("main", "recovery", "heldout")}

    comparisons = [tuple(c) for c in protocol["comparisons"]]
    stats = {"design": {
        "unit": "trial; all methods are evaluated on the same simulated observations within a trial",
        "metric": "per-trial position RMSE (m)",
        "omnibus": "Friedman test across the four methods within each scenario (repeated measures)",
        "pairwise": "paired t-test and Wilcoxon signed-rank test on matched trials; Holm adjustment within each scenario",
        "difference_sign": "first method minus second method; negative favours the first method",
        "effect_size": "Cohen's d_z = mean paired difference / SD of paired differences",
        "equivalence": "not tested; non-significant differences are not evidence of equivalence",
        "pooling": "none; each scenario is analysed separately",
    }}
    for exp, names in (("main", protocol["main"]["scenarios"]), ("recovery", rc["scenarios"]),
                       ("heldout", protocol["heldout"]["scenarios"])):
        stats[exp] = {}
        for name in names:
            stats[exp][name] = scenario_analysis(metric_table(records, exp, name, MAIN_METHODS), MAIN_METHODS,
                                                 comparisons)
    stats["ablation_gated_ekf"] = {}
    for exp, names in (("main", protocol["main"]["scenarios"]), ("recovery", rc["scenarios"]),
                       ("heldout", protocol["heldout"]["scenarios"])):
        for name in names:
            t = metric_table(records, exp, name, ("ml_adaptive", "ekf_gated", "ekf"))
            stats["ablation_gated_ekf"][f"{exp}/{name}"] = scenario_analysis(
                t, ("ml_adaptive", "ekf_gated", "ekf"), [("ml_adaptive", "ekf_gated"), ("ekf_gated", "ekf")])

    run_tag = {"run_id": run_id, "protocol_version": protocol["protocol_version"], "mode": protocol["mode"]}
    _dump(results_dir / "batch_summary.json", {**run_tag, "experiment": "main", "units": {"pos": "cm", "heading": "deg"},
                                               "scenarios": batch_summary})
    _dump(results_dir / "targeted_summary.json", {**run_tag, "experiment": "recovery", "scenarios": targeted_summary})
    _dump(results_dir / "generalization_summary.json", {**run_tag, "experiment": "heldout",
                                                        "scope": "one held-out trajectory/fault condition",
                                                        "scenarios": heldout_summary})
    _dump(results_dir / "ablation_summary.json", {**run_tag, "note": "includes the supplementary gated EKF",
                                                  "experiments": ablation_summary})
    _dump(results_dir / "stats_summary.json", {**run_tag, **stats})
    _dump(results_dir / "recovery_summary.json", {**run_tag, "definition": {
        "threshold_m": rc["threshold_m"],
        "exploratory_threshold_m": rc["exploratory_threshold_m"],
        "exploratory_threshold_note": rc["exploratory_threshold_note"],
        "breach": "first sample after fault onset with position error above the threshold (diverged runs are 'invalid')",
        "sustained_recovery": f"first sample after the breach that starts {int(round(rc['hold_s'] / 0.05))} consecutive samples ({rc['hold_s']} s) at or below the threshold",
        "recovery_duration": "measured from the breach (loss of accuracy), not from fault removal",
        "outcomes": {"no_breach": "error never exceeded the threshold after onset",
                     "recovered": "breach followed by sustained recovery",
                     "not_recovered": "breach without sustained recovery before the trial ended",
                     "invalid": "estimator diverged"},
    }, "scenarios": recovery_summary})
    _dump(results_dir / "fault_verification.json", {**run_tag, "scenarios": {
        name: _aggregate_fault_checks([m for m in metas if m["scenario"] == name])
        for name in sorted({m["scenario"] for m in metas})}})

    print("\n=== Illustrative single trials ===")
    for name, seed in protocol["illustrative"].items():
        st = _single_trial_json(SCENARIOS_BY_NAME[name], seed, noise, bundle, methods, run_id)
        _dump(results_dir / f"single_trial_{name}.json", st)

    if not args.skip_timing:
        print("\n=== Timing benchmark ===")
        tp = protocol["timing"]
        eps = [generate_episode(SCENARIOS_BY_NAME[tp["scenario"]], tp["seed_base"] + i) for i in range(tp["episodes"])]
        timing = benchmark_methods(eps, noise, bundle, methods, warmup_episodes=tp["warmup_episodes"],
                                   torch_threads=tp["torch_threads"])
        timing.update({**run_tag, "scenario": tp["scenario"], "seeds": [tp["seed_base"], tp["seed_base"] + tp["episodes"] - 1],
                       "environment": environment_info(),
                       "caveat": "Python/NumPy/PyTorch timings on this workstation; they do not establish embedded-hardware performance"})
        _dump(results_dir / "timing_benchmark.json", timing)
        for m, s in timing["methods"].items():
            print(f"  {m:15s} median {s['median_us']:.1f} us/step  p95 {s['p95_us']:.1f} us/step")

    print("\nPosition RMSE (cm), mean [95% CI] over paired trials:")
    for s, by_m in batch_summary.items():
        print("  " + s + ": " + ", ".join(
            f"{m}={v['pos_rmse_cm']['mean']:.2f} [{v['pos_rmse_cm']['ci95_low']:.2f}, {v['pos_rmse_cm']['ci95_high']:.2f}]"
            for m, v in by_m.items()))
    print(f"Simulation complete (run_id {run_id}). Results saved to {results_dir}")


if __name__ == "__main__":
    main()
