import argparse
import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch

import run_filter_study as study
from src.fusion.filter_trained import load_policies
from src.ml.model_io import load_bundle
from src.simulation.environment import generate_episode
from src.simulation.runner import run_method
from src.simulation.scenario import SCENARIOS_BY_NAME

SITE = Path("site")
SITE_METHODS = ("dead_reckoning", "ekf", "adaptive_ekf", "ml_adaptive", "ekf_tuned", "filter_trained")
CLOUD_METHODS = ("dead_reckoning", "ekf", "ml_adaptive", "filter_trained")
CLOUD_TRIALS = 500
STORY = ("normal", "severe")


def fold_batch_norm(model):
    out, mods = [], list(model.network)
    for i, m in enumerate(mods):
        if not isinstance(m, torch.nn.Linear):
            continue
        w, b = m.weight.detach().double(), m.bias.detach().double()
        bn = mods[i + 1] if i + 1 < len(mods) and isinstance(mods[i + 1], torch.nn.BatchNorm1d) else None
        if bn is not None:
            g = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
            b = (b - bn.running_mean.double()) * g + bn.bias.detach().double()
            w = w * g[:, None]
        out.append({"weight": w.tolist(), "bias": b.tolist()})
    return out


def model_json(bundle, policies):
    meta = policies["meta"]
    chosen = next(r for r in meta["runs"] if r["seed"] == policies["selected_seed"])
    noise = {k: v for k, v in bundle.noise.to_dict().items() if k != "calibration"}
    return {
        "noise": noise, "normalizer": bundle.normalizer.to_dict(), "features": meta["feature_schema"]["names"],
        "graded": {"kind": "grade", "layers": fold_batch_norm(bundle.model)},
        "steered": {"kind": "steer", "layers": chosen["layers"], "min": meta["log_scale_min"], "max": meta["log_scale_max"]},
        "tuned": meta["tuned_constants"]["scales"],
    }


def run_all(episode, methods):
    meas, truth = episode.measurements(), episode.true_pose[1:]
    out = {}
    for m in methods:
        est = study._estimator(m, episode)
        cov, scales = [], []
        step = est.step

        def wrapped(x, est=est, step=step, cov=cov, scales=scales):
            step(x)
            cov.append([0.0] * 3 if not hasattr(est, "P") else [est.P[0, 0], est.P[0, 1], est.P[1, 1]])
            if hasattr(est, "covariance_scale"):
                scales.append([est.covariance_scale(s) for s in ("encoder", "imu", "ultrasonic", "camera")])
            elif hasattr(est, "scales"):
                scales.append(est.scales.tolist())
        est.step = wrapped
        run = run_method(est, meas, truth)
        out[m] = {"pose": run["estimate"], "cov": np.array(cov), "scales": np.array(scales) if scales else None}
    return out


def typical_trial(results_dir, scenario):
    with open(results_dir / "trials.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["scenario"] == scenario and r["method"] in CLOUD_METHODS]
    off = {}
    for m in CLOUD_METHODS:
        ordered = sorted((float(r["pos_rmse_m"]), int(r["trial_id"])) for r in rows if r["method"] == m)
        for rank, (_, trial) in enumerate(ordered):
            off[trial] = max(off.get(trial, 0.0), abs(rank / (len(ordered) - 1) - 0.5))
    return min(off, key=off.get)


def nan_list(a, digits=None):
    a = np.asarray(a, dtype=float)
    return [None if not np.isfinite(v) else (round(float(v), digits) if digits is not None else float(v)) for v in a]


def measurement_columns(ep, digits=None):
    return {
        "v": nan_list(ep.commands[:, 0], digits), "w": nan_list(ep.commands[:, 1], digits),
        "encoder": nan_list(ep.encoder_ds, digits), "gyro": nan_list(ep.gyro_omega, digits),
        "us": nan_list(ep.us_range, digits), "usOk": ep.us_valid.astype(int).tolist(),
        "cx": nan_list(ep.cam_px, digits), "cy": nan_list(ep.cam_py, digits),
        "camOk": ep.cam_valid.astype(int).tolist(), "features": ep.cam_features.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Export real runs, results and networks for the site")
    parser.add_argument("--results_dir", default="results/filter_study")
    parser.add_argument("--model_path", default="models/confidence_net.pth")
    parser.add_argument("--policy_path", default="models/filter_trained.json")
    parser.add_argument("--fixtures_only", action="store_true")
    args = parser.parse_args()
    study._init(args.model_path, args.policy_path)
    bundle, policies = load_bundle(args.model_path), load_policies(args.policy_path)
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "data" / "model.json").write_text(json.dumps(model_json(bundle, policies), separators=(",", ":")))

    fixtures = []
    for name, seed in (("severe", 77_000_001), ("heldout_mixed", 77_000_002)):
        ep = generate_episode(SCENARIOS_BY_NAME[name], seed)
        runs = run_all(ep, SITE_METHODS)
        fixtures.append({"scenario": name, "seed": seed, "initial": ep.initial_estimate.tolist(),
                         "measurements": measurement_columns(ep),
                         "expected": {m: {"pose": r["pose"].tolist(), "cov": r["cov"].tolist(),
                                          "scales": None if r["scales"] is None else r["scales"].tolist()}
                                      for m, r in runs.items()}})
    (SITE / "tests").mkdir(exist_ok=True)
    (SITE / "tests" / "python-runs.json").write_text(json.dumps(fixtures, separators=(",", ":")))
    if args.fixtures_only:
        return

    res = Path(args.results_dir)
    protocol = json.loads((res / "protocol.json").read_text())
    if protocol["protocol"]["mode"] != "full":
        raise SystemExit("the site needs the full study, not a smoke run")
    summary = json.loads((res / "summary.json").read_text())
    stats = json.loads((res / "statistics.json").read_text())

    story = {}
    for name in STORY:
        key, trial, sc = name, typical_trial(res, name), SCENARIOS_BY_NAME[name]
        ep = generate_episode(sc, study.PROTOCOL["seed_base"][name] + trial)
        runs = run_all(ep, SITE_METHODS)
        story[key] = {
            "scenario": name, "seed": ep.seed, "trial": trial, "chosen": "closest to the median for all four plotted methods", "initial": nan_list(ep.initial_estimate, 5),
            "faults": {k: list(v) for k, v in sc.fault_windows().items() if v is not None},
            "measurements": measurement_columns(ep, 5),
            "light": nan_list(ep.truth["lighting"], 3), "slip": nan_list(ep.truth["slip"], 3), "bias": nan_list(ep.truth["gyro_bias"], 5),
            "truth": [nan_list(p, 4) for p in ep.true_pose],
            "methods": {m: {"pose": [nan_list(p, 4) for p in r["pose"]], "cov": [nan_list(c, 7) for c in r["cov"]],
                            **({} if r["scales"] is None or m == "ekf_tuned" else {"scales": [nan_list(s, 3) for s in r["scales"]]})}
                        for m, r in runs.items()},
        }
    (SITE / "data" / "runs.json").write_text(json.dumps(story, separators=(",", ":")))

    z = np.load(res / "error_clouds.npz")
    names = list(z["methods"])
    idx = [names.index(m) for m in CLOUD_METHODS]
    cloud = z["severe"][:CLOUD_TRIALS, idx].astype("<i2")
    (SITE / "data" / "cloud.bin").write_bytes(np.transpose(cloud, (1, 2, 0, 3)).tobytes())

    table = {sc: {m: {"mean": round(100 * v["pos_rmse_m"]["mean"], 2), "lo": round(100 * v["pos_rmse_m"]["ci95_low"], 2),
                      "hi": round(100 * v["pos_rmse_m"]["ci95_high"], 2), "peak": round(100 * v["mean_trial_peak_m"], 1),
                      "nees": None if v["mean_position_nees"] is None else round(v["mean_position_nees"], 1)}
                  for m, v in by.items()} for sc, by in summary["scenarios"].items()}
    pairs = {sc: {k: {"diff": round(100 * c["mean_difference"], 2), "lo": round(100 * c["ci95_difference"][0], 2),
                      "hi": round(100 * c["ci95_difference"][1], 2), "wins": round(100 * c["fraction_first_lower"], 1),
                          "clear": bool(all(c[t]["holm_adjusted"]["log10_p"] < np.log10(0.05) for t in ("paired_t", "wilcoxon_signed_rank")))}
                  for k, c in s["comparisons"].items()} for sc, s in stats["scenarios"].items()}
    explanation = json.loads((res / "explanation.json").read_text())
    (SITE / "data" / "results.json").write_text(json.dumps({
        "swap": explanation["swap_rmse_cm"], "trust": explanation["trust"],
        "run_id": summary["run_id"], "trials": protocol["protocol"]["trials"], "table": table, "pairs": pairs,
        "cloud": {"methods": list(CLOUD_METHODS), "trials": CLOUD_TRIALS, "frames": int(cloud.shape[2]), "hz": 4},
        "loop": json.loads((res / "closed_loop.json").read_text()) if (res / "closed_loop.json").exists() else None,
    }, separators=(",", ":")))
    for p in sorted((SITE / "data").iterdir()):
        print(f"{p}  {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
