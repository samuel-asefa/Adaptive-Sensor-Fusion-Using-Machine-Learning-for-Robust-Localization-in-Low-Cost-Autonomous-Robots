import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

import run_filter_study as study
from src.fusion.models import SENSORS
from src.sensors.camera import CameraSensor
from src.simulation.environment import generate_episode
from src.simulation.scenario import SCENARIOS_BY_NAME

SEED_BASE = 71_000_000
SCENARIOS = ("normal", "moderate", "severe", "imu_drift")
NETWORKS = ("ml_adaptive", "filter_trained")
FEATURE_BINS = (10, 20, 30, 40, 55, 70, 85, 100, 115, 130, 151)
DONOR = {"ml_adaptive": "filter_trained", "filter_trained": "ml_adaptive"}


def scales(estimator):
    if hasattr(estimator, "covariance_scale"):
        return np.array([estimator.covariance_scale(s) for s in SENSORS])
    return np.asarray(estimator.scales, dtype=float)


def run(args):
    scenario, index, method, swap = args
    ep = generate_episode(SCENARIOS_BY_NAME[scenario], SEED_BASE + index)
    est, donor = study._estimator(method, ep), study._estimator(DONOR[method], ep)
    original = est.measurement_R
    position = SENSORS.index(swap) if swap else None

    def measurement_R(sensor, innovation, HPHt):
        if sensor == swap:
            return np.eye(1 if sensor != "camera" else 2) * est.noise.base_R(sensor) * scales(donor)[position]
        return original(sensor, innovation, HPHt)

    est.measurement_R = measurement_R
    err, used = [], []
    for k, m in enumerate(ep.measurements()):
        if swap:
            donor.step(m)
        est.step(m)
        err.append(np.sum((est.state[:2] - ep.true_pose[k + 1, :2]) ** 2))
        used.append(scales(est))
    info = np.stack([ep.cam_features, ep.cam_valid, ep.us_valid, np.abs(ep.truth["us_reflection"]) > 0], axis=1).astype(float)
    return float(np.sqrt(np.mean(err))), np.array(used), info


def main():
    parser = argparse.ArgumentParser(description="Describe what each network learned and swap one sensor's trust between them")
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--output", default="results/filter_study/explanation.json")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    init = ("models/confidence_net.pth", "models/filter_trained.json")
    out = {"runs": args.runs, "first_seed": SEED_BASE, "note": "descriptive; seeds separate from the study", "swap_rmse_cm": {}, "trust": {}}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=study._init, initargs=init) as pool:
        for method in NETWORKS:
            kept = []
            for sc in SCENARIOS:
                row = {}
                for swap in (None, *SENSORS):
                    res = list(pool.map(run, [(sc, i, method, swap) for i in range(args.runs)], chunksize=5))
                    row[swap or "none"] = round(100 * float(np.mean([r[0] for r in res])), 2)
                    if swap is None and sc != "imu_drift":
                        kept += [(r[1], r[2]) for r in res]
                out["swap_rmse_cm"].setdefault(sc, {})[method] = row
                print(sc, method, row, flush=True)
            used, info = np.concatenate([k[0] for k in kept]), np.concatenate([k[1] for k in kept])
            study._init(*init)
            noise = study._STATE["bundle"].noise
            sigma = np.sqrt(used * np.array([noise.base_R(s) for s in SENSORS]))
            cam = []
            for lo, hi in zip(FEATURE_BINS[:-1], FEATURE_BINS[1:]):
                m = (info[:, 1] > 0) & (info[:, 0] >= lo) & (info[:, 0] < hi)
                if m.sum() < 200:
                    continue
                q = np.percentile(sigma[m, 3], [25, 50, 75]) * 100
                f = float(info[m, 0].mean())
                cam.append({"tags": round(f, 1), "q1": round(q[0], 2), "median": round(q[1], 2), "q3": round(q[2], 2), "true": round(
                    100 * (CameraSensor.SIGMA_BASE + (CameraSensor.SIGMA_POOR - CameraSensor.SIGMA_BASE) * (1 - f / CameraSensor.F_MAX)), 2)})
            ok = info[:, 2] > 0
            med = lambda mask, i: round(float(np.median(used[mask, i])), 3)
            out["trust"][method] = {"camera_sigma_cm": cam, "sonar_clean": med(ok & (info[:, 3] == 0), 2), "sonar_false": med(ok & (info[:, 3] > 0), 2),
                                    "gyro": med(np.ones(len(used), bool), 1), "wheels": med(np.ones(len(used), bool), 0)}
    Path(args.output).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["trust"], indent=0)[:2600])


if __name__ == "__main__":
    main()
