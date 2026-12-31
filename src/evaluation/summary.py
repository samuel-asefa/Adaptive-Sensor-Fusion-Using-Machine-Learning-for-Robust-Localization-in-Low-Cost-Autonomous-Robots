import csv
import math

import numpy as np

from .statistics import describe

RECORD_FIELDS = (
    "experiment", "scenario", "trial_id", "seed", "method", "status", "diverged_step", "divergence_reason",
    "pos_rmse_m", "heading_rmse_deg", "peak_pos_err_m", "final_pos_err_m", "mean_pos_err_m",
    "n_ultrasonic_updates", "n_camera_updates", "n_gated", "min_wall_clearance_m", "observation_sha256",
)
INT_FIELDS = {"trial_id", "seed", "n_ultrasonic_updates", "n_camera_updates", "n_gated"}
FLOAT_FIELDS = {"pos_rmse_m", "heading_rmse_deg", "peak_pos_err_m", "final_pos_err_m", "mean_pos_err_m",
                "min_wall_clearance_m"}


def write_records_csv(path, records) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RECORD_FIELDS)
        w.writeheader()
        for r in records:
            row = {}
            for k in RECORD_FIELDS:
                v = r.get(k)
                if isinstance(v, float) and not math.isfinite(v):
                    v = "nan"
                row[k] = "" if v is None else v
            w.writerow(row)


def read_records_csv(path) -> list:
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rec = {}
            for k, v in row.items():
                if k in INT_FIELDS:
                    rec[k] = int(v)
                elif k in FLOAT_FIELDS:
                    rec[k] = float(v)
                elif k == "diverged_step":
                    rec[k] = int(v) if v else None
                else:
                    rec[k] = v if v != "" else None
            out.append(rec)
    return out


def _cm(desc: dict) -> dict:
    return {k: (v * 100.0 if k not in ("n",) and isinstance(v, float) else v) for k, v in desc.items()}


def summarize_records(records, experiment: str, methods) -> dict:
    out = {}
    scenarios = sorted({r["scenario"] for r in records if r["experiment"] == experiment},
                       key=lambda s: ["normal", "moderate", "severe"].index(s) if s in ("normal", "moderate", "severe") else 99)
    for s in scenarios:
        out[s] = {}
        for m in methods:
            rs = [r for r in records if r["experiment"] == experiment and r["scenario"] == s and r["method"] == m]
            ok = [r for r in rs if r["status"] == "ok"]
            statuses = {}
            for r in rs:
                statuses[r["status"]] = statuses.get(r["status"], 0) + 1
            rmse = [r["pos_rmse_m"] for r in ok]
            peaks = np.array([r["peak_pos_err_m"] for r in ok])
            entry = {
                "n_trials": len(rs),
                "status_counts": statuses,
                "unavailable_metrics": {
                    "count": len(rs) - len(ok),
                    "meaning": "trials whose estimate diverged (non-finite or >10 m error); metrics not computed and excluded from these descriptive statistics",
                },
                "pos_rmse_cm": _cm(describe(rmse)),
                "heading_rmse_deg": describe([r["heading_rmse_deg"] for r in ok]),
                "final_pos_err_cm": _cm(describe([r["final_pos_err_m"] for r in ok])),
                "peak_pos_err_cm": {
                    "mean_of_per_trial_peaks": float(peaks.mean() * 100) if peaks.size else None,
                    "sd_of_per_trial_peaks": float(peaks.std(ddof=1) * 100) if peaks.size > 1 else None,
                    "largest_across_all_trials": float(peaks.max() * 100) if peaks.size else None,
                    "trial_id_of_largest": int(ok[int(peaks.argmax())]["trial_id"]) if peaks.size else None,
                },
                "mean_ultrasonic_updates_per_trial": float(np.mean([r["n_ultrasonic_updates"] for r in ok])) if ok else None,
                "mean_camera_updates_per_trial": float(np.mean([r["n_camera_updates"] for r in ok])) if ok else None,
            }
            out[s][m] = entry
    return out


def metric_table(records, experiment: str, scenario: str, methods, metric: str = "pos_rmse_m") -> dict:
    table = {m: {} for m in methods}
    for r in records:
        if r["experiment"] == experiment and r["scenario"] == scenario and r["method"] in table:
            table[r["method"]][r["trial_id"]] = r[metric] if r["status"] == "ok" else float("nan")
    return table
