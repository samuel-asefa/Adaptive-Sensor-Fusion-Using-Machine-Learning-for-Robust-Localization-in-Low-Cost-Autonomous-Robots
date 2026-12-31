import numpy as np

OUTCOMES = ("no_breach", "recovered", "not_recovered", "invalid")


def classify_recovery(t: np.ndarray, pos_err: np.ndarray, fault_window, threshold_m: float, hold_s: float,
                      dt: float, status: str = "ok") -> dict:
    t = np.asarray(t, dtype=float)
    err = np.asarray(pos_err, dtype=float)
    onset, removal = float(fault_window[0]), float(fault_window[1])
    out = {"outcome": None, "breach_time_s": None, "recovery_time_s": None,
           "recovery_duration_from_breach_s": None, "recovery_time_minus_fault_removal_s": None,
           "above_threshold_at_onset": None}
    if status != "ok":
        out["outcome"] = "invalid"
        return out
    above = ~(err <= threshold_m)
    onset_idx = int(np.searchsorted(t, onset + 1e-9))
    out["above_threshold_at_onset"] = bool(above[onset_idx - 1]) if onset_idx > 0 else False
    after = np.flatnonzero(above[onset_idx:])
    if after.size == 0:
        out["outcome"] = "no_breach"
        return out
    b = onset_idx + int(after[0])
    out["breach_time_s"] = float(t[b])
    hold = int(round(hold_s / dt))
    for j in range(b + 1, len(t) - hold + 1):
        if not above[j:j + hold].any():
            out.update({
                "outcome": "recovered",
                "recovery_time_s": float(t[j]),
                "recovery_duration_from_breach_s": float(t[j] - t[b]),
                "recovery_time_minus_fault_removal_s": float(t[j] - removal),
            })
            return out
    out["outcome"] = "not_recovered"
    return out


def summarize_recovery(events: list) -> dict:
    outcomes = [e["outcome"] for e in events]
    durations = np.array([e["recovery_duration_from_breach_s"] for e in events if e["outcome"] == "recovered"], float)
    after_removal = np.array([e["recovery_time_minus_fault_removal_s"] for e in events if e["outcome"] == "recovered"], float)
    n = len(events)
    summary = {"n_trials": n}
    for o in OUTCOMES:
        summary[f"n_{o}"] = int(sum(1 for x in outcomes if x == o))
    n_breach = summary["n_recovered"] + summary["n_not_recovered"]
    summary["n_breached"] = n_breach
    summary["recovered_fraction_of_breached"] = (summary["n_recovered"] / n_breach) if n_breach else None
    summary["n_above_threshold_at_onset"] = int(sum(1 for e in events if e.get("above_threshold_at_onset")))
    if durations.size:
        summary["recovery_duration_from_breach_s"] = {
            "n": int(durations.size),
            "mean": float(durations.mean()),
            "median": float(np.median(durations)),
            "sd": float(durations.std(ddof=1)) if durations.size > 1 else None,
            "min": float(durations.min()),
            "max": float(durations.max()),
        }
        summary["recovery_time_minus_fault_removal_s"] = {
            "n": int(after_removal.size),
            "mean": float(after_removal.mean()),
            "median": float(np.median(after_removal)),
            "n_recovered_before_fault_removal": int((after_removal < 0).sum()),
        }
    else:
        summary["recovery_duration_from_breach_s"] = None
        summary["recovery_time_minus_fault_removal_s"] = None
    return summary
