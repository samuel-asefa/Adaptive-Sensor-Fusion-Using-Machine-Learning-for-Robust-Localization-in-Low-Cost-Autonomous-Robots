import math

import numpy as np
from scipy import stats

LOG10_MIN_DOUBLE = math.log10(np.finfo(float).tiny)


def describe(values) -> dict:
    x = np.asarray(values, dtype=float)
    n = int(x.size)
    if n == 0:
        return {"n": 0}
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    half = float(stats.t.ppf(0.975, n - 1) * se) if n > 1 else float("nan")
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {
        "n": n,
        "mean": float(x.mean()),
        "sd": sd,
        "se": se,
        "ci95_low": float(x.mean() - half),
        "ci95_high": float(x.mean() + half),
        "median": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def p_value_entry(log_p: float) -> dict:
    log10_p = float(log_p / math.log(10.0))
    if log10_p < LOG10_MIN_DOUBLE:
        return {"p": None, "log10_p": log10_p, "underflow": True,
                "note": "p below the smallest positive double; reported as log10(p)"}
    return {"p": float(10.0 ** log10_p), "log10_p": log10_p, "underflow": False}


def _log_two_sided_t(t_stat: float, df: int) -> float:
    return math.log(2.0) + float(stats.t.logsf(abs(t_stat), df))


def _log_two_sided_z(z: float) -> float:
    return math.log(2.0) + float(stats.norm.logsf(abs(z)))


def paired_comparison(a, b) -> dict:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    n = int(d.size)
    desc = describe(d)
    sd = desc["sd"]
    t_stat = desc["mean"] / desc["se"] if desc["se"] > 0 else float("inf") * np.sign(desc["mean"])
    out = {
        "n_pairs": n,
        "mean_difference": desc["mean"],
        "sd_difference": sd,
        "se_difference": desc["se"],
        "ci95_difference": [desc["ci95_low"], desc["ci95_high"]],
        "median_difference": desc["median"],
        "cohens_dz": float(desc["mean"] / sd) if sd > 0 else None,
        "fraction_first_lower": float((np.sum(d < 0) + 0.5 * np.sum(d == 0)) / n),
        "paired_t": {"t": float(t_stat), "df": n - 1, **p_value_entry(_log_two_sided_t(t_stat, n - 1))},
    }
    nz = d[d != 0]
    if nz.size >= 10:
        w = stats.wilcoxon(a, b, zero_method="wilcox", method="approx")
        out["wilcoxon_signed_rank"] = {"W": float(w.statistic), "z": float(w.zstatistic),
                                       "n_nonzero": int(nz.size),
                                       **p_value_entry(_log_two_sided_z(float(w.zstatistic)))}
    else:
        out["wilcoxon_signed_rank"] = None
    return out


def holm_adjust(log_ps: dict) -> dict:
    keys = sorted(log_ps, key=lambda k: log_ps[k])
    m = len(keys)
    adjusted, running = {}, -math.inf
    for i, k in enumerate(keys):
        val = min(0.0, math.log(m - i) + log_ps[k])
        running = max(running, val)
        adjusted[k] = running
    return {k: p_value_entry(v) for k, v in adjusted.items()}


def friedman(matrix: np.ndarray) -> dict:
    res = stats.friedmanchisquare(*[matrix[:, j] for j in range(matrix.shape[1])])
    df = matrix.shape[1] - 1
    return {"chi2": float(res.statistic), "df": df, "n_blocks": int(matrix.shape[0]),
            **p_value_entry(float(stats.chi2.logsf(res.statistic, df)))}


def scenario_analysis(table: dict, methods, comparisons, metric: str = "pos_rmse_m") -> dict:
    trial_ids = sorted(set.intersection(*[set(table[m]) for m in methods]))
    complete = [i for i in trial_ids if all(np.isfinite(table[m][i]) for m in methods)]
    n_all = len(set.union(*[set(table[m]) for m in methods]))
    result = {
        "metric": metric,
        "n_trials": n_all,
        "n_complete_cases": len(complete),
        "n_excluded_nonfinite": n_all - len(complete),
        "per_method": {m: describe([table[m][i] for i in complete]) for m in methods},
    }
    if len(complete) < 3:
        return result
    matrix = np.array([[table[m][i] for m in methods] for i in complete])
    result["friedman"] = friedman(matrix)
    comps = {}
    for a, b in comparisons:
        comps[f"{a}_minus_{b}"] = paired_comparison([table[a][i] for i in complete], [table[b][i] for i in complete])
    holm_t = holm_adjust({k: v["paired_t"]["log10_p"] * math.log(10.0) for k, v in comps.items()})
    wil = {k: v["wilcoxon_signed_rank"]["log10_p"] * math.log(10.0)
           for k, v in comps.items() if v["wilcoxon_signed_rank"] is not None}
    holm_w = holm_adjust(wil) if wil else {}
    for k in comps:
        comps[k]["paired_t"]["holm_adjusted"] = holm_t[k]
        if k in holm_w:
            comps[k]["wilcoxon_signed_rank"]["holm_adjusted"] = holm_w[k]
    result["comparisons"] = comps
    return result
