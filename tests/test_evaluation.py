import math

import numpy as np
import pytest
from scipy import stats

from helpers import nominal_noise
from src.evaluation.recovery import classify_recovery, summarize_recovery
from src.evaluation.statistics import describe, holm_adjust, paired_comparison, scenario_analysis
from src.evaluation.summary import metric_table, read_records_csv, summarize_records, write_records_csv
from src.simulation.runner import run_batch
from src.simulation.scenario import NORMAL_SCENARIO

T = np.round(np.arange(1, 301) * 0.05, 10)
WINDOW = (5.0, 10.0)


def test_recovery_never_breached():
    ev = classify_recovery(T, np.full(300, 0.05), WINDOW, 0.15, 1.0, 0.05)
    assert ev["outcome"] == "no_breach" and ev["breach_time_s"] is None and ev["recovery_time_s"] is None


def test_recovery_breach_then_sustained_recovery():
    err = np.full(300, 0.05)
    err[(T > 6.0) & (T <= 8.0)] = 0.3
    err[(T > 8.5) & (T <= 8.6)] = 0.3
    ev = classify_recovery(T, err, WINDOW, 0.15, 1.0, 0.05)
    assert ev["outcome"] == "recovered"
    assert ev["breach_time_s"] == pytest.approx(6.05)
    assert ev["recovery_time_s"] == pytest.approx(8.65)
    assert ev["recovery_duration_from_breach_s"] == pytest.approx(2.6)
    assert ev["recovery_time_minus_fault_removal_s"] == pytest.approx(-1.35)


def test_recovery_breach_without_recovery():
    err = np.full(300, 0.05)
    err[T > 7.0] = 0.3
    err[T > 14.5] = 0.05
    ev = classify_recovery(T, err, WINDOW, 0.15, 1.0, 0.05)
    assert ev["outcome"] == "not_recovered" and ev["breach_time_s"] == pytest.approx(7.05)


def test_recovery_ignores_pre_fault_samples_and_flags_onset_state():
    err = np.full(300, 0.05)
    err[T <= 5.0] = 0.4
    ev = classify_recovery(T, err, WINDOW, 0.15, 1.0, 0.05)
    assert ev["outcome"] == "no_breach" and ev["above_threshold_at_onset"] is True
    err = np.full(300, 0.05)
    err[100:] = np.nan
    assert classify_recovery(T, err, WINDOW, 0.15, 1.0, 0.05)["outcome"] == "not_recovered"
    assert classify_recovery(T, err, WINDOW, 0.15, 1.0, 0.05, status="diverged")["outcome"] == "invalid"


def test_recovery_summary_keeps_denominators():
    evs = [{"outcome": "no_breach"}, {"outcome": "not_recovered", "breach_time_s": 6.0},
           {"outcome": "recovered", "recovery_duration_from_breach_s": 2.0, "recovery_time_minus_fault_removal_s": 1.0},
           {"outcome": "recovered", "recovery_duration_from_breach_s": 4.0, "recovery_time_minus_fault_removal_s": -1.0},
           {"outcome": "invalid"}]
    s = summarize_recovery(evs)
    assert (s["n_trials"], s["n_no_breach"], s["n_recovered"], s["n_not_recovered"], s["n_invalid"]) == (5, 1, 2, 1, 1)
    assert s["n_breached"] == 3 and s["recovered_fraction_of_breached"] == pytest.approx(2 / 3)
    assert s["recovery_duration_from_breach_s"]["mean"] == pytest.approx(3.0)
    assert s["recovery_time_minus_fault_removal_s"]["n_recovered_before_fault_removal"] == 1


def test_describe_distinguishes_sd_se_ci():
    x = np.array([1.0, 2.0, 3.0, 4.0, 10.0])
    d = describe(x)
    assert d["sd"] == pytest.approx(np.std(x, ddof=1))
    assert d["se"] == pytest.approx(np.std(x, ddof=1) / math.sqrt(5))
    half = stats.t.ppf(0.975, 4) * d["se"]
    assert d["ci95_low"] == pytest.approx(x.mean() - half) and d["ci95_high"] == pytest.approx(x.mean() + half)


def test_paired_comparison_matches_scipy_and_handles_underflow():
    rng = np.random.default_rng(0)
    b = rng.normal(5, 1, 200)
    a = b - 0.1 + rng.normal(0, 0.5, 200)
    c = paired_comparison(a, b)
    ref = stats.ttest_rel(a, b)
    assert c["paired_t"]["t"] == pytest.approx(ref.statistic)
    assert c["paired_t"]["p"] == pytest.approx(ref.pvalue, rel=1e-6)
    assert c["cohens_dz"] == pytest.approx(np.mean(a - b) / np.std(a - b, ddof=1))
    big = paired_comparison(b - 3.0 + rng.normal(0, 0.01, 200), b)
    assert big["paired_t"]["underflow"] is True and big["paired_t"]["p"] is None
    assert big["paired_t"]["log10_p"] < -308


def test_holm_adjustment_is_monotone_and_bounded():
    adj = holm_adjust({"a": math.log(0.01), "b": math.log(0.04), "c": math.log(0.5)})
    assert adj["a"]["p"] == pytest.approx(0.03)
    assert adj["b"]["p"] == pytest.approx(0.08)
    assert adj["c"]["p"] == pytest.approx(0.5)


def test_summary_statistics_recompute_from_raw_trial_records(tmp_path):
    methods = ("dead_reckoning", "ekf", "adaptive_ekf")
    recs, _, _ = run_batch(NORMAL_SCENARIO, [7, 8, 9, 10], nominal_noise(), None, methods=methods,
                           experiment="main", verbose=False)
    path = tmp_path / "trials.csv"
    write_records_csv(path, recs)
    back = read_records_csv(path)
    assert summarize_records(back, "main", methods) == summarize_records(recs, "main", methods)
    t1 = metric_table(back, "main", "normal", methods)
    a = scenario_analysis(t1, methods, [("ekf", "dead_reckoning")])
    assert a["per_method"]["ekf"]["mean"] == pytest.approx(np.mean([r["pos_rmse_m"] for r in recs if r["method"] == "ekf"]))
    assert a["comparisons"]["ekf_minus_dead_reckoning"]["n_pairs"] == 4
