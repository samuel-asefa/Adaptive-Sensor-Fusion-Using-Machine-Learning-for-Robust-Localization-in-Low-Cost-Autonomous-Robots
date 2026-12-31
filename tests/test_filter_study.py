import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

import explain_filter_network
import run_filter_study as study
from helpers import nominal_noise
from src.fusion.ekf import ExtendedKalmanFilter
from src.fusion.filter_trained import ConstantPolicy, CovariancePolicy, FilterTrainedFusion, load_policies
from src.ml.dataset import PARTITION_SEED_BASE
from src.ml.features import Normalizer
from src.ml.filter_training import (LOG_SCALE_MAX, LOG_SCALE_MIN, ConstantScales, CovarianceNet, episode_batch,
                                    episode_losses, objective, run_filter)
from src.simulation.environment import generate_episode
from src.simulation.protocol import PROTOCOL as FIRST_STUDY
from src.simulation.scenario import SCENARIOS_BY_NAME

RESULTS = Path("results/filter_study")
NAMES = ("severe", "heldout_mixed", "camera_failure")


def _normalizer():
    return Normalizer(mean=np.linspace(0.0, 0.2, 12), scale=np.linspace(0.05, 0.4, 12))


def _episodes():
    return [generate_episode(SCENARIOS_BY_NAME[n], 900 + i) for i, n in enumerate(NAMES)]


def _compare(estimates, poses):
    d = np.abs(estimates - poses)
    d[..., 2] = np.abs((estimates[..., 2] - poses[..., 2] + np.pi) % (2 * np.pi) - np.pi)
    assert d.max() < 1e-9


def test_differentiable_filter_matches_the_study_filter():
    eps, noise = _episodes(), nominal_noise()
    poses, _, _ = run_filter(episode_batch(eps), noise, ConstantScales().double(), _normalizer())
    for i, ep in enumerate(eps):
        f = ExtendedKalmanFilter(noise, ep.initial_estimate)
        _compare(np.array([f.step(m) for m in ep.measurements()]), poses[i].detach().numpy())


def test_trained_network_runs_identically_in_training_and_deployment():
    torch.manual_seed(3)
    net, eps, noise, norm = CovarianceNet().double(), _episodes(), nominal_noise(), _normalizer()
    torch.nn.init.normal_(net.network[-1].weight, std=0.3)
    poses, _, logs = run_filter(episode_batch(eps), noise, net, norm)
    layers = [{"weight": m.weight.tolist(), "bias": m.bias.tolist()} for m in net.network if isinstance(m, torch.nn.Linear)]
    for i, ep in enumerate(eps):
        f = FilterTrainedFusion(CovariancePolicy(layers, LOG_SCALE_MIN, LOG_SCALE_MAX, norm), noise, ep.initial_estimate)
        out, scales = [], []
        for m in ep.measurements():
            out.append(f.step(m))
            scales.append(np.log(f.scales))
        _compare(np.array(out), poses[i].detach().numpy())
        np.testing.assert_allclose(np.array(scales), logs[i].detach().numpy(), atol=1e-8)


def test_error_gradient_reaches_every_sensor_setting():
    model = ConstantScales().double()
    batch = episode_batch(_episodes())
    poses, covs, _ = run_filter(batch, nominal_noise(), model, _normalizer())
    rmse, nll, _ = episode_losses(poses, covs, batch["truth"])
    loss = objective(rmse, nll, 0.02)
    loss.backward()
    grad = model.log_scales.grad.numpy().copy()
    for j in range(4):
        def value(step):
            other = ConstantScales().double()
            other.log_scales.data[j] = step
            p, c, _ = run_filter(batch, nominal_noise(), other, _normalizer())
            r, n, _ = episode_losses(p, c, batch["truth"])
            return objective(r, n, 0.02).item()
        assert grad[j] == pytest.approx((value(1e-5) - value(-1e-5)) / 2e-5, rel=1e-3, abs=1e-7)


def test_zero_log_scale_is_the_fixed_filter():
    ep, noise = _episodes()[0], nominal_noise()
    a, b = ExtendedKalmanFilter(noise, ep.initial_estimate), FilterTrainedFusion(ConstantPolicy(np.zeros(4)), noise, ep.initial_estimate)
    for m in ep.measurements():
        np.testing.assert_array_equal(a.step(m), b.step(m))


def test_study_seeds_are_disjoint_from_everything_earlier():
    span = lambda base, n: set(range(base, base + n))
    study_seeds = [span(b, study.PROTOCOL["trials"]) for b in study.PROTOCOL["seed_base"].values()]
    used = [span(b, 1000) for b in PARTITION_SEED_BASE.values()]
    used += [span(b, 1000) for block in ("main", "recovery", "heldout") for b in FIRST_STUDY[block]["seed_base"].values()]
    used += [span(FIRST_STUDY["timing"]["seed_base"], 1000), span(explain_filter_network.SEED_BASE, 1000)]
    used += [span(b, 1000) for b in (50_000_000, 60_000_000, 61_000_000, 62_000_000, 70_000_000, 70_100_000)]
    for i, a in enumerate(study_seeds):
        assert not any(a & b for b in used + study_seeds[i + 1:])


def test_saved_policy_loads_and_has_the_reported_size():
    p = load_policies("models/filter_trained.json")
    assert p["selected_seed"] in p["networks"]
    assert {r["parameters"] for r in p["meta"]["runs"]} == {1012}
    assert p["meta"]["tuned_constants"]["history"]["best_epoch"] < p["meta"]["tuned_constants"]["history"]["epochs"]


def test_saved_summary_recomputes_from_trial_records():
    summary = json.loads((RESULTS / "summary.json").read_text())["scenarios"]
    values = {}
    with open(RESULTS / "trials.csv") as f:
        for r in csv.DictReader(f):
            assert r["status"] == "ok"
            values.setdefault((r["scenario"], r["method"]), []).append(float(r["pos_rmse_m"]))
    for (sc, m), v in values.items():
        assert len(v) == study.PROTOCOL["trials"]
        assert summary[sc][m]["pos_rmse_m"]["mean"] == pytest.approx(np.mean(v), rel=1e-12)
