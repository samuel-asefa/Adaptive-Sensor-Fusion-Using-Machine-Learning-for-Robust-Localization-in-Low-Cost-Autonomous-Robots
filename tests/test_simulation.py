import dataclasses

import numpy as np
import pytest

import src.simulation.runner as runner
from helpers import nominal_noise
from src.simulation.environment import generate_episode
from src.simulation.scenario import (CAMERA_FAILURE_ONLY, IMU_DRIFT_ONLY, NORMAL_SCENARIO, SCENARIOS_BY_NAME,
                                     SEVERE_SCENARIO, WHEEL_SLIP_ONLY, make_trajectory, window_mask)


def test_seeded_episode_is_reproducible():
    a = generate_episode(SEVERE_SCENARIO, 1234)
    b = generate_episode(SEVERE_SCENARIO, 1234)
    c = generate_episode(SEVERE_SCENARIO, 1235)
    assert a.observation_digest() == b.observation_digest()
    np.testing.assert_array_equal(a.true_pose, b.true_pose)
    assert a.observation_digest() != c.observation_digest()


def test_commanded_and_actual_motion_differ():
    ep = generate_episode(NORMAL_SCENARIO, 4)
    assert np.std(ep.truth["v_actual"] - ep.commands[:, 0]) > 0.005
    assert np.std(ep.truth["omega_actual"] - ep.commands[:, 1]) > 0.005


def test_trajectory_step_counts_are_exact():
    for sc in SCENARIOS_BY_NAME.values():
        assert len(make_trajectory(sc)) == int(round(sc.duration_s / 0.05))


def test_benchmark_trajectories_stay_inside_arena():
    for sc in SCENARIOS_BY_NAME.values():
        for seed in range(30):
            assert generate_episode(sc, seed).min_wall_clearance > 0.1


def test_paired_trial_shares_identical_observations(monkeypatch):
    seen = {}
    original = runner.run_method

    def spy(estimator, measurements, true_pose):
        seen[type(estimator).__name__ + str(getattr(estimator, "gate_probability", ""))] = measurements
        return original(estimator, measurements, true_pose)

    monkeypatch.setattr(runner, "run_method", spy)
    ep = generate_episode(SEVERE_SCENARIO, 21)
    runner.run_trial(ep, nominal_noise(), None, methods=("dead_reckoning", "ekf", "adaptive_ekf", "ekf_gated"))
    lists = list(seen.values())
    assert len(lists) == 4
    assert all(l is lists[0] for l in lists)
    recs, _, _ = runner.run_batch(SEVERE_SCENARIO, [21], nominal_noise(), None,
                                  methods=("dead_reckoning", "ekf"), verbose=False)
    assert len({r["observation_sha256"] for r in recs}) == 1
    assert recs[0]["observation_sha256"] == ep.observation_digest()


def test_fault_windows_affect_intended_sensors_at_saved_times():
    ep = generate_episode(CAMERA_FAILURE_ONLY, 31)
    mask = ep.fault_active["camera_failure"]
    np.testing.assert_array_equal(~ep.cam_valid, mask)
    assert ep.t[mask][0] == pytest.approx(5.05) and ep.t[mask][-1] == pytest.approx(12.0)
    ep = generate_episode(IMU_DRIFT_ONLY, 32)
    np.testing.assert_array_equal(ep.truth["drift_active"], ep.fault_active["imu_drift"])
    ep = generate_episode(WHEEL_SLIP_ONLY, 33)
    m = ep.fault_active["wheel_slip"]
    assert np.all(ep.truth["slip_prob"][m] == 0.25) and np.all(ep.truth["slip_prob"][~m] == 0.02)
    assert ep.truth["slip"][m].mean() > 3 * ep.truth["slip"][~m].mean()
    check = ep.fault_check()["wheel_slip"]
    assert check["n_active_steps"] == check["expected_active_steps"] == 100


def test_window_mask_uses_measurement_times():
    m = window_mask((1.0, 2.0), 60, 0.05)
    assert m.sum() == 20 and m[20] and not m[19] and m[39] and not m[40]


def test_explicit_zero_overrides_are_respected():
    sc = dataclasses.replace(WHEEL_SLIP_ONLY, fault_slip_prob=0.0, ultrasonic_fault_window=(2.0, 6.0),
                             fault_reflection_prob=0.0)
    ep = generate_episode(sc, 41)
    ms = ep.fault_active["wheel_slip"]
    mu = ep.fault_active["ultrasonic_fault"]
    assert np.all(ep.truth["slip_prob"][ms] == 0.0)
    assert np.all(ep.truth["reflection_prob"][mu] == 0.0)
    assert np.all(ep.truth["us_reflection"][mu] == 0.0)
    sc2 = dataclasses.replace(CAMERA_FAILURE_ONLY, fault_lighting=0.0, fault_occlusion=0.0)
    ep2 = generate_episode(sc2, 42)
    mc = ep2.fault_active["camera_failure"]
    assert np.all(ep2.truth["lighting"][mc] == 0.0) and np.all(ep2.truth["occlusion"][mc] == 0.0)
    assert not ep2.cam_valid[mc].any()


def test_divergence_is_recorded_not_dropped():
    ep = generate_episode(NORMAL_SCENARIO, 51)

    class Exploding:
        counts = {}

        def __init__(self):
            self.n = 0

        def step(self, meas):
            self.n += 1
            if self.n == 10:
                raise FloatingPointError("boom")

        @property
        def pose(self):
            return np.array([0.8, 3.2, -0.35])

    run = runner.run_method(Exploding(), ep.measurements(), ep.true_pose[1:])
    m = runner.trial_metrics(run)
    assert m["status"] == "diverged" and m["diverged_step"] == 10 and np.isnan(m["pos_rmse_m"])
