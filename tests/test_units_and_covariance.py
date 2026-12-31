import dataclasses

import numpy as np
import pytest

from helpers import ConstantConfidence, nominal_noise
from src.fusion.adaptive_ekf import AdaptiveEKF
from src.fusion.dead_reckoning import DeadReckoning
from src.fusion.ekf import ExtendedKalmanFilter
from src.fusion.ml_adaptive_fusion import MAX_COVARIANCE_SCALE, MLAdaptiveFusion
from src.fusion.models import IDX_EV, IDX_EW
from src.ml.features import FeatureExtractor, Normalizer
from src.robot.differential_drive import wrap_angle
from src.sensors.encoder import WheelEncoder
from src.simulation import environment as env
from src.simulation import scenario as scmod
from src.simulation.environment import generate_episode
from src.simulation.scenario import NORMAL_SCENARIO, SEVERE_SCENARIO
from src.sensors.imu import IMUSensor


def _unit_normalizer():
    return Normalizer(mean=np.zeros(12), scale=np.ones(12))


def test_encoder_measures_displacement_per_step_in_metres():
    for dt in (0.05, 0.1):
        enc = WheelEncoder(np.random.default_rng(0), noise_std=0.0)
        enc.scale_error = 0.0
        assert enc.measure(0.3 * dt, slip_prob=0.0).delta_s == pytest.approx(0.3 * dt)


def test_dead_reckoning_integrates_rate_times_dt():
    dr = DeadReckoning(np.zeros(3))
    for _ in range(100):
        dr.update(0.0, 0.2, 0.05)
    assert dr.state[2] == pytest.approx(1.0)
    dr = DeadReckoning(np.zeros(3))
    for _ in range(40):
        dr.update(0.01, 0.0, 0.05)
    assert dr.state[0] == pytest.approx(0.4)


def test_actuator_error_covariance_is_stationary_under_prediction():
    noise = nominal_noise()
    f = ExtendedKalmanFilter(noise, np.array([3.0, 3.0, 0.0]))
    for _ in range(400):
        f.predict(0.3, 0.1, 0.05)
    assert f.P[IDX_EV, IDX_EV] == pytest.approx(noise.actuator.sigma_v ** 2, rel=1e-6)
    assert f.P[IDX_EW, IDX_EW] == pytest.approx(noise.actuator.sigma_omega ** 2, rel=1e-6)


def test_gyro_update_uses_rad_per_second():
    noise = nominal_noise()
    f = ExtendedKalmanFilter(noise, np.array([3.0, 3.0, 0.0]))
    f.predict(0.3, 0.2, 0.05)
    p_ew = f.P[IDX_EW, IDX_EW]
    assert f.state[IDX_EW] == 0.0
    f.update_imu(0.2 + 0.1)
    assert f.state[IDX_EW] == pytest.approx(0.1 * p_ew / (p_ew + noise.r_imu), rel=1e-9)


def test_heading_error_is_circular():
    assert abs(np.degrees(wrap_angle(np.radians(179.0) - np.radians(-179.0)))) == pytest.approx(2.0)
    assert wrap_angle(3 * np.pi) == pytest.approx(-np.pi)


@pytest.mark.parametrize("cls", ["ekf", "aekf", "ml", "gated"])
def test_covariance_stays_finite_symmetric_psd(cls):
    noise = nominal_noise()
    ep = generate_episode(SEVERE_SCENARIO, 777)
    x0 = ep.initial_estimate
    if cls == "ekf":
        f = ExtendedKalmanFilter(noise, x0)
    elif cls == "gated":
        f = ExtendedKalmanFilter(noise, x0, gate_probability=0.99)
    elif cls == "aekf":
        f = AdaptiveEKF(noise, x0)
    else:
        f = MLAdaptiveFusion(ConstantConfidence([0.3, 0.6, 0.05, 0.9]), FeatureExtractor(_unit_normalizer()), noise, x0)
    for m in ep.measurements():
        f.step(m)
        assert np.all(np.isfinite(f.P)) and np.all(np.isfinite(f.state))
        np.testing.assert_allclose(f.P, f.P.T, atol=1e-15)
        assert np.linalg.eigvalsh(f.P).min() > -1e-12
        assert -np.pi <= f.state[2] < np.pi


def test_matched_model_ekf_is_consistent(monkeypatch):
    monkeypatch.setattr(IMUSensor, "INITIAL_BIAS_STD", 0.0)
    monkeypatch.setattr(IMUSensor, "SIGMA_BIAS_WALK", 0.0)
    monkeypatch.setattr(WheelEncoder, "SCALE_ERROR_STD", 0.0)
    conditions = dict(scmod.BASE_CONDITIONS)
    conditions["ideal"] = scmod.BaseCondition("ideal", 0.0, 0.005, 0.0, 0.0, (1.0, 1.0), (0.0, 0.0))
    monkeypatch.setattr(env, "BASE_CONDITIONS", conditions)
    sc = dataclasses.replace(NORMAL_SCENARIO, base_scenario="ideal")
    noise = nominal_noise()
    nees = []
    for seed in range(5000, 5030):
        ep = env.generate_episode(sc, seed)
        f = ExtendedKalmanFilter(noise, ep.initial_estimate)
        for i, m in enumerate(ep.measurements()):
            f.step(m)
            truth = np.r_[ep.true_pose[i + 1], ep.truth["v_actual"][i] - m.v_cmd, ep.truth["omega_actual"][i] - m.omega_cmd]
            e = f.state - truth
            e[2] = wrap_angle(e[2])
            nees.append(e @ np.linalg.solve(f.P, e))
    assert 4.0 < np.mean(nees) < 6.0


def test_adaptive_rule_matches_documented_formula():
    noise = nominal_noise()
    f = AdaptiveEKF(noise, np.array([3.0, 3.0, 0.0]))
    r0 = noise.r_camera
    expected = np.full(2, r0)
    for dz in (np.array([0.05, -0.02]), np.array([0.09, 0.07]), np.array([-0.04, 0.11])):
        f.predict(0.3, 0.0, 0.05)
        P = f.P.copy()
        x = f.state.copy()
        f.update_camera(x[0] + dz[0], x[1] + dz[1])
        S_prev = np.diag(P)[:2] + expected
        expected = expected + f.GAMMA * (dz ** 2 - S_prev)
        expected = np.clip(expected, r0 * f.R_MIN_SCALE, r0 * f.R_MAX_SCALE)
        np.testing.assert_allclose(f.R_adaptive["camera"], expected, rtol=1e-12)
    assert not np.allclose(expected, np.clip((1 - f.GAMMA) * r0 + f.GAMMA * (dz ** 2 - np.diag(P)[:2]),
                                             r0 * f.R_MIN_SCALE, r0 * f.R_MAX_SCALE))


def test_ml_confidence_scales_measurement_covariance():
    noise = nominal_noise()
    f = MLAdaptiveFusion(ConstantConfidence([0.5, 1.0, 1e-4, 0.25]), FeatureExtractor(_unit_normalizer()), noise,
                         np.array([3.0, 3.0, 0.0]))
    ep = generate_episode(NORMAL_SCENARIO, 3)
    m = ep.measurements()[0]
    f.predict(m.v_cmd, m.omega_cmd, m.dt)
    f.before_updates(m)
    assert f.measurement_R("encoder", None, None)[0, 0] == pytest.approx(2.0 * noise.r_encoder)
    assert f.measurement_R("imu", None, None)[0, 0] == pytest.approx(noise.r_imu)
    assert f.measurement_R("ultrasonic", None, None)[0, 0] == pytest.approx(MAX_COVARIANCE_SCALE * noise.r_ultrasonic)
    np.testing.assert_allclose(f.measurement_R("camera", None, None), np.eye(2) * 4.0 * noise.r_camera)


def test_ml_with_unit_confidence_equals_fixed_ekf():
    noise = nominal_noise()
    ep = generate_episode(SEVERE_SCENARIO, 11)
    a = ExtendedKalmanFilter(noise, ep.initial_estimate)
    b = MLAdaptiveFusion(ConstantConfidence([1.0, 1.0, 1.0, 1.0]), FeatureExtractor(_unit_normalizer()), noise,
                         ep.initial_estimate)
    for m in ep.measurements():
        a.step(m)
        b.step(m)
    np.testing.assert_array_equal(a.state, b.state)
    np.testing.assert_array_equal(a.P, b.P)
