import numpy as np
import pytest

from helpers import finite_difference
from src.fusion.models import (camera_measurement, encoder_measurement, imu_measurement, motion_jacobians,
                               predict_mean, ultrasonic_measurement)
from src.geometry import ARENA, RANGE_LIMITS, forward_range
from src.robot.differential_drive import integrate_pose
from src.sensors.camera import CameraSensor
from src.sensors.encoder import WheelEncoder
from src.sensors.imu import IMUSensor
from src.sensors.ultrasonic import UltrasonicSensor


def _valid_poses(n, seed=0):
    rng = np.random.default_rng(seed)
    poses = []
    while len(poses) < n:
        p = np.array([rng.uniform(0.3, 5.7), rng.uniform(0.3, 5.7), rng.uniform(-np.pi, np.pi)])
        g = forward_range(*p)
        if g.valid:
            poses.append(p)
    return poses


def test_known_ranges_and_walls():
    g = forward_range(3.0, 3.0, 0.0)
    assert g.valid and g.wall == "x_max" and g.range_m == pytest.approx(3.0)
    g = forward_range(3.0, 3.0, np.pi)
    assert g.valid and g.wall == "x_min" and g.range_m == pytest.approx(3.0)
    g = forward_range(3.0, 2.0, np.pi / 2)
    assert g.valid and g.wall == "y_max" and g.range_m == pytest.approx(4.0)
    assert forward_range(1.0, 3.0, 0.0).reason == "out_of_range"
    assert forward_range(3.0, 3.0, np.deg2rad(50.0)).reason == "incidence"
    assert forward_range(5.0, 5.0, np.pi / 4).reason == "corner"
    assert forward_range(6.5, 3.0, 0.0).reason == "outside_arena"
    assert forward_range(5.99, 3.0, 0.0).reason == "out_of_range"


def test_ultrasonic_noise_free_measurement_matches_filter_prediction():
    sensor = UltrasonicSensor(np.random.default_rng(1), noise_std=0.0)
    for p in _valid_poses(200):
        meas = sensor.measure(forward_range(*p), reflection_prob=0.0)
        geom, h, _ = ultrasonic_measurement(np.r_[p, 0.0, 0.0])
        assert meas.is_valid and geom.valid
        assert meas.distance_measured == pytest.approx(h[0], abs=1e-12)
        assert meas.distance_true == pytest.approx(h[0], abs=1e-12)


def test_ultrasonic_jacobian_matches_finite_difference_away_from_corners():
    checked = 0
    for p in _valid_poses(300, seed=2):
        g = forward_range(*p)
        hits = sorted(t for t in (
            (ARENA.x_max - p[0]) / np.cos(p[2]) if np.cos(p[2]) > 0 else np.inf,
            (ARENA.x_min - p[0]) / np.cos(p[2]) if np.cos(p[2]) < 0 else np.inf,
            (ARENA.y_max - p[1]) / np.sin(p[2]) if np.sin(p[2]) > 0 else np.inf,
            (ARENA.y_min - p[1]) / np.sin(p[2]) if np.sin(p[2]) < 0 else np.inf))
        if hits[1] - hits[0] < 0.2:
            continue
        J = finite_difference(lambda x: forward_range(*x).range_m, p)
        np.testing.assert_allclose(g.jacobian, J[0], rtol=1e-5, atol=1e-7)
        checked += 1
    assert checked > 150


def test_ultrasonic_sensor_reports_no_echo_outside_limits():
    sensor = UltrasonicSensor(np.random.default_rng(3), noise_std=0.0)
    m = sensor.measure(forward_range(0.5, 3.0, 0.0), reflection_prob=0.0)
    assert not m.is_valid and np.isnan(m.distance_measured)
    assert RANGE_LIMITS.max_range == UltrasonicSensor.MAX_RANGE


def test_camera_encoder_imu_noise_free_match_filter_models():
    x = np.array([2.0, 3.0, 0.4, 0.02, -0.03])
    v_cmd, w_cmd, dt = 0.3, 0.2, 0.05
    enc = WheelEncoder(np.random.default_rng(4), noise_std=0.0)
    enc.scale_error = 0.0
    z = enc.measure((v_cmd + x[3]) * dt, slip_prob=0.0)
    h, _ = encoder_measurement(x, v_cmd, dt)
    assert z.delta_s == pytest.approx(h[0], abs=1e-15)
    imu = IMUSensor(np.random.default_rng(5), noise_std=0.0)
    imu.bias = 0.0
    imu.SIGMA_BIAS_WALK = 0.0
    zg = imu.measure(w_cmd + x[4])
    hg, _ = imu_measurement(x, w_cmd)
    assert zg.omega_measured == pytest.approx(hg[0], abs=1e-15)
    cam = CameraSensor(np.random.default_rng(6))
    cam.SIGMA_BASE = 0.0
    cam.SIGMA_POOR = 0.0
    zc = cam.measure(x[0], x[1], lighting=1.0, occlusion=0.0)
    hc, _ = camera_measurement(x)
    np.testing.assert_allclose([zc.px_measured, zc.py_measured], hc, atol=1e-15)


def test_measurement_jacobians_match_finite_difference():
    rng = np.random.default_rng(7)
    for _ in range(50):
        x = np.array([rng.uniform(1, 5), rng.uniform(1, 5), rng.uniform(-3, 3), rng.normal(0, 0.03), rng.normal(0, 0.05)])
        v, w, dt = rng.uniform(0.1, 0.5), rng.uniform(-0.8, 0.8), 0.05
        _, H = encoder_measurement(x, v, dt)
        np.testing.assert_allclose(H, finite_difference(lambda s: encoder_measurement(s, v, dt)[0], x), atol=1e-9)
        _, H = imu_measurement(x, w)
        np.testing.assert_allclose(H, finite_difference(lambda s: imu_measurement(s, w)[0], x), atol=1e-9)
        _, H = camera_measurement(x)
        np.testing.assert_allclose(H, finite_difference(lambda s: camera_measurement(s)[0], x), atol=1e-9)


def test_motion_jacobians_match_finite_difference():
    rng = np.random.default_rng(8)
    for _ in range(50):
        x = np.array([rng.uniform(1, 5), rng.uniform(1, 5), rng.uniform(-3, 3), rng.normal(0, 0.03), rng.normal(0, 0.05)])
        v, w, dt, rho = rng.uniform(0.1, 0.5), rng.uniform(-0.8, 0.8), 0.05, float(np.exp(-0.05))
        F, G = motion_jacobians(x, v, w, dt, rho)
        np.testing.assert_allclose(F, finite_difference(lambda s: predict_mean(s, v, w, dt, rho), x), atol=1e-8)

        def with_noise(n):
            xs2 = x.copy()
            xs2[3] += n[0] / rho
            xs2[4] += n[1] / rho
            return predict_mean(xs2, v, w, dt, rho)
        np.testing.assert_allclose(G, finite_difference(with_noise, np.zeros(2)), atol=1e-8)


def test_filter_prediction_matches_truth_kinematics_without_noise():
    x = np.array([1.0, 2.0, 0.3, 0.0, 0.0])
    pose = x[:3].copy()
    for _ in range(100):
        x = predict_mean(x, 0.3, 0.25, 0.05, 1.0)
        pose = integrate_pose(pose, 0.3 * 0.05, 0.25 * 0.05)
    np.testing.assert_allclose(x[:2], pose[:2], atol=1e-12)
    assert np.angle(np.exp(1j * (x[2] - pose[2]))) == pytest.approx(0.0, abs=1e-12)
