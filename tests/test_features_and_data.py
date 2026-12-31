import copy
import dataclasses

import numpy as np
import pytest

from helpers import ConstantConfidence, nominal_noise
from src.fusion.ml_adaptive_fusion import MLAdaptiveFusion
from src.ml.dataset import (PARTITION_CODES, calibrate_noise, episode_features, generate_dataset,
                            generate_training_episode)
from src.ml.features import FEATURE_NAMES, FeatureExtractor, Normalizer
from src.simulation.environment import MEASUREMENT_FIELDS, generate_episode
from src.simulation.scenario import CAMERA_FAILURE_ONLY, SEVERE_SCENARIO


def _ml_features(ep, noise):
    f = MLAdaptiveFusion(ConstantConfidence([1.0, 1.0, 1.0, 1.0]),
                         FeatureExtractor(Normalizer(np.zeros(12), np.ones(12))), noise, ep.initial_estimate)
    rows = []
    for m in ep.measurements():
        f.step(m)
        rows.append(f.last_features.copy())
    return np.array(rows)


def test_training_and_inference_features_are_identical():
    noise = nominal_noise()
    for seed in (1_000_003, 2_000_001):
        ep, _ = generate_training_episode(seed, n_steps=150)
        np.testing.assert_array_equal(episode_features(ep, noise), _ml_features(ep, noise))
    ep = generate_episode(SEVERE_SCENARIO, 99)
    np.testing.assert_array_equal(episode_features(ep, noise), _ml_features(ep, noise))


def test_feature_schema_has_twelve_named_inputs():
    assert len(FEATURE_NAMES) == 12 == FeatureExtractor.FEATURE_DIM


def test_estimator_inputs_exclude_ground_truth():
    assert set(MEASUREMENT_FIELDS) == {"k", "t", "dt", "v_cmd", "omega_cmd", "encoder_ds", "gyro_omega", "us_range",
                                       "us_valid", "cam_px", "cam_py", "cam_valid", "cam_features"}
    noise = nominal_noise()
    ep = generate_episode(SEVERE_SCENARIO, 5)
    base = episode_features(ep, noise)
    tampered = copy.deepcopy(ep)
    tampered.true_pose = tampered.true_pose + 10.0
    for k in tampered.truth:
        if tampered.truth[k].dtype.kind == "f":
            tampered.truth[k] = tampered.truth[k] * 0.0 + 123.0
    np.testing.assert_array_equal(base, episode_features(tampered, noise))


def test_invalid_camera_reports_no_position():
    ep = generate_episode(CAMERA_FAILURE_ONLY, 8)
    assert (~ep.cam_valid).any()
    assert np.all(np.isnan(ep.cam_px[~ep.cam_valid])) and np.all(np.isnan(ep.cam_py[~ep.cam_valid]))
    assert np.all(np.isfinite(ep.cam_px[ep.cam_valid]))


def test_history_resets_at_episode_start():
    ep = generate_episode(SEVERE_SCENARIO, 6)
    meas = ep.measurements()
    fe = FeatureExtractor()
    x, P = np.r_[ep.initial_estimate, 0, 0], np.eye(5) * 1e-3
    for m in meas[:30]:
        fe.compute(m, x, P)
    fe.reset()
    raw, _ = fe.compute(meas[0], x, P)
    assert raw[10] == pytest.approx((meas[0].encoder_ds - meas[0].v_cmd * meas[0].dt) ** 2)
    assert raw[11] == pytest.approx((meas[0].gyro_omega - meas[0].omega_cmd) ** 2)


def test_normalizer_guards_near_zero_scale_and_clips():
    raw = np.column_stack([np.ones(50), np.linspace(0, 1, 50)])
    n = Normalizer.fit(raw)
    assert n.scale[0] == 1.0
    z = n.apply(np.array([[1.0, 100.0]]))
    assert z[0, 0] == 0.0 and z[0, 1] == 5.0


@pytest.fixture(scope="module")
def small_dataset():
    return generate_dataset({"train": 4, "val": 2, "test": 2}, n_steps=100, verbose=False)


def test_splits_are_episode_disjoint(small_dataset):
    a = small_dataset["arrays"]
    ids = {name: set(np.unique(a["episode_id"][a["partition"] == code])) for name, code in PARTITION_CODES.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    seeds = {name: {m["seed"] for m in small_dataset["episodes"] if m["partition"] == name} for name in PARTITION_CODES}
    assert not (seeds["train"] & seeds["val"]) and not (seeds["train"] & seeds["test"]) and not (seeds["val"] & seeds["test"])
    for eid in np.unique(a["episode_id"]):
        assert np.unique(a["partition"][a["episode_id"] == eid]).size == 1
    c = small_dataset["counts"]
    assert c["train"]["observations"] == 400 and c["val"]["observations"] == 200 and c["total"]["observations"] == 800


def test_normalization_uses_training_partition_only(small_dataset):
    a = small_dataset["arrays"]
    train = a["raw_features"][a["partition"] == PARTITION_CODES["train"]]
    n = Normalizer.fit(train)
    np.testing.assert_allclose(n.mean, train.astype(np.float64).mean(axis=0))
    allfit = Normalizer.fit(a["raw_features"])
    assert not np.allclose(n.mean, allfit.mean)


def test_noise_calibration_uses_training_episodes_only(small_dataset):
    train_eps = [generate_training_episode(m["seed"], 100)[0] for m in small_dataset["episodes"] if m["partition"] == "train"]
    if not any(ep.scenario.base_scenario == "normal" for ep in train_eps):
        pytest.skip("no normal-condition training episode in this tiny sample")
    expected = calibrate_noise(train_eps)
    assert small_dataset["noise"].r_camera == expected.r_camera
    assert small_dataset["noise"].r_encoder == expected.r_encoder
