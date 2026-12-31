import numpy as np
import pytest
import torch

from helpers import nominal_noise
from src.ml.confidence_net import ConfidenceNet
from src.ml.dataset import get_dataloaders
from src.ml.features import Normalizer
from src.ml.model_io import load_bundle, save_bundle
from src.ml.trainer import _mean_loss, predict_loader, set_seed, train_model


def _toy_data(seed=0, n=1200):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 12)).astype(np.float32)
    w = rng.normal(size=(12, 4))
    y = (1 / (1 + np.exp(-(X @ w) * 0.3))).astype(np.float32)
    part = np.repeat([0, 1, 2], n // 3).astype(np.int8)
    return X, y, part


def test_best_validation_checkpoint_is_restored_at_max_epochs():
    X, y, part = _toy_data()
    y = y.copy()
    y[part == 1] = 1.0 - y[part == 1]
    set_seed(1)
    tr, va, te = get_dataloaders(X, y, part, batch_size=64, seed=1)
    model = ConfidenceNet()
    hist = train_model(model, tr, va, n_epochs=6, lr=5e-2, patience=100, verbose=False)
    assert hist["epochs_completed"] == 6 and not hist["stopped_early"]
    assert hist["best_epoch"] == int(np.argmin(hist["val_loss"])) + 1
    assert hist["best_epoch"] < hist["epochs_completed"]
    assert _mean_loss(model, va, torch.nn.MSELoss(), "cpu") == pytest.approx(min(hist["val_loss"]), rel=1e-6)


def test_training_is_seed_reproducible():
    X, y, part = _toy_data(3)
    out = []
    for _ in range(2):
        set_seed(7)
        tr, va, _ = get_dataloaders(X, y, part, batch_size=64, seed=7)
        model = ConfidenceNet()
        out.append(train_model(model, tr, va, n_epochs=2, verbose=False)["val_loss"])
    assert out[0] == out[1]


def test_saved_bundle_reloads_with_matching_predictions_and_schema(tmp_path):
    X, y, part = _toy_data(5)
    set_seed(2)
    tr, va, te = get_dataloaders(X, y, part, batch_size=64, seed=2)
    model = ConfidenceNet()
    hist = train_model(model, tr, va, n_epochs=2, verbose=False)
    norm = Normalizer(mean=np.arange(12.0), scale=np.full(12, 2.0))
    path = tmp_path / "m.pth"
    save_bundle(path, model, norm, nominal_noise(), hist)
    b = load_bundle(path)
    p0, _ = predict_loader(model, te)
    p1, _ = predict_loader(b.model, te)
    np.testing.assert_array_equal(p0, p1)
    np.testing.assert_array_equal(b.normalizer.mean, norm.mean)
    assert b.noise == nominal_noise()
    ck = torch.load(path, weights_only=True)
    ck["feature_schema"]["names"][0] = "lighting"
    torch.save(ck, tmp_path / "bad.pth")
    with pytest.raises(ValueError):
        load_bundle(tmp_path / "bad.pth")
    with pytest.raises(ValueError):
        torch.save({"model_state_dict": model.state_dict()}, tmp_path / "old.pth")
        load_bundle(tmp_path / "old.pth")
