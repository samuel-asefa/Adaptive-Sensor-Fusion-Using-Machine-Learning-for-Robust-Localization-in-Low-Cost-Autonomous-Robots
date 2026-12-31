from dataclasses import dataclass
from pathlib import Path

import torch

from ..fusion.models import NoiseParams
from .confidence_net import ConfidenceNet
from .features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, FeatureExtractor, Normalizer, schema_dict

BUNDLE_FORMAT = "confidence_net_bundle"
BUNDLE_VERSION = 2


@dataclass
class ModelBundle:
    model: ConfidenceNet
    normalizer: Normalizer
    noise: NoiseParams
    checkpoint: dict
    path: Path

    def feature_extractor(self) -> FeatureExtractor:
        return FeatureExtractor(normalizer=self.normalizer, window=self.checkpoint["feature_schema"]["history_window"])

    @property
    def history(self) -> dict:
        return self.checkpoint["history"]


def save_bundle(path: Path, model: ConfidenceNet, normalizer: Normalizer, noise: NoiseParams, history: dict,
                extra: dict = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": BUNDLE_FORMAT,
        "format_version": BUNDLE_VERSION,
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "architecture": model.architecture(),
        "feature_schema": schema_dict(),
        "normalizer": normalizer.to_dict(),
        "noise_calibration": noise.to_dict(),
        "history": history,
        "final_val_loss": history.get("best_val_loss"),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_bundle(path: Path) -> ModelBundle:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"model bundle not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != BUNDLE_FORMAT or ck.get("format_version") != BUNDLE_VERSION:
        raise ValueError(f"{path} is not a version-{BUNDLE_VERSION} {BUNDLE_FORMAT}; retrain with train.py")
    schema = ck["feature_schema"]
    if schema["version"] != FEATURE_SCHEMA_VERSION or tuple(schema["names"]) != FEATURE_NAMES:
        raise ValueError(f"feature schema mismatch in {path}: {schema['version']} vs {FEATURE_SCHEMA_VERSION}")
    arch = ck["architecture"]
    model = ConfidenceNet(input_dim=arch["input_dim"], dropout=arch["dropout"])
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return ModelBundle(
        model=model,
        normalizer=Normalizer.from_dict(ck["normalizer"]),
        noise=NoiseParams.from_dict(ck["noise_calibration"]),
        checkpoint=ck,
        path=path,
    )
