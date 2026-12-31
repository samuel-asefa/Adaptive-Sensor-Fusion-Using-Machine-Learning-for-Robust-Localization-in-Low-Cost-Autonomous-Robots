import copy

from ..ml.dataset import DEFAULT_EPISODES, DEFAULT_STEPS, PARTITION_SEED_BASE
from .runner import GATE_PROBABILITY, MAIN_METHODS, SUPPLEMENTARY_METHODS

PROTOCOL = {
    "protocol_version": "2026-10-31.1",
    "dt_s": 0.05,
    "methods": list(MAIN_METHODS),
    "supplementary_methods": list(SUPPLEMENTARY_METHODS),
    "gate_probability": GATE_PROBABILITY,
    "training": {
        "episodes": dict(DEFAULT_EPISODES),
        "steps_per_episode": DEFAULT_STEPS,
        "episode_seed_base": dict(PARTITION_SEED_BASE),
        "torch_seed": 20261031,
        "epochs": 30,
        "batch_size": 512,
        "learning_rate": 1e-3,
        "patience": 12,
    },
    "main": {
        "scenarios": ["normal", "moderate", "severe"],
        "trials": 500,
        "seed_base": {"normal": 10_000_000, "moderate": 11_000_000, "severe": 12_000_000},
    },
    "recovery": {
        "scenarios": ["wheel_slip", "imu_drift", "camera_failure"],
        "trials": 100,
        "seed_base": {"wheel_slip": 20_000_000, "imu_drift": 21_000_000, "camera_failure": 22_000_000},
        "threshold_m": 0.15,
        "exploratory_threshold_m": 0.05,
        "exploratory_threshold_note": ("added after the smoke run showed that corrected fusion errors rarely reach 0.15 m; "
                                       "fixed before the full evaluation and reported as exploratory"),
        "hold_s": 1.0,
    },
    "heldout": {
        "scenarios": ["heldout_mixed"],
        "trials": 100,
        "seed_base": {"heldout_mixed": 30_000_000},
    },
    "illustrative": {"wheel_slip": 42, "camera_failure": 42, "imu_drift": 42, "normal": 123},
    "timing": {"seed_base": 40_000_000, "scenario": "severe", "episodes": 22, "warmup_episodes": 2, "torch_threads": 1},
    "smoke": {"seed_offset": 90_000_000, "main_trials": 6, "recovery_trials": 4, "heldout_trials": 4, "timing_episodes": 4},
    "comparisons": [
        ["ml_adaptive", "ekf"],
        ["ml_adaptive", "adaptive_ekf"],
        ["ml_adaptive", "dead_reckoning"],
        ["adaptive_ekf", "ekf"],
        ["ekf", "dead_reckoning"],
    ],
}


def get_protocol(smoke: bool = False) -> dict:
    p = copy.deepcopy(PROTOCOL)
    if not smoke:
        p["mode"] = "full"
        return p
    s = p["smoke"]
    p["mode"] = "smoke"
    p["main"]["trials"] = s["main_trials"]
    p["recovery"]["trials"] = s["recovery_trials"]
    p["heldout"]["trials"] = s["heldout_trials"]
    p["timing"]["episodes"] = s["timing_episodes"]
    p["timing"]["warmup_episodes"] = 1
    for block in ("main", "recovery", "heldout"):
        p[block]["seed_base"] = {k: v + s["seed_offset"] for k, v in p[block]["seed_base"].items()}
    p["timing"]["seed_base"] += s["seed_offset"]
    return p
