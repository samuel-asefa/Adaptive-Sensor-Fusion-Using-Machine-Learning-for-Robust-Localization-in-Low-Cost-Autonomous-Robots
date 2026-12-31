import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True

import torch

from src.fusion.filter_trained import FORMAT
from src.ml.dataset import DEFAULT_EPISODES, PARTITION_SEED_BASE, generate_training_episode
from src.ml.features import schema_dict
from src.ml.filter_training import (LOG_SCALE_MAX, LOG_SCALE_MIN, ConstantScales, CovarianceNet, episode_batch,
                                    train_through_filter)
from src.ml.model_io import load_bundle
from src.provenance import sha256_file, utc_now

SETTINGS = {"epochs": 120, "batch_size": 40, "lr": 3e-3, "nll_weight": 0.02}
CONTROL_SETTINGS = {"epochs": 100, "batch_size": 40, "lr": 1e-1, "nll_weight": 0.02}


def episodes(partition, count):
    return episode_batch([generate_training_episode(PARTITION_SEED_BASE[partition] + i)[0] for i in range(count)])


def job(args):
    kind, seed, settings, n_train, n_val, bundle_path = args
    torch.set_num_threads(2)
    bundle = load_bundle(bundle_path)
    torch.manual_seed(seed)
    model = CovarianceNet() if kind == "network" else ConstantScales()
    history = train_through_filter(model, episodes("train", n_train), episodes("val", n_val), bundle.noise,
                                   bundle.normalizer, seed=seed, verbose=False, **settings)
    if kind == "network":
        linear = [m for m in model.network if isinstance(m, torch.nn.Linear)]
        out = {"layers": [{"weight": m.weight.tolist(), "bias": m.bias.tolist()} for m in linear],
               "parameters": sum(p.numel() for p in model.parameters())}
    else:
        out = {"log_scales": model.log_scales.tolist(), "scales": torch.exp(model.log_scales).tolist()}
    return {"kind": kind, "seed": seed, "history": history, **out}


def main():
    parser = argparse.ArgumentParser(description="Train the covariance network by backpropagating through the EKF")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=SETTINGS["epochs"])
    parser.add_argument("--train_episodes", type=int, default=DEFAULT_EPISODES["train"])
    parser.add_argument("--val_episodes", type=int, default=DEFAULT_EPISODES["val"])
    parser.add_argument("--model_path", default="models/confidence_net.pth")
    parser.add_argument("--output", default="models/filter_trained.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    settings = {**SETTINGS, "epochs": args.epochs}
    control = {**CONTROL_SETTINGS, "epochs": min(CONTROL_SETTINGS["epochs"], args.epochs)}
    common = (args.train_episodes, args.val_episodes, args.model_path)
    jobs = [("network", s, settings, *common) for s in args.seeds] + [("constants", args.seeds[0], control, *common)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(job, jobs))
    runs, tuned = [r for r in results if r["kind"] == "network"], results[-1]
    best = min(runs, key=lambda r: r["history"]["best_val_loss"])
    bundle = load_bundle(args.model_path)
    payload = {
        "format": FORMAT,
        "created_utc": utc_now(),
        "objective": "mean log position RMSE per episode + nll_weight * mean Gaussian NLL of position, backpropagated through the full EKF",
        "output": "log of the multiplier applied to each sensor's base measurement variance",
        "log_scale_min": LOG_SCALE_MIN,
        "log_scale_max": LOG_SCALE_MAX,
        "feature_schema": schema_dict(),
        "normalizer": bundle.normalizer.to_dict(),
        "noise_calibration": bundle.noise.to_dict(),
        "base_bundle_sha256": sha256_file(args.model_path),
        "train_episodes": args.train_episodes,
        "val_episodes": args.val_episodes,
        "selection": "lowest validation loss across training seeds",
        "selected_seed": best["seed"],
        "runs": runs,
        "tuned_constants": tuned,
    }
    Path(args.output).write_text(json.dumps(payload))
    for r in results:
        h = r["history"]
        print(f"{r['kind']:9s} seed {r['seed']}: best epoch {h['best_epoch']}/{h['epochs']}, val loss {h['best_val_loss']:.4f}, "
              f"val RMSE {h['initial_val_rmse_cm']:.2f} -> {h['val_rmse_cm'][h['best_epoch'] - 1]:.2f} cm")
    print("tuned constants:", [round(v, 2) for v in tuned["scales"]], "| selected seed", best["seed"])


if __name__ == "__main__":
    main()
