import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

from src.ml.confidence_net import ConfidenceNet
from src.ml.dataset import PARTITION_CODES, generate_dataset, get_dataloaders
from src.ml.features import Normalizer
from src.ml.model_io import load_bundle, save_bundle
from src.ml.trainer import evaluate_model, predict_loader, set_seed, train_model
from src.provenance import sha256_file, utc_now
from src.simulation.protocol import PROTOCOL


def main():
    tr = PROTOCOL["training"]
    parser = argparse.ArgumentParser(description="Train ConfidenceNet")
    parser.add_argument("--train-episodes", type=int, default=tr["episodes"]["train"])
    parser.add_argument("--val-episodes", type=int, default=tr["episodes"]["val"])
    parser.add_argument("--test-episodes", type=int, default=tr["episodes"]["test"])
    parser.add_argument("--steps", type=int, default=tr["steps_per_episode"], help="Steps per episode")
    parser.add_argument("--epochs", type=int, default=tr["epochs"], help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=tr["batch_size"], help="Batch size")
    parser.add_argument("--lr", type=float, default=tr["learning_rate"])
    parser.add_argument("--patience", type=int, default=tr["patience"])
    parser.add_argument("--seed", type=int, default=tr["torch_seed"], help="Model initialization and shuffling seed")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--model_dir", type=str, default="models", help="Model directory")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    verbose = not args.quiet

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=== Generating Dataset ===")
    counts = {"train": args.train_episodes, "val": args.val_episodes, "test": args.test_episodes}
    ds = generate_dataset(episodes_per_partition=counts, n_steps=args.steps, save_dir=data_dir, verbose=verbose)
    arrays = ds["arrays"]
    raw, targets, partition = arrays["raw_features"], arrays["targets"], arrays["partition"]
    train_mask = partition == PARTITION_CODES["train"]

    normalizer = Normalizer.fit(raw[train_mask])
    features = normalizer.apply(raw)
    with open(data_dir / "preprocessing.json", "w") as f:
        json.dump({"fit_partition": "train", "n_fit_observations": int(train_mask.sum()), **normalizer.to_dict()},
                  f, indent=2)
    print("Partition counts:", json.dumps(ds["counts"]))

    set_seed(args.seed)
    train_loader, val_loader, test_loader = get_dataloaders(features, targets, partition,
                                                            batch_size=args.batch_size, seed=args.seed)
    model = ConfidenceNet()

    print("\n=== Training Model ===")
    history = train_model(model, train_loader, val_loader, n_epochs=args.epochs, lr=args.lr,
                          patience=args.patience, verbose=verbose)

    print("\n=== Evaluating Model ===")
    train_target_mean = targets[train_mask].mean(axis=0)
    results = evaluate_model(model, test_loader, train_target_mean=train_target_mean, verbose=verbose)

    model_path = model_dir / "confidence_net.pth"
    train_config = {
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.lr,
        "weight_decay": 1e-5, "grad_clip_norm": 1.0, "lr_scheduler": "ReduceLROnPlateau(patience=5, factor=0.5)",
        "early_stopping_patience": args.patience, "loss": "MSE",
    }
    save_bundle(model_path, model, normalizer, ds["noise"], history, extra={
        "train_config": train_config,
        "split": ds["counts"],
        "dataset_sha256": ds.get("dataset_sha256"),
        "created_utc": utc_now(),
    })

    reloaded = load_bundle(model_path)
    preds_reloaded, _ = predict_loader(reloaded.model, test_loader)
    max_diff = float(np.max(np.abs(preds_reloaded - results["predictions"])))
    norm_match = bool(np.array_equal(reloaded.normalizer.apply(raw[:1000]), features[:1000]))
    if max_diff > 1e-6 or not norm_match:
        raise RuntimeError(f"reloaded bundle disagrees: max |diff| = {max_diff}, normalizer match = {norm_match}")

    eval_json = {k: v for k, v in results.items() if not hasattr(v, "shape")}
    eval_json.update({
        "partition_counts": ds["counts"],
        "best_epoch": history["best_epoch"],
        "epochs_completed": history["epochs_completed"],
        "stopped_early": history["stopped_early"],
        "best_val_loss": history["best_val_loss"],
        "reload_max_abs_prediction_difference": max_diff,
        "reload_normalizer_match": norm_match,
        "model_sha256": sha256_file(model_path),
        "dataset_sha256": ds.get("dataset_sha256"),
        "train_target_mean": [float(v) for v in train_target_mean],
        "noise_calibration": ds["noise"].to_dict(),
    })
    with open(model_dir / "eval_results.json", "w") as f:
        json.dump(eval_json, f, indent=4)

    print(f"Training complete. Model saved to {model_path} (best epoch {history['best_epoch']} of "
          f"{history['epochs_completed']}; reload max |diff| {max_diff:.2e})")


if __name__ == "__main__":
    main()
