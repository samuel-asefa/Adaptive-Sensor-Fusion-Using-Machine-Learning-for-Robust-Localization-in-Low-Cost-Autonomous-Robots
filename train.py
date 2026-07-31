"""
Training script for the ConfidenceNet neural network.
"""
import argparse
from pathlib import Path
import json

from src.ml.dataset import generate_dataset, get_dataloaders
from src.ml.confidence_net import ConfidenceNet
from src.ml.trainer import train_model, evaluate_model


def main():
    parser = argparse.ArgumentParser(description="Train ConfidenceNet")
    parser.add_argument("--samples", type=int, default=100000, help="Number of training samples to generate")
    parser.add_argument("--epochs", type=int, default=50, help="Max training epochs")
    parser.add_argument("--batch_size", type=int, default=512, help="Batch size")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--model_dir", type=str, default="models", help="Model directory")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    data_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    print("=== Generating Dataset ===")
    features, targets, feat_mean, feat_std = generate_dataset(
        n_samples=args.samples,
        save_dir=data_dir
    )

    train_loader, val_loader, test_loader = get_dataloaders(
        features, targets, batch_size=args.batch_size
    )

    model = ConfidenceNet()

    print("\n=== Training Model ===")
    model_path = model_dir / "confidence_net.pth"
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=args.epochs,
        save_path=model_path
    )

    print("\n=== Evaluating Model ===")
    results = evaluate_model(model, test_loader)
    
    # Save evaluation results
    with open(model_dir / "eval_results.json", "w") as f:
        # Exclude raw arrays for JSON
        json_results = {k: v for k, v in results.items() if not isinstance(v, (list, tuple)) and not hasattr(v, "shape")}
        json.dump(json_results, f, indent=4)
        
    print(f"Training complete. Model saved to {model_path}")


if __name__ == "__main__":
    main()
