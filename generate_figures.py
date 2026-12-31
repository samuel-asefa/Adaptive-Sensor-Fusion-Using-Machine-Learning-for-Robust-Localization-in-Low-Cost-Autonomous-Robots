import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

from src.evaluation.visualizer import (
    plot_rmse_bar_chart,
    plot_error_over_time,
    plot_confidences,
    plot_training_curves,
)
from src.ml.model_io import load_bundle
from src.provenance import sha256_file, utc_now

FIGURES = (
    "fig_training_curves",
    "fig_rmse_comparison",
    "fig_wheel_slip_error",
    "fig_camera_failure_error",
    "fig_camera_failure_confidence",
)


class StaleOrMissingInput(RuntimeError):
    pass


def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)


def _windows(trial: dict) -> list:
    return [tuple(w) for w in trial["fault_windows_s"].values() if w is not None]


def _require(path: Path) -> Path:
    if not path.exists():
        raise StaleOrMissingInput(f"required input missing: {path}")
    return path


def generate_all_figures(results_dir="results", model_path="models/confidence_net.pth", figures_dir="figures",
                         allow_smoke=False):
    results_dir, model_path, figures_dir = Path(results_dir), Path(model_path), Path(figures_dir)
    protocol = load_json(_require(results_dir / "protocol.json"))
    run_id = protocol["run_id"]
    if protocol["protocol"]["mode"] != "full" and not allow_smoke:
        raise StaleOrMissingInput(f"{results_dir} holds a '{protocol['protocol']['mode']}' run; figures require the full run")
    if sha256_file(_require(model_path)) != protocol["model_sha256"]:
        raise StaleOrMissingInput(f"{model_path} does not match the model used for run {run_id}")

    inputs = {
        "batch_summary": results_dir / "batch_summary.json",
        "wheel_slip": results_dir / "single_trial_wheel_slip.json",
        "camera_failure": results_dir / "single_trial_camera_failure.json",
    }
    data = {k: load_json(_require(p)) for k, p in inputs.items()}
    for k, d in data.items():
        if d.get("run_id") != run_id:
            raise StaleOrMissingInput(f"{inputs[k]} has run_id {d.get('run_id')}, expected {run_id}")

    bundle = load_bundle(model_path)
    history = bundle.history
    for key in ("train_loss", "val_loss", "best_epoch"):
        if key not in history:
            raise StaleOrMissingInput(f"checkpoint history lacks '{key}'")

    print("Generating figures...")
    start = time.time()
    written = []

    written += plot_training_curves(history, "fig_training_curves", figures_dir)
    print("Created fig_training_curves")

    written += plot_rmse_bar_chart(data["batch_summary"]["scenarios"], "fig_rmse_comparison", figures_dir)
    print("Created fig_rmse_comparison")

    slip = data["wheel_slip"]
    written += plot_error_over_time(
        slip["time"],
        {m: [float("nan") if e is None else e for e in slip["methods"][m]["pos_err_m"]]
         for m in ("ekf", "adaptive_ekf", "ml_adaptive")},
        _windows(slip),
        f"Position Error During Wheel Slip (illustrative trial, seed {slip['seed']})",
        "fig_wheel_slip_error",
        figures_dir,
    )
    print("Created fig_wheel_slip_error")

    cam = data["camera_failure"]
    written += plot_error_over_time(
        cam["time"],
        {m: [float("nan") if e is None else e for e in cam["methods"][m]["pos_err_m"]]
         for m in ("ekf", "adaptive_ekf", "ml_adaptive")},
        _windows(cam),
        f"Position Error During Camera Failure (illustrative trial, seed {cam['seed']})",
        "fig_camera_failure_error",
        figures_dir,
    )
    print("Created fig_camera_failure_error")

    if cam["confidences"] is None:
        raise StaleOrMissingInput("camera-failure trial has no ML confidences")
    written += plot_confidences(
        cam["time"],
        [[float("nan") if v is None else v for v in row] for row in cam["confidences"]],
        _windows(cam),
        f"Sensor Confidence During Camera Failure (illustrative trial, seed {cam['seed']})",
        "fig_camera_failure_confidence",
        figures_dir,
    )
    print("Created fig_camera_failure_confidence")

    expected = [figures_dir / f"{name}.{ext}" for name in FIGURES for ext in ("png", "pdf")]
    missing = [str(p) for p in expected if not p.exists() or p.stat().st_mtime < start - 1]
    if missing:
        raise RuntimeError(f"figure generation incomplete; not written: {missing}")

    provenance = {
        "run_id": run_id,
        "created_utc": utc_now(),
        "model_sha256": protocol["model_sha256"],
        "inputs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in
                   {**inputs, "protocol": results_dir / "protocol.json", "model": model_path}.items()},
        "figures": {str(p): sha256_file(p) for p in expected},
        "illustrative_seeds": {"wheel_slip": slip["seed"], "camera_failure": cam["seed"]},
    }
    with open(figures_dir / "figure_provenance.json", "w") as f:
        json.dump(provenance, f, indent=2)
    print(f"All {len(expected)} figure files generated in '{figures_dir}/' for run {run_id}.")
    return expected


def main():
    parser = argparse.ArgumentParser(description="Generate the five research figures")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--model_path", default="models/confidence_net.pth")
    parser.add_argument("--figures_dir", default="figures")
    parser.add_argument("--allow_smoke", action="store_true")
    args = parser.parse_args()
    try:
        generate_all_figures(args.results_dir, args.model_path, args.figures_dir, args.allow_smoke)
    except StaleOrMissingInput as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
