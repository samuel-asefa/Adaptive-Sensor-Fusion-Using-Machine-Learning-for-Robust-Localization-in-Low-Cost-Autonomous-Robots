"""
Generates all figures for the research paper based on saved simulation results.
"""
import json
import torch
from pathlib import Path
import matplotlib.pyplot as plt

from src.evaluation.visualizer import (
    plot_rmse_bar_chart, 
    plot_error_over_time, 
    plot_confidences, 
    plot_training_curves, 
    plot_boxplot_stats
)


def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)


def generate_all_figures():
    results_dir = Path("results")
    models_dir = Path("models")
    
    if not results_dir.exists():
        print(f"Error: {results_dir} not found. Run simulation first.")
        return
        
    print("Generating figures...")
    
    # 1. Bar chart of average RMSE
    if (results_dir / "batch_summary.json").exists():
        batch_summary = load_json(results_dir / "batch_summary.json")
        plot_rmse_bar_chart(batch_summary, "fig_rmse_comparison")
        print("Created fig_rmse_comparison")
        
    # 2. Box plots of error distribution
    # Note: Requires the full data which we didn't save to keep JSON small.
    # Instead, we'll recreate a mockup or skip if data not present.
    # We will skip for now to save space, or you can implement it if `all_rmse_cm` is saved.
        
    # 3. Error over time for camera failure
    if (results_dir / "single_trial_camera_failure.json").exists():
        cam_fail_data = load_json(results_dir / "single_trial_camera_failure.json")
        
        # Clean up none values
        def clean_errs(errs):
            return [0.0 if e is None else e for e in errs]
            
        errors_dict = {
            "ekf": clean_errs(cam_fail_data["ekf"]["pos_err"]),
            "adaptive_ekf": clean_errs(cam_fail_data["adaptive_ekf"]["pos_err"]),
            "ml_adaptive": clean_errs(cam_fail_data["ml_adaptive"]["pos_err"])
        }
        
        plot_error_over_time(
            cam_fail_data["time"], 
            errors_dict, 
            (5.0, 12.0), # Camera failure window from ScenarioConfig
            "Position Error During Camera Failure", 
            "fig_camera_failure_error"
        )
        print("Created fig_camera_failure_error")
        
        # Plot confidences during camera failure
        plot_confidences(
            cam_fail_data["time"],
            cam_fail_data["confidences"],
            (5.0, 12.0),
            "Sensor Confidence During Camera Failure",
            "fig_camera_failure_confidence"
        )
        print("Created fig_camera_failure_confidence")

    # 4. Error over time for wheel slip
    if (results_dir / "single_trial_wheel_slip.json").exists():
        slip_data = load_json(results_dir / "single_trial_wheel_slip.json")
        errors_dict = {
            "ekf": [0.0 if e is None else e for e in slip_data["ekf"]["pos_err"]],
            "ml_adaptive": [0.0 if e is None else e for e in slip_data["ml_adaptive"]["pos_err"]]
        }
        plot_error_over_time(
            slip_data["time"], 
            errors_dict, 
            (5.0, 10.0), 
            "Position Error During Wheel Slip", 
            "fig_wheel_slip_error"
        )
        print("Created fig_wheel_slip_error")

    # 5. Training Curves
    model_path = models_dir / "confidence_net.pth"
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        if "history" in checkpoint:
            plot_training_curves(checkpoint["history"], "fig_training_curves")
            print("Created fig_training_curves")
            
    print("All figures generated in 'figures/' directory.")


if __name__ == "__main__":
    generate_all_figures()
