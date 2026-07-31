"""
Main simulation script.
Runs the evaluation across all scenarios and saves results for visualization.
"""
import argparse
import json
import numpy as np
from pathlib import Path
import torch

from src.simulation.scenario import ALL_SCENARIOS, FAILURE_SCENARIOS
from src.simulation.runner import run_batch_experiment, measure_recovery_time, run_single_trial
from src.ml.confidence_net import ConfidenceNet
from src.ml.features import FeatureExtractor
from src.evaluation.statistics import compute_anova_and_ttests


def main():
    parser = argparse.ArgumentParser(description="Run Sensor Fusion Simulation")
    parser.add_argument("--trials", type=int, default=500, help="Number of trials per scenario")
    parser.add_argument("--model_path", type=str, default="models/confidence_net.pth", help="Path to trained model")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory (for feature stats)")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory to save results")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_dir.mkdir(exist_ok=True)

    print(f"=== Loading ML Model ({args.model_path}) ===")
    model = ConfidenceNet()
    try:
        checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Could not load model, running without ML component: {e}")
        model = None

    print(f"=== Loading Feature Statistics ({args.data_dir}) ===")
    try:
        feat_mean = np.load(Path(args.data_dir) / "feat_mean.npy")
        feat_std = np.load(Path(args.data_dir) / "feat_std.npy")
        feature_extractor = FeatureExtractor.from_statistics(feat_mean, feat_std)
        print("Feature statistics loaded.")
    except Exception as e:
        print(f"Could not load feature stats, using defaults: {e}")
        feature_extractor = FeatureExtractor()

    print(f"\n=== Running Batch Experiments ({args.trials} trials) ===")
    all_results = {}
    for scenario in ALL_SCENARIOS:
        print(f"\nScenario: {scenario.name.upper()}")
        results = run_batch_experiment(
            scenario=scenario,
            n_trials=args.trials,
            model=model,
            feature_extractor=feature_extractor,
            verbose=True
        )
        all_results[scenario.name] = results["summary"]

    print("\n=== Running Failure Recovery Experiments ===")
    recovery_results = {}
    for scenario in FAILURE_SCENARIOS:
        print(f"\nFailure Scenario: {scenario.name.upper()}")
        results = measure_recovery_time(
            scenario=scenario,
            n_trials=100,  # Run 100 trials for recovery timing
            model=model,
            feature_extractor=feature_extractor
        )
        recovery_results[scenario.name] = results
        
        # We also need a single trial of each failure scenario for visualization
        print(f"Saving single trial trajectory for {scenario.name}...")
        single_trial = run_single_trial(
            scenario=scenario,
            model=model,
            feature_extractor=feature_extractor,
            seed=42
        )
        # Simplify the data for JSON
        for method in ["dead_reckoning", "ekf", "adaptive_ekf", "ml_adaptive"]:
            if method in single_trial:
                single_trial[method]["pos_err"] = [float(x) if not np.isnan(x) else None for x in single_trial[method]["pos_err"]]
                single_trial[method]["heading_err"] = [float(x) if not np.isnan(x) else None for x in single_trial[method]["heading_err"]]
        
        with open(results_dir / f"single_trial_{scenario.name}.json", "w") as f:
            json.dump(single_trial, f)

    print("\n=== Computing Statistical Significance ===")
    # Combine RMSE across all main scenarios for overall ANOVA/t-test
    overall_rmse = {
        "ekf": [],
        "adaptive_ekf": [],
        "ml_adaptive": [],
        "dead_reckoning": []
    }
    for scenario in ALL_SCENARIOS:
        s_name = scenario.name
        for method in overall_rmse.keys():
            overall_rmse[method].extend(all_results[s_name][method]["all_rmse_cm"])
            
    stats_results = compute_anova_and_ttests(overall_rmse)
    
    print(f"ANOVA F={stats_results['anova']['F']:.1f}, p={stats_results['anova']['p']:.4f}")
    print(f"t-test (ML vs EKF): t={stats_results['ttest_vs_ekf']['t']:.2f}, p={stats_results['ttest_vs_ekf']['p']:.4f}, d={stats_results['ttest_vs_ekf']['cohens_d']:.2f}")

    # Remove all_rmse_cm lists before saving summary to keep JSON small
    clean_results = {}
    for s_name, s_data in all_results.items():
        clean_results[s_name] = {}
        for method, m_data in s_data.items():
            clean_results[s_name][method] = {k: v for k, v in m_data.items() if k != "all_rmse_cm"}

    print("\n=== Saving Results ===")
    with open(results_dir / "batch_summary.json", "w") as f:
        json.dump(clean_results, f, indent=4)
        
    with open(results_dir / "recovery_summary.json", "w") as f:
        json.dump(recovery_results, f, indent=4)
        
    with open(results_dir / "stats_summary.json", "w") as f:
        json.dump(stats_results, f, indent=4)

    # Save a normal single trial for trajectory plotting
    normal_trial = run_single_trial(
        scenario=ALL_SCENARIOS[0], # normal
        model=model,
        feature_extractor=feature_extractor,
        seed=123
    )
    with open(results_dir / "single_trial_normal.json", "w") as f:
        # Save limited data
        traj_data = {
            "time": normal_trial["time"],
            "confidences": normal_trial["confidences"]
        }
        json.dump(traj_data, f)
        
    print(f"Simulation complete. Results saved to {results_dir}")


if __name__ == "__main__":
    main()
