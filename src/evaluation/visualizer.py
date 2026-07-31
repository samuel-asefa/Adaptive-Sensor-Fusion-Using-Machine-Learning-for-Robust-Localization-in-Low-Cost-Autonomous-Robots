"""
Visualisation functions for generating paper figures.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path

# Use a clean style for publication
plt.style.use('seaborn-v0_8-whitegrid')
import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 12
mpl.rcParams['axes.labelsize'] = 14
mpl.rcParams['xtick.labelsize'] = 12
mpl.rcParams['ytick.labelsize'] = 12
mpl.rcParams['legend.fontsize'] = 12
mpl.rcParams['figure.titlesize'] = 16


def set_style():
    pass # Style already set above


def save_fig(fig, filename, out_dir="figures"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    # Save as high-res PNG and PDF
    fig.savefig(out_path / f"{filename}.png", dpi=300, bbox_inches='tight')
    fig.savefig(out_path / f"{filename}.pdf", bbox_inches='tight')


def plot_trajectory_comparison(true_states, est_states_dict, title, filename):
    fig, ax = plt.subplots(figsize=(8, 6))
    
    true_traj = np.array(true_states)
    ax.plot(true_traj[:, 0], true_traj[:, 1], 'k--', linewidth=2, label="Ground Truth")
    
    colors = {"ekf": "red", "adaptive_ekf": "orange", "ml_adaptive": "blue"}
    labels = {"ekf": "Standard EKF", "adaptive_ekf": "Adaptive EKF", "ml_adaptive": "Proposed ML Fusion"}
    
    for method, states in est_states_dict.items():
        if method in colors:
            est_traj = np.array(states)
            ax.plot(est_traj[:, 0], est_traj[:, 1], color=colors[method], linewidth=1.5, label=labels[method], alpha=0.8)
            
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_title(title)
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    
    save_fig(fig, filename)
    plt.close(fig)


def plot_rmse_bar_chart(results_summary, filename):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scenarios = list(results_summary.keys())
    methods = ["dead_reckoning", "ekf", "adaptive_ekf", "ml_adaptive"]
    labels = ["Dead Reckoning", "Standard EKF", "Adaptive EKF", "ML Adaptive Fusion"]
    
    x = np.arange(len(scenarios))
    width = 0.2
    
    for i, method in enumerate(methods):
        means = [results_summary[s][method]["mean_rmse_cm"] for s in scenarios]
        stds = [results_summary[s][method]["std_rmse_cm"] for s in scenarios]
        
        ax.bar(x + (i - 1.5) * width, means, width, yerr=stds, label=labels[i], capsize=5)
        
    ax.set_ylabel("Localization RMSE (cm)")
    ax.set_title("Average Localization Error by Scenario")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ").title() for s in scenarios])
    ax.legend()
    
    save_fig(fig, filename)
    plt.close(fig)


def plot_error_over_time(times, errors_dict, failure_window, title, filename):
    fig, ax = plt.subplots(figsize=(10, 5))
    
    colors = {"ekf": "red", "adaptive_ekf": "orange", "ml_adaptive": "blue"}
    labels = {"ekf": "Standard EKF", "adaptive_ekf": "Adaptive EKF", "ml_adaptive": "Proposed ML Fusion"}
    
    for method, errs in errors_dict.items():
        if method in colors:
            ax.plot(times, errs, color=colors[method], label=labels[method], linewidth=1.5)
            
    if failure_window:
        ax.axvspan(failure_window[0], failure_window[1], color='gray', alpha=0.2, label='Failure Injected')
        
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (m)")
    ax.set_title(title)
    ax.legend()
    
    save_fig(fig, filename)
    plt.close(fig)


def plot_confidences(times, confidences, failure_window, title, filename):
    fig, ax = plt.subplots(figsize=(10, 5))
    
    conf_arr = np.array(confidences)
    labels = ["Encoder", "IMU", "Ultrasonic", "Camera"]
    colors = ["green", "purple", "brown", "magenta"]
    
    for i in range(4):
        ax.plot(times, conf_arr[:, i], label=labels[i], color=colors[i], linewidth=2)
        
    if failure_window:
        ax.axvspan(failure_window[0], failure_window[1], color='gray', alpha=0.2, label='Failure Injected')
        
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Predicted Confidence")
    ax.set_title(title)
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    
    save_fig(fig, filename)
    plt.close(fig)


def plot_training_curves(history, filename):
    fig, ax = plt.subplots(figsize=(8, 5))
    
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], 'b-', label="Training Loss")
    ax.plot(epochs, history["val_loss"], 'r--', label="Validation Loss")
    
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.set_title("Neural Network Training History")
    ax.set_yscale('log')
    ax.legend()
    
    save_fig(fig, filename)
    plt.close(fig)


def plot_boxplot_stats(results_summary, filename):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    methods = ["ekf", "adaptive_ekf", "ml_adaptive"]
    labels = ["Standard EKF", "Adaptive EKF", "ML Adaptive Fusion"]
    
    data = []
    positions = []
    
    scenarios = list(results_summary.keys())
    
    for i, s in enumerate(scenarios):
        for j, method in enumerate(methods):
            data.append(results_summary[s][method]["all_rmse_cm"])
            positions.append(i * 4 + j)
            
    bplot = ax.boxplot(data, positions=positions, patch_artist=True, widths=0.6)
    
    colors = ['#ff9999', '#ffcc99', '#99ccff']
    for i, patch in enumerate(bplot['boxes']):
        patch.set_facecolor(colors[i % 3])
        
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[i], label=labels[i]) for i in range(3)]
    ax.legend(handles=legend_elements, loc='upper left')
    
    ax.set_xticks([i * 4 + 1 for i in range(len(scenarios))])
    ax.set_xticklabels([s.replace("_", " ").title() for s in scenarios])
    ax.set_ylabel("Localization RMSE (cm)")
    ax.set_title("Distribution of Localization Errors")
    
    save_fig(fig, filename)
    plt.close(fig)
