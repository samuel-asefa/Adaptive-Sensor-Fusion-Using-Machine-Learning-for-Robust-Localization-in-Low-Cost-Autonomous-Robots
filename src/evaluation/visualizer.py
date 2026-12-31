import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.style.use('seaborn-v0_8-whitegrid')
import matplotlib as mpl
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 12
mpl.rcParams['axes.labelsize'] = 14
mpl.rcParams['xtick.labelsize'] = 12
mpl.rcParams['ytick.labelsize'] = 12
mpl.rcParams['legend.fontsize'] = 12
mpl.rcParams['figure.titlesize'] = 16
mpl.rcParams['pdf.fonttype'] = 42

ERROR_COLORS = {"ekf": "red", "adaptive_ekf": "orange", "ml_adaptive": "blue"}
ERROR_LABELS = {"ekf": "Standard EKF", "adaptive_ekf": "Adaptive EKF", "ml_adaptive": "Proposed ML Fusion"}
BAR_METHODS = ["dead_reckoning", "ekf", "adaptive_ekf", "ml_adaptive"]
BAR_LABELS = ["Dead Reckoning", "Standard EKF", "Adaptive EKF", "ML Adaptive Fusion"]


def set_style():
    pass


def save_fig(fig, filename, out_dir="figures"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_path / f"{filename}.png", dpi=300, bbox_inches='tight')
    fig.savefig(out_path / f"{filename}.pdf", bbox_inches='tight')
    return [out_path / f"{filename}.png", out_path / f"{filename}.pdf"]


def _shade(ax, failure_windows):
    for i, (start, end) in enumerate(failure_windows):
        ax.axvspan(start, end, color='gray', alpha=0.2, label='Failure Injected' if i == 0 else None)


def plot_rmse_bar_chart(results_summary, filename, out_dir="figures"):
    fig, ax = plt.subplots(figsize=(10, 6))

    scenarios = list(results_summary.keys())
    x = np.arange(len(scenarios))
    width = 0.2
    n_trials = sorted({results_summary[s][m]["pos_rmse_cm"]["n"] for s in scenarios for m in BAR_METHODS})

    for i, method in enumerate(BAR_METHODS):
        stats = [results_summary[s][method]["pos_rmse_cm"] for s in scenarios]
        means = np.array([st["mean"] for st in stats])
        lower = means - np.array([st["ci95_low"] for st in stats])
        upper = np.array([st["ci95_high"] for st in stats]) - means
        bars = ax.bar(x + (i - 1.5) * width, means, width, yerr=[lower, upper], label=BAR_LABELS[i], capsize=5)
        ax.bar_label(bars, labels=[f"{m:.1f}" for m in means], padding=6, fontsize=9)

    ax.set_ylabel("Localization RMSE (cm)")
    ax.set_title("Average Localization Error by Scenario")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", " ").title() for s in scenarios])
    ax.set_ylim(bottom=0, top=ax.get_ylim()[1] * 1.08)
    ax.legend(loc="upper left")
    n_text = ", ".join(str(n) for n in n_trials)
    ax.text(0.99, 0.97, f"Bars: mean per-trial RMSE; error bars: 95% CI of the mean\n(n = {n_text} paired trials per scenario)",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.8"))

    paths = save_fig(fig, filename, out_dir)
    plt.close(fig)
    return paths


def plot_error_over_time(times, errors_dict, failure_windows, title, filename, out_dir="figures"):
    fig, ax = plt.subplots(figsize=(10, 5))

    for method, errs in errors_dict.items():
        if method in ERROR_COLORS:
            ax.plot(times, np.asarray(errs, dtype=float) * 100.0, color=ERROR_COLORS[method],
                    label=ERROR_LABELS[method], linewidth=1.5)

    _shade(ax, failure_windows)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position Error (cm)")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")

    paths = save_fig(fig, filename, out_dir)
    plt.close(fig)
    return paths


def plot_confidences(times, confidences, failure_windows, title, filename, out_dir="figures"):
    fig, ax = plt.subplots(figsize=(10, 5))

    conf_arr = np.asarray(confidences, dtype=float)
    labels = ["Encoder", "IMU", "Ultrasonic", "Camera"]
    colors = ["green", "tab:orange", "brown", "tab:blue"]

    for i in range(4):
        ax.plot(times, conf_arr[:, i], label=labels[i], color=colors[i], linewidth=2)

    _shade(ax, failure_windows)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Predicted Confidence")
    ax.set_title(title)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)

    paths = save_fig(fig, filename, out_dir)
    plt.close(fig)
    return paths


def plot_training_curves(history, filename, out_dir="figures"):
    fig, ax = plt.subplots(figsize=(8, 5))

    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], 'b-', label="Training Loss")
    ax.plot(epochs, history["val_loss"], 'r--', label="Validation Loss")
    best = history.get("best_epoch")
    if best:
        ax.axvline(best, color="0.4", linestyle=":", linewidth=1.5, label=f"Selected checkpoint (epoch {best})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.set_title("Neural Network Training History")
    ax.set_yscale('log')
    ax.legend()

    paths = save_fig(fig, filename, out_dir)
    plt.close(fig)
    return paths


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

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[i], label=labels[i]) for i in range(3)]
    ax.legend(handles=legend_elements, loc='upper left')

    ax.set_xticks([i * 4 + 1 for i in range(len(scenarios))])
    ax.set_xticklabels([s.replace("_", " ").title() for s in scenarios])
    ax.set_ylabel("Localization RMSE (cm)")
    ax.set_title("Distribution of Localization Errors")

    save_fig(fig, filename)
    plt.close(fig)
