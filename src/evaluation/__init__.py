"""Evaluation package."""
from .statistics import compute_anova_and_ttests
from .visualizer import (set_style, save_fig, plot_trajectory_comparison, 
                         plot_rmse_bar_chart, plot_error_over_time, 
                         plot_confidences, plot_training_curves, plot_boxplot_stats)

__all__ = [
    "compute_anova_and_ttests",
    "set_style", "save_fig", "plot_trajectory_comparison",
    "plot_rmse_bar_chart", "plot_error_over_time",
    "plot_confidences", "plot_training_curves", "plot_boxplot_stats"
]