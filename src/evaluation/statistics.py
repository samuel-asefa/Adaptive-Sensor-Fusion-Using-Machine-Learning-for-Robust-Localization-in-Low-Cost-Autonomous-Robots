"""
Statistical testing functions to compare the performance of different methods.
"""
import numpy as np
from scipy import stats


def compute_anova_and_ttests(rmse_results: dict):
    """
    Compute One-Way ANOVA and paired t-tests for localization RMSE.

    Args:
        rmse_results: Dictionary mapping method names to lists of RMSE values.

    Returns:
        Dictionary of statistical results.
    """
    # Extract arrays
    ekf_rmse = np.array(rmse_results["ekf"])
    a_ekf_rmse = np.array(rmse_results["adaptive_ekf"])
    ml_ekf_rmse = np.array(rmse_results["ml_adaptive"])
    dr_rmse = np.array(rmse_results["dead_reckoning"])

    # 1. One-way ANOVA
    # We compare EKF, Adaptive EKF, ML Adaptive
    f_stat, p_anova = stats.f_oneway(ekf_rmse, a_ekf_rmse, ml_ekf_rmse, dr_rmse)

    # 2. Paired t-tests
    # ML vs EKF
    t_stat_ekf, p_val_ekf = stats.ttest_rel(ml_ekf_rmse, ekf_rmse)
    
    # ML vs Adaptive EKF
    t_stat_a_ekf, p_val_a_ekf = stats.ttest_rel(ml_ekf_rmse, a_ekf_rmse)

    # 3. Cohen's d effect size
    def cohens_d(x, y):
        nx = len(x)
        ny = len(y)
        dof = nx + ny - 2
        pool_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / dof)
        return (np.mean(x) - np.mean(y)) / pool_std

    d_ekf = cohens_d(ml_ekf_rmse, ekf_rmse)
    d_a_ekf = cohens_d(ml_ekf_rmse, a_ekf_rmse)

    return {
        "anova": {"F": f_stat, "p": p_anova},
        "ttest_vs_ekf": {"t": t_stat_ekf, "p": p_val_ekf, "cohens_d": abs(d_ekf)},
        "ttest_vs_adaptive_ekf": {"t": t_stat_a_ekf, "p": p_val_a_ekf, "cohens_d": abs(d_a_ekf)}
    }
