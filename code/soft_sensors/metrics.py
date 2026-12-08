"""
metrics.py — evaluation metrics and utilities shared by the step modules.

The error is always measured against the TRUE concentration (simulator state, without measurement noise), at the
instants t >= MAX_WINDOW-1, identical for all estimators.
"""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from cstr_simulation.cstr_parameters import PLANT
from . import data_preparation as D
from .soft_sensor_config import MAX_WINDOW

Dataset = dict[str, Any]

def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value; 1.0 when every paired difference is zero (no evidence of a
    difference), the same in every SciPy version (older ones raise an error in that case)."""
    if np.all(np.asarray(a) == np.asarray(b)):
        return 1.0
    return float(wilcoxon(a, b).pvalue)



def holm(p: Any) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (step-down, monotone, capped at 1), in the original order (Holm, 1979)."""
    p = np.asarray(p, float)
    adjusted = np.empty_like(p)
    running_max = 0.0
    for rank, index in enumerate(np.argsort(p)):
        running_max = max(running_max, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


INI = MAX_WINDOW - 1          # first evaluated instant (the longest input window is complete)
EXCURSION_THRESHOLD = 25.0    # K [ASSUMPTION] data set "with excursion": |T - Tsp| > 25 K at some instant
                              # (reactor ignition/extinction after valve saturation)


def has_excursion(d: Dataset) -> np.ndarray:
    """Boolean per data set: True when the measured T departs more than EXCURSION_THRESHOLD from the set point.

    Measured T (with noise), as industrial alarms act on the measured variable; its noise std (~0.03 K) is negligible
    against the 25 K threshold. The true T ("T_v") is kept only in the test sets.
    """
    return (np.abs(d["T"] - PLANT.Tsp) > EXCURSION_THRESHOLD).any(axis=1)


def _error_summary(errors: np.ndarray, true_values: np.ndarray, suffix: str) -> dict[str, float]:
    """RMSE, MAE and R² of the pooled errors of the selected data sets (NaN when none is selected)."""
    if errors.shape[0] == 0:
        return {f"rmse_{suffix}": np.nan, f"mae_{suffix}": np.nan, f"r2_{suffix}": np.nan}
    return {f"rmse_{suffix}": float(np.sqrt((errors ** 2).mean())),
            f"mae_{suffix}": float(np.abs(errors).mean()),
            f"r2_{suffix}": float(1 - (errors ** 2).sum() / ((true_values - true_values.mean()) ** 2).sum())}


def compute_metrics(pred: np.ndarray, d: Dataset, k0_physics_factor: float = 1.0) -> tuple[dict[str, float], np.ndarray]:
    """Metrics of the estimates pred (n_sets, n_instants) against the true C of d.

    Returns:
        (summary, RMSE of each data set). The summary has:
          rmse_median, rmse_q1, rmse_q3, rmse_mean  statistics of the per-data-set RMSE;
          frac_sets_excursion                        fraction of data sets with an excursion;
          rmse/mae/r2_reg                            pooled over the data sets WITHOUT excursion;
          rmse/mae/r2_all                            pooled over all data sets;
          pct_infeasible                             % of estimates outside [0, upper bound];
          mean_abs_R                                 mean |mass-balance residual| of consecutive estimates.
    """
    errors = (pred - d["C_v"])[:, INI:]
    true_values = d["C_v"][:, INI:]
    rmse_per_set = np.sqrt((errors ** 2).mean(axis=1))
    with_excursion = has_excursion(d)
    summary = dict(rmse_median=float(np.median(rmse_per_set)), rmse_q1=float(np.quantile(rmse_per_set, .25)),
                   rmse_q3=float(np.quantile(rmse_per_set, .75)), rmse_mean=float(rmse_per_set.mean()),
                   frac_sets_excursion=float(with_excursion.mean()))
    for suffix, selected in (("reg", ~with_excursion), ("all", np.ones_like(with_excursion))):
        summary.update(_error_summary(errors[selected], true_values[selected], suffix))
    upper = D.upper_bound(d["Ci"])[:, INI:]
    evaluated = pred[:, INI:]
    summary["pct_infeasible"] = float(100 * ((evaluated < 0) | (evaluated > upper)).mean())
    A, B = D.affine_map(d["Ci"], d["T"], k0=PLANT.k0 * k0_physics_factor)
    residual = pred[:, INI + 1:] - (A[:, INI:] * pred[:, INI:-1] + B[:, INI:])
    summary["mean_abs_R"] = float(np.abs(residual).mean())
    return summary, rmse_per_set


def lab_only(d: Dataset, interval: int) -> np.ndarray:
    """Reference "laboratory only" (no soft sensor): between two analyses the operator knows only the last analysed
    value of C (zero-order hold).

    The analysis made at the start of the data set (t = 0) is the first one; interval = 240 min (before the soft
    sensor) or 1440 min (one analysis per day).
    """
    n_instants = d["C"].shape[1]
    last_analysis = (np.arange(n_instants) // interval) * interval
    return d["C"][:, last_analysis]


def save_json(obj: Any, name: str) -> None:
    """Writes obj as JSON to tables/<name>."""
    with open(os.path.join(D.TAB, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def read_json(name: str) -> Any:
    """Reads tables/<name>."""
    with open(os.path.join(D.TAB, name), encoding="utf-8") as f:
        return json.load(f)


def best_hyperparameters() -> dict[str, dict[str, Any]]:
    """Hyperparameters chosen in step 4, keyed by model ("PLS", "M1"…"M4").

    Raises:
        FileNotFoundError: if step 4 (hyperparameter_search) has not run yet.
    """
    return read_json("02_selected_hyperparameters.json")
