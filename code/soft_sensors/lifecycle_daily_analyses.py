"""
Pipeline step 6 — operation after the implementation, with ONE laboratory analysis per day, during DEPLOY_DAYS days of slow
catalyst decay (activity from 1 to 0.96, 0.92 or 0.88 at day 60; see generate_datasets.py).

The models are those trained in pipeline step 5 on the 6-month history. Each day the analysis (at the end of the day) is compared
with the soft sensor estimate at the same instant. Maintenance strategies, using only these daily analyses:
  none        no update;
  bias        bias correction: the mean error of the M_BIAS most recent analyses is added to the estimates of the next
              day (Vijayan et al., 2023; Lawrence et al., 2024);
  retraining  retraining triggered by an indicator: the daily errors are filtered (first-order filter, factor
              FILTER_FACTOR — filtered-error indicator of Lu and Chiang, 2018); when the filtered error exceeds
              LIMIT_SIGMAS standard deviations (computed from the validation errors) in N_CONSECUTIVE consecutive analyses
              (Chen et al., 2015), the model is retrained on the most recent WINDOW_DAYS days (history days with 6 analyses
              per day + deployment days with 1): networks from the current weights (FINE_TUNE_EPOCHS Adam epochs, physics
              penalty of M3/M4 with the nominal k0 on all instants of the window); PLS refitted on the window labels.
MB has no parameters to retrain: only "none" and "bias".
The error is always measured against the true C of every minute (simulation); the daily analyses are the only
information used by the strategies.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cstr_simulation.generate_datasets import (HISTORY_DAYS, LAB_INTERVAL_HISTORY, LAB_INTERVAL_DEPLOY, N_REPLICATES,
                                               SLOW_DECAY_FINAL)
from orchestrator.paths import CACHE
from . import data_preparation as D, estimators as E, metrics as Mt
from .progress import run_tasks
from .soft_sensor_config import M_BIAS, FILTER_FACTOR, LIMIT_SIGMAS, N_CONSECUTIVE, WINDOW_DAYS

Dataset = dict[str, Any]
INI = Mt.INI
STRATEGIES = ("none", "bias", "retraining")
LAST_MONTH_START = 30   # days 31–60 (0-based index 30) are summarised separately


def _predict(model: Any, kind: str, d: Dataset) -> np.ndarray:
    """Estimates of a PLS sensor (kind == "PLS") or of a network model dictionary."""
    return model.predict(d) if kind == "PLS" else E.predict_network(model, d)


def day_rmse(p: np.ndarray, d: Dataset) -> np.ndarray:
    """RMSE of each day (row) against the true C, from instant INI."""
    return np.sqrt(((p - d["C_v"])[:, INI:] ** 2).mean(axis=1))


def bias_corrected(p: np.ndarray, d: Dataset) -> np.ndarray:
    """Adds to day k the mean error of the analyses of days k-1 ... k-M_BIAS (one analysis at the end of each day).
    Day 0 has no previous analysis and is not corrected."""
    daily_error = d["C"][:, -1] - p[:, -1]
    corrected = p.copy()
    for day in range(1, p.shape[0]):
        corrected[day] += daily_error[max(0, day - M_BIAS):day].mean()
    return corrected


def validation_sigma(m: Any, kind: str, dva: Dataset) -> float:
    """Standard deviation of the errors at the validation labels: the scale of the control limit of the indicator."""
    prediction = _predict(m, kind, dva)
    labels = D.label_mask(prediction.shape[1])
    return float((dva["C"] - prediction)[:, labels].std())


def _retraining_window(hist: Dataset, dep: Dataset, last_day: int, n_instants: int) -> tuple[Dataset, np.ndarray]:
    """Data of the WINDOW_DAYS most recent days up to deployment day last_day (inclusive) and its label mask.

    When fewer deployment days exist, the window is completed with the last days of the history; history days have 6
    analyses per day and deployment days have 1.
    """
    n_deployment_days = min(last_day + 1, WINDOW_DAYS)
    n_history_days = WINDOW_DAYS - n_deployment_days
    parts = [D.subset(hist, slice(HISTORY_DAYS - n_history_days, HISTORY_DAYS))] if n_history_days else []
    parts += [D.subset(dep, slice(last_day + 1 - n_deployment_days, last_day + 1))]
    window = D.concat_days(*parts)
    history_labels = D.label_mask(n_instants, LAB_INTERVAL_HISTORY)
    deployment_labels = D.label_mask(n_instants, LAB_INTERVAL_DEPLOY)
    mask = np.concatenate([np.broadcast_to(history_labels, (n_history_days, n_instants)),
                           np.broadcast_to(deployment_labels, (n_deployment_days, n_instants))], axis=0)
    return window, mask


def triggered_retraining(m: Any, kind: str, dep: Dataset, hist: Dataset, sigma: float,
                         hp: dict[str, Any]) -> tuple[np.ndarray, list[int]]:
    """Day-by-day operation with the retraining rule.

    Each day: predict, update the filtered error with the analysis at the end of the day, and count how many
    consecutive analyses exceed the control limit. After N_CONSECUTIVE exceedances (and if a next day exists), the model
    is retrained on the most recent window and the indicator is reset.

    Returns:
        (predictions of every day, shaped like dep["C"]; list of the days, 1-based, from which a retrained model is used).
    """
    n_days, n_instants = dep["C"].shape
    predictions = np.zeros((n_days, n_instants))
    # Stationary standard deviation of a first-order filter of white noise: sigma · sqrt(λ / (2 - λ)).
    limit = LIMIT_SIGMAS * sigma * np.sqrt(FILTER_FACTOR / (2 - FILTER_FACTOR))
    filtered_error, consecutive_exceedances, retraining_days = 0.0, 0, []
    for day in range(n_days):
        predictions[day] = _predict(m, kind, D.subset(dep, slice(day, day + 1)))[0]
        filtered_error = FILTER_FACTOR * (dep["C"][day, -1] - predictions[day, -1]) + (1 - FILTER_FACTOR) * filtered_error
        consecutive_exceedances = consecutive_exceedances + 1 if abs(filtered_error) > limit else 0
        if consecutive_exceedances < N_CONSECUTIVE or day >= n_days - 1:
            continue
        window, mask = _retraining_window(hist, dep, day, n_instants)
        m = E.PLSSensor(hp["PLS"]).fit(window, label_mask=mask) if kind == "PLS" else E.fine_tune(m, window, mask)
        retraining_days.append(day + 1)
        filtered_error, consecutive_exceedances = 0.0, 0
    return predictions, retraining_days


def task(t: tuple[str, int]) -> dict[str, Any]:
    """One (decay level, replicate): daily RMSE of PLS and M1–M4 under the three strategies.

    Returns:
        dict with level, r, exc (excursion mask per day), curves ((model, strategy) -> daily RMSE) and retrain
        (model -> retraining days).
    """
    level, r = t
    hp = Mt.best_hyperparameters()
    d_train, d_valid = D.history_split(r)
    history_days = D.history(r)
    deployment_days = D.deployment(r, level)
    result: dict[str, Any] = dict(level=level, r=r, exc=Mt.has_excursion(deployment_days), curves={}, retrain={})
    for kind in ["PLS"] + list(E.NETWORKS):
        model = (E.PLSSensor(hp["PLS"]).fit(d_train) if kind == "PLS"
                 else E.get_network(kind, hp[kind], r, d_train, d_valid))
        without_update = _predict(model, kind, deployment_days)
        result["curves"][(kind, "none")] = day_rmse(without_update, deployment_days)
        result["curves"][(kind, "bias")] = day_rmse(bias_corrected(without_update, deployment_days), deployment_days)
        retrained, days = triggered_retraining(model, kind, deployment_days, history_days,
                                               validation_sigma(model, kind, d_valid), hp)
        result["curves"][(kind, "retraining")] = day_rmse(retrained, deployment_days)
        result["retrain"][kind] = days
    return result


def _summary_row(level: str, model: str, strategy: str, r: int, daily_rmse: np.ndarray,
                 excursion: np.ndarray) -> dict[str, Any]:
    """RMSE over days 1–60 and 31–60, excluding the days with an excursion."""
    return dict(level=level, model=model, strategy=strategy, replicate=r,
                rmse_days_1_60=float(np.sqrt((daily_rmse[~excursion] ** 2).mean())),
                rmse_days_31_60=float(np.sqrt((daily_rmse[LAST_MONTH_START:][~excursion[LAST_MONTH_START:]] ** 2).mean())))


def _untrained_references(rows: list, curves: dict) -> None:
    """MB (none / bias) and the laboratory-only references; they do not depend on any training."""
    for level in SLOW_DECAY_FINAL:
        for r in range(N_REPLICATES):
            deployment_days = D.deployment(r, level)
            excursion = Mt.has_excursion(deployment_days)
            model_based = E.model_based_sensor(deployment_days)
            references = (("MB", "none", model_based), ("MB", "bias", bias_corrected(model_based, deployment_days)),
                          ("Lab 24 h", "—", Mt.lab_only(deployment_days, LAB_INTERVAL_DEPLOY)),
                          ("Lab 4 h", "—", Mt.lab_only(deployment_days, LAB_INTERVAL_HISTORY)))
            for model, strategy, prediction in references:
                daily_rmse = day_rmse(prediction, deployment_days)
                curves.setdefault((level, model, strategy), []).append(daily_rmse)
                rows.append(dict(_summary_row(level, model, strategy, r, daily_rmse, excursion), n_retrainings=0))


def run() -> None:
    """Runs this step (called by orchestrator.pipeline): writes 05_lifecycle_per_replicate.csv,
    05_lifecycle_summary.csv and cache/05_lifecycle_curves.npz."""
    rows: list[dict[str, Any]] = []
    curves: dict[tuple[str, str, str], list[np.ndarray]] = {}
    _untrained_references(rows, curves)
    tasks = [(level, r) for level in SLOW_DECAY_FINAL for r in range(N_REPLICATES)]
    for result in run_tasks("05_lifecycle", tasks, task, key=lambda t: f"{t[0]}_r{t[1]:02d}"):
        for (kind, strategy), daily_rmse in result["curves"].items():
            curves.setdefault((result["level"], kind, strategy), []).append(daily_rmse)
            retrained = strategy == "retraining"
            rows.append(dict(_summary_row(result["level"], kind, strategy, result["r"], daily_rmse, result["exc"]),
                             n_retrainings=len(result["retrain"][kind]) if retrained else 0,
                             retraining_days=" ".join(map(str, result["retrain"][kind])) if retrained else ""))
    per_replicate = pd.DataFrame(rows)
    per_replicate.to_csv(D.TAB + "/05_lifecycle_per_replicate.csv", index=False)
    group = ["level", "model", "strategy"]
    summary = per_replicate.groupby(group)[["rmse_days_1_60", "rmse_days_31_60", "n_retrainings"]].mean()
    summary["rmse_days_1_60_sd_replicates"] = per_replicate.groupby(group).rmse_days_1_60.std()
    summary.to_csv(D.TAB + "/05_lifecycle_summary.csv")
    np.savez_compressed(CACHE + "/05_lifecycle_curves.npz", **{"|".join(key): np.array(values) for key, values in curves.items()},
                        **{f"activity|{level}": D.activity(level) for level in SLOW_DECAY_FINAL})


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run()
