"""
data_preparation.py — prepares the simulated data for the estimators: sparse labels, input windows, physical upper
bound, exact discretisation of the mass balance, and the chronological split of the 6-month history.

The simulation itself is in the package cstr_simulation; here the ready data sets are only requested.
A "data dictionary" maps variable names to arrays shaped (n_sets, n_instants); "t" holds the time axis and
"a_day" (deployment only) the daily catalyst activity.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from cstr_simulation.cstr_parameters import PLANT, SAMPLING_INTERVAL, Plant
from cstr_simulation.generate_datasets import (generate, history, deployment, activity, test_scenarios,  # noqa: F401
                                               catalyst_decay_scenario, HISTORY_DAYS, VALID_DAYS)
from orchestrator.paths import TAB, FIG, NETS  # noqa: F401  (re-exported for the step modules)
from .soft_sensor_config import INPUTS, LAB_INTERVAL, MAX_WINDOW

Dataset = dict[str, Any]
_PER_GROUP_KEYS = ("t", "a_day")   # entries that are not indexed by data set


def subset(d: Dataset, idx: Any) -> Dataset:
    """Selects data sets (rows) of a data dictionary; idx is anything valid as a NumPy row index (slice, list, mask)."""
    return {key: (values if key in _PER_GROUP_KEYS else values[idx]) for key, values in d.items()}


def label_mask(nt1: int, interval: int = LAB_INTERVAL) -> np.ndarray:
    """Boolean mask of the instants of a data set (length nt1) at which a laboratory analysis exists.

    Analyses are at t = interval, 2·interval, ... and only after the longest input window is complete.
    History (interval = 240 min): t = 240, 480, ..., 1440 min, i.e. 6 per day.
    """
    instants = np.arange(nt1)
    return (instants % interval == 0) & (instants >= MAX_WINDOW - 1) & (instants > 0)


def history_split(r: int, n_days: int = HISTORY_DAYS) -> tuple[Dataset, Dataset]:
    """Training and validation data of replicate r.

    Uses the most recent n_days of the 6-month history, split in chronological order: the oldest part for training
    and the most recent VALID_DAYS/HISTORY_DAYS fraction (at least one day) for validation — 150 + 30 days in the
    base case.
    """
    full_history = history(r)
    n_validation_days = max(1, int(round(n_days * VALID_DAYS / HISTORY_DAYS)))
    first_day = HISTORY_DAYS - n_days
    first_validation_day = HISTORY_DAYS - n_validation_days
    return (subset(full_history, slice(first_day, first_validation_day)),
            subset(full_history, slice(first_validation_day, HISTORY_DAYS)))


def input_matrix(d: Dataset, inputs: list[str] = INPUTS) -> np.ndarray:
    """Continuous (noisy) measurements stacked as (n_sets, n_instants, n_inputs)."""
    return np.stack([d[name] for name in inputs], axis=-1)


def windows(X: np.ndarray, L: int) -> np.ndarray:
    """Causal input windows: for each instant t, concatenates the measurements of t-L+1 ... t (never future values).

    Args:
        X: (n_sets, n_instants, n_features).
        L: window length.

    Returns:
        (n_sets, n_instants, L · n_features), oldest sample first. In the first L-1 instants the window is padded by
        repeating the first sample; those instants are excluded from labels and metrics (t < MAX_WINDOW-1).
    """
    n_instants = X.shape[1]
    padded = np.concatenate([np.repeat(X[:, :1], L - 1, axis=1), X], axis=1) if L > 1 else X
    return np.concatenate([padded[:, lag:lag + n_instants] for lag in range(L)], axis=-1)


def affine_map(Ci: np.ndarray, T: np.ndarray, k0: float = PLANT.k0, m: int = 20,
               p: Plant = PLANT) -> tuple[np.ndarray, np.ndarray]:
    """EXACT discretisation of the reactant mass balance between two samples.

    dC/dt = Q/V (Ci - C) - k(T) C is linear in C, so between t and t+1: C[t+1] = A[t]·C[t] + B[t], with A and B
    depending only on Ci (constant in the interval) and on T (linearly interpolated over m sub-intervals, each solved
    analytically).

    Returns:
        (A, B), both shaped (n_sets, n_instants - 1).
    """
    dilution_rate = p.Q / p.V
    A = np.ones_like(T[:, :-1])
    B = np.zeros_like(A)
    sub_step = SAMPLING_INTERVAL / m
    for i in range(m):
        midpoint_temperature = T[:, :-1] + (i + 0.5) / m * (T[:, 1:] - T[:, :-1])
        total_rate = dilution_rate + k0 * np.exp(-p.E_R / midpoint_temperature)
        decay = np.exp(-total_rate * sub_step)
        # Exact solution over the sub-interval: C ← decay·C + (Q/V)·Ci/total_rate·(1 - decay), composed with the previous ones.
        A = A * decay
        B = B * decay + dilution_rate * Ci[:, :-1] / total_rate * (1 - decay)
    return A, B


def upper_bound(Ci: np.ndarray) -> np.ndarray:
    """Physical upper bound of C at t: the largest feed concentration measured at t-1 and t (no reaction creates A)."""
    previous = np.concatenate([Ci[:, :1], Ci[:, :-1]], axis=1)
    return np.maximum(Ci, previous)


def concat_days(*ds: Dataset) -> Dataset:
    """Joins data dictionaries along the data-set axis (used to build retraining windows); keeps only the variables
    present in all of them."""
    shared_keys = [key for key in ds[0] if key not in _PER_GROUP_KEYS and all(key in d for d in ds)]
    return {"t": ds[0]["t"], **{key: np.concatenate([d[key] for d in ds], axis=0) for key in shared_keys}}
