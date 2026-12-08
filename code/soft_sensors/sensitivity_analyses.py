"""
Pipeline step 7 — sensitivity analyses and verification tests (hyperparameters fixed = those of the search).
  A  length of the history available at time zero (5, 20, 60 days; 180 days = base case of step 5)
  C  physics weight lambda × residual form (exact × Euler), on the nominal plant
  D  without the measurement of Ci
  E  variants of the model-based sensor (including the interval between analyses used to reset its state) and test
     "residual ≈ 0 with true data"
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cstr_simulation import cstr
from cstr_simulation.cstr_parameters import PLANT, SAMPLING_INTERVAL
from cstr_simulation.generate_datasets import LAB_INTERVAL_HISTORY, LAB_INTERVAL_DEPLOY, N_REPLICATES
from . import data_preparation as D, estimators as E, metrics as Mt
from .progress import run_tasks
from .soft_sensor_config import HISTORY_LENGTHS, N_REP_SENS

LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]
N_REP_LAMBDA = min(5, N_REPLICATES)   # never more than the histories generated (quick mode: 3)
WITHOUT_CI = ["Ti", "Tci", "T", "Tc", "Qc"]
MB_RESET_INTERVALS = (10, LAB_INTERVAL_HISTORY, LAB_INTERVAL_DEPLOY, None)   # min; None = never reset
DIVERGENCE_RMSE = 1.0   # mol/L: a per-set RMSE above this (or not finite) counts as a divergent estimate

SensitivityTask = dict[str, Any]   # keys: exp ("A", "C" or "D"), r and the parameters of the experiment


def evaluate(mod: str, m: Any, d: dict) -> dict[str, float]:
    """Metric summary of a PLS sensor (mod == "PLS") or of a network model dictionary on the data d."""
    prediction = m.predict(d) if mod == "PLS" else E.predict_network(m, d)
    return Mt.compute_metrics(prediction, d)[0]


def _experiment_a(a: SensitivityTask, hp: dict, scenarios: dict) -> list[dict]:
    """A: PLS and M1–M4 trained on only the most recent a["days"] days of history, tested on S1."""
    r = a["r"]
    d_train, d_valid = D.history_split(r, n_days=a["days"])
    n_training_labels = int(D.label_mask(d_train["C"].shape[1]).sum() * d_train["C"].shape[0])
    rows = []
    for model_name in ["PLS"] + list(E.NETWORKS):
        model = (E.PLSSensor(hp[model_name]).fit(d_train) if model_name == "PLS"
                 else E.train_network(model_name, hp[model_name], d_train, d_valid, r))
        rows.append(dict(exp="A", history_days=a["days"], training_labels=n_training_labels, model=model_name,
                         replicate=r, scenario="S1", **evaluate(model_name, model, scenarios["S1"])))
    return rows


def _experiment_c(a: SensitivityTask, hp: dict, scenarios: dict) -> list[dict]:
    """C: M3 with physics weight a["lam"] and residual form a["form"], trained on the nominal plant and tested on S1."""
    r = a["r"]
    d_train, d_valid = D.history_split(r)
    test = scenarios["S1"]
    model = E.train_network("M3", dict(hp["M3"], lam=a["lam"]), d_train, d_valid, r, form=a["form"])
    return [dict(exp="C", plant=a["plant"], form=a["form"], lam=a["lam"], model="M3", replicate=r,
                 **evaluate("M3", model, test))]


def _experiment_d(a: SensitivityTask, hp: dict, scenarios: dict) -> list[dict]:
    """D: PLS and M1 without the measurement of Ci, tested on S1, S2- and S4."""
    r = a["r"]
    d_train, d_valid = D.history_split(r)
    models = {"PLS": E.PLSSensor(hp["PLS"], WITHOUT_CI).fit(d_train),
              "M1": E.train_network("M1", hp["M1"], d_train, d_valid, r, inputs=WITHOUT_CI)}
    return [dict(exp="D", model=model_name + " without Ci", replicate=r, scenario=scenario,
                 **evaluate(model_name, model, scenarios[scenario]))
            for scenario in ("S1", "S2-", "S4") for model_name, model in models.items()]


_EXPERIMENTS = {"A": _experiment_a, "C": _experiment_c, "D": _experiment_d}


def task(a: SensitivityTask) -> list[dict]:
    """Runs one task of experiment A, C or D and returns its rows of metrics (KeyError for an unknown experiment)."""
    experiment = _EXPERIMENTS.get(a["exp"])
    if experiment is None:
        raise KeyError(f"unknown experiment {a['exp']!r}")
    return experiment(a, Mt.best_hyperparameters(), D.test_scenarios())


def key(a: SensitivityTask) -> str:
    """File name of a task built from its items, e.g. "expA_days20_r3" (the order of the dict keys matters)."""
    return "_".join(f"{k}{v}" for k, v in a.items()).replace(" ", "").replace("%", "pct")


def _model_based_variants(test: dict) -> pd.DataFrame:
    """E (part 1): MB with each discretisation method and each reset interval, on S1."""
    rows = []
    for method in ("exact", "qss", "euler"):
        for interval in MB_RESET_INTERVALS:
            prediction = E.model_based_sensor(test, method=method, reset_at_labels=interval is not None,
                                              interval=interval or LAB_INTERVAL_DEPLOY)
            rmse_per_set = np.sqrt(((prediction - test["C_v"])[:, Mt.INI:] ** 2).mean(axis=1))
            rows.append(dict(method=method, reset_every_min=interval if interval else "no reset",
                             rmse_median=float(np.median(rmse_per_set)),
                             frac_sets_divergent=float((~np.isfinite(rmse_per_set) | (rmse_per_set > DIVERGENCE_RMSE)).mean())))
    return pd.DataFrame(rows)


def _residual_test_with_true_data() -> dict[str, dict[str, float]]:
    """E (part 2): RMS of the exact and Euler residuals evaluated on the TRUE C (should be ≈ 0 for the exact form
    without process noise), with true and with measured inputs."""
    results = {}
    dilution_rate = PLANT.Q / PLANT.V
    for noise_label, options in (("with process noise", {}), ("without process noise", dict(process_noise=False))):
        simulation = cstr.simulate(99, 20, **options)
        C = simulation["C_v"]
        for input_label, Ci, T in (("true inputs", simulation["Ci_v"], simulation["T_v"]),
                                   ("measured inputs", simulation["Ci"], simulation["T"])):
            A, B = D.affine_map(Ci, T)
            exact_residual = C[:, 1:] - (A * C[:, :-1] + B)
            euler_residual = ((C[:, 1:] - C[:, :-1]) / SAMPLING_INTERVAL
                              - (dilution_rate * (Ci[:, :-1] - C[:, :-1]) - PLANT.k0 * np.exp(-PLANT.E_R / T[:, :-1]) * C[:, :-1]))
            results[f"{noise_label} | {input_label}"] = dict(
                rms_residual_exact=float(np.sqrt((exact_residual ** 2).mean())),
                rms_residual_euler=float(np.sqrt((euler_residual ** 2).mean())), std_of_C=float(C.std()))
    return results


def _all_tasks() -> list[SensitivityTask]:
    """Tasks of experiments A, D and C, in a fixed order (their keys name the progress files)."""
    tasks = [dict(exp="A", days=n_days, r=r) for n_days in HISTORY_LENGTHS for r in range(N_REP_SENS)]
    tasks += [dict(exp="D", r=r) for r in range(N_REP_SENS)]
    tasks += [dict(exp="C", plant="nominal", form=form, lam=lam, r=r)
              for form in ("exact", "euler") for lam in LAMBDAS for r in range(N_REP_LAMBDA)]
    return tasks


def run() -> None:
    """Runs this step (called by orchestrator.pipeline): experiment E (no training), then A, C and D (resumable)."""
    scenarios = D.test_scenarios()
    _model_based_variants(scenarios["S1"]).to_csv(D.TAB + "/06E_model_based_sensor_variants.csv", index=False)
    Mt.save_json(_residual_test_with_true_data(), "06E_residual_test_true_data.json")
    rows = [row for task_rows in run_tasks("06_sensitivity", _all_tasks(), task, key=key) for row in task_rows]
    per_replicate = pd.DataFrame(rows)
    per_replicate.to_csv(D.TAB + "/06_sensitivity_per_replicate.csv", index=False)
    for experiment, group in (("A", ["history_days", "model"]), ("C", ["plant", "form", "lam"]), ("D", ["scenario", "model"])):
        summary = per_replicate[per_replicate.exp == experiment].groupby(group)["rmse_median"].agg(["mean", "std"])
        summary.to_csv(D.TAB + f"/06{experiment}_summary.csv")


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run()
