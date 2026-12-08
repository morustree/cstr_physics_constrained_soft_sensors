"""
Pipeline step 5 — final training with the chosen hyperparameters, in N_REPLICATES replicates (each with its own
6-month history and initialisation), and evaluation of all estimators in S1–S4.
S3: trained on the nominal plant, tested on a plant with a different k0.

References without a soft sensor (no training):
  MB          model-based soft sensor (nominal mass balance);
  Constant    C = nominal steady-state value (0.1 mol/L);
  Lab 4 h     only the laboratory, one analysis every 4 h (last analysed value held until the next analysis);
  Lab 24 h    only the laboratory, one analysis per day.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torch

from cstr_simulation.cstr_parameters import PLANT
from cstr_simulation.generate_datasets import LAB_INTERVAL_HISTORY, LAB_INTERVAL_DEPLOY, N_REPLICATES, N_TEST
from orchestrator.paths import CACHE
from . import data_preparation as D, estimators as E, metrics as Mt
from .progress import run_tasks
from .soft_sensor_config import MAX_WINDOW

# Phases of S4 (fouling from t = 200 min; the coolant valve saturates near t = 1000 min): instants [start, end).
S4_PHASES = {"0–200 (no fault)": (MAX_WINDOW - 1, 200), "200–600": (200, 600), "600–1000": (600, 1000),
             "1000–1200 (valve saturated)": (1000, 1201)}


def _save_network(model: dict[str, Any], kind: str, r: int) -> None:
    """Saves the weights in cache/networks (atomic), so that later steps can reuse the network of replicate r."""
    path = os.path.join(D.NETS, f"network_{kind}_r{r:02d}.pt")
    torch.save(model["net"].state_dict(), path + ".tmp")
    os.replace(path + ".tmp", path)


def one_replicate(r: int) -> dict[str, Any]:
    """Trains PLS and M1–M4 on the history of replicate r and evaluates them on every test scenario.

    Returns:
        dict with r; rows (one row of metrics per scenario and model); rmse_c (RMSE per test data set, keyed by
        (scenario, model)); s4 (mean squared error per instant in S4, over the data sets without excursion);
        info (validation RMSE and epochs of each network).
    """
    hp = Mt.best_hyperparameters()
    d_train, d_valid = D.history_split(r)
    scenarios = D.test_scenarios()
    models: dict[str, Any] = {"PLS": E.PLSSensor(hp["PLS"]).fit(d_train)}
    training_info = {}
    for kind in E.NETWORKS:
        model = E.train_network(kind, hp[kind], d_train, d_valid, seed=r)
        models[kind] = model
        training_info[kind] = dict(rmse_valid=model["rmse_valid"], epochs=model["epochs"])
        _save_network(model, kind, r)
    rows, rmse_per_set, s4_squared_error = [], {}, {}
    s4_without_excursion = ~Mt.has_excursion(scenarios["S4"])
    for scenario, data in scenarios.items():
        for model_name, model in models.items():
            prediction = model.predict(data) if model_name == "PLS" else E.predict_network(model, data)
            summary, rmse_sets = Mt.compute_metrics(prediction, data)
            rows.append(dict(scenario=scenario, model=model_name, replicate=r, **summary))
            rmse_per_set[(scenario, model_name)] = rmse_sets.astype(np.float32)
            if scenario == "S4":
                s4_squared_error[model_name] = ((prediction - data["C_v"]) ** 2)[s4_without_excursion].mean(axis=0).astype(np.float32)
    return dict(r=r, rows=rows, rmse_c=rmse_per_set, s4=s4_squared_error, info=training_info)


def references(scen: dict[str, Any]) -> tuple[list[dict], dict, dict]:
    """Metrics of the estimators without training (MB, Constant, Lab 4 h, Lab 24 h); replicate = -1.

    Returns (rows, RMSE per data set keyed by (scenario, model), S4 mean squared error per instant), in the same
    format as one_replicate.
    """
    rows, rmse_per_set, s4_squared_error = [], {}, {}
    s4_without_excursion = ~Mt.has_excursion(scen["S4"])
    for scenario, data in scen.items():
        estimates = (("MB", E.model_based_sensor(data)), ("Constant", np.full_like(data["C_v"], PLANT.C0)),
                     ("Lab 4 h", Mt.lab_only(data, LAB_INTERVAL_HISTORY)),
                     ("Lab 24 h", Mt.lab_only(data, LAB_INTERVAL_DEPLOY)))
        for model_name, prediction in estimates:
            summary, rmse_sets = Mt.compute_metrics(prediction, data)
            rows.append(dict(scenario=scenario, model=model_name, replicate=-1, **summary))
            rmse_per_set[(scenario, model_name)] = rmse_sets[None]
            if scenario == "S4":
                s4_squared_error[model_name] = ((prediction - data["C_v"]) ** 2)[s4_without_excursion].mean(axis=0).astype(np.float32)   # same type as the replicates
    return rows, rmse_per_set, s4_squared_error


def _save_rmse_per_set(rmse_per_set: dict, scenarios: dict[str, Any]) -> None:
    """cache/03_rmse_per_set.npz: "<scenario>|<model>" -> (replicates, N_TEST) and "exc|<scenario>" -> excursion mask
    (read by the Wilcoxon tests of step 9)."""
    excursion = {scenario: Mt.has_excursion(data) for scenario, data in scenarios.items()}
    np.savez_compressed(CACHE + "/03_rmse_per_set.npz",
                        **{f"{scenario}|{model}": np.array(values).reshape(-1, N_TEST)
                           for (scenario, model), values in rmse_per_set.items()},
                        **{"exc|" + scenario: mask for scenario, mask in excursion.items()})


def _save_s4_over_time(s4_squared_error: dict, s4: dict[str, Any]) -> None:
    """RMSE over time in S4 (mean over replicates): curves in cache/03_s4_rmse_over_time.npz and the RMSE of each
    phase in tables/03_s4_rmse_per_phase.csv."""
    curves, phases = {}, []
    for model, values in s4_squared_error.items():
        mean_squared_error = np.array(values).reshape(-1, s4["C"].shape[1]).mean(axis=0)
        curves[model] = np.sqrt(mean_squared_error)
        for phase, (start, end) in S4_PHASES.items():
            phases.append(dict(model=model, phase=phase, rmse=float(np.sqrt(mean_squared_error[start:end].mean()))))
    np.savez_compressed(CACHE + "/03_s4_rmse_over_time.npz", t=s4["t"], **curves)
    (pd.DataFrame(phases).pivot(index="model", columns="phase", values="rmse")[list(S4_PHASES)]
     .to_csv(D.TAB + "/03_s4_rmse_per_phase.csv"))


def run() -> None:
    """Runs this step (called by orchestrator.pipeline): N_REPLICATES replicates (resumable, parallel), then the tables and caches."""
    scenarios = D.test_scenarios()
    rows, rmse_per_set, s4_squared_error = references(scenarios)
    replicate_results = run_tasks("03_final_training", list(range(N_REPLICATES)), one_replicate, key=lambda r: f"r{r:02d}")
    training_info = {}
    for result in replicate_results:
        rows += result["rows"]
        training_info[result["r"]] = result["info"]
        for key, values in result["rmse_c"].items():
            rmse_per_set.setdefault(key, []).append(values)
        for key, values in result["s4"].items():
            s4_squared_error.setdefault(key, []).append(values)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(D.TAB + "/03_metrics_per_replicate.csv", index=False)
    _save_rmse_per_set(rmse_per_set, scenarios)
    _save_s4_over_time(s4_squared_error, scenarios["S4"])
    Mt.save_json(training_info, "03_training_info.json")
    columns = ["rmse_median", "rmse_mean", "rmse_reg", "mae_reg", "r2_reg", "rmse_all", "r2_all", "pct_infeasible",
               "mean_abs_R", "frac_sets_excursion"]
    summary = metrics.groupby(["scenario", "model"])[columns].mean()
    summary["rmse_median_sd_replicates"] = metrics.groupby(["scenario", "model"])["rmse_median"].std()
    summary.to_csv(D.TAB + "/03_scenario_summary.csv")


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run()
