"""
Pipeline step 8, scenario S5 — catalyst decay (fault 1 of Pilario and Cao).

Evaluated from t = MAX_WINDOW-1 to S5_HORIZON (550 min), just before the loss of closed-loop stability (see cstr_simulation/stability_analysis.py).

The estimators are the same as in final_training_evaluation.py: trained and selected on fault-free data, with the
same hyperparameters and seeds (replicate r -> seed r): the weights saved in step 5 are reused (or trained and saved if
step 5 has not run yet).
Each S5 data set is compared with its paired reference "S5-ref" (same seed, no fault): the difference between the two
isolates the effect of the fault. S5 is not part of the maintenance study.
"""
from __future__ import annotations

import itertools
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from cstr_simulation.cstr_parameters import PLANT, FAULT_ONSET
from cstr_simulation.generate_datasets import N_REPLICATES, S5_HORIZON
from orchestrator.paths import CACHE
from . import data_preparation as D, estimators as E, metrics as Mt
from .progress import run_tasks

MOL_TO_MMOL = 1e3          # RMSE in mol/L -> mmol/L in the figures
BAR_AXIS_HEADROOM = 1.55   # F13(b): x axis up to 1.55 × the largest bar, leaving room for the legend

Dataset = dict[str, Any]
END = S5_HORIZON + 1   # instants 0 ... S5_HORIZON
PHASES = {"0–200 (no fault)": (Mt.INI, FAULT_ONSET), "200–550 (deactivation)": (FAULT_ONSET, END)}
FAULT_PHASE_COLUMN = "rmse 200–550 (deactivation)"
ORDER = ["MB", "PLS", "M1", "M2", "M3", "M4"]
COLOR = {"MB": "#2a78d6", "PLS": "#eb6834", "M1": "#1baf7a", "M2": "#eda100", "M3": "#e87ba4", "M4": "#008300"}
LABEL = {"MB": "MB (model-based)", "PLS": "PLS", "M1": "M1 (unconstrained)", "M2": "M2 (hard bound)",
         "M3": "M3 (penalty)", "M4": "M4 (both)"}


def window(d: Dataset, end: int = END) -> Dataset:
    """Keeps the instants 0 ... end-1 of every time series of a data dictionary."""
    return {key: (values[:end] if key == "t" else values[:, :end]) for key, values in d.items()}


def predictions(r: int, scen: dict[str, Dataset]) -> dict[str, dict[str, np.ndarray]]:
    """Predictions of PLS and M1–M4 of replicate r (networks of step 5), as scenario -> model -> estimates."""
    hp = Mt.best_hyperparameters()
    d_train, d_valid = D.history_split(r)
    pls = E.PLSSensor(hp["PLS"]).fit(d_train)
    estimates = {scenario: {"PLS": pls.predict(data)} for scenario, data in scen.items()}
    for kind in E.NETWORKS:
        model = E.get_network(kind, hp[kind], r, d_train, d_valid)
        for scenario, data in scen.items():
            estimates[scenario][kind] = E.predict_network(model, data)
    return estimates


def _metrics_row(scenario: str, model: str, replicate: int, prediction: np.ndarray, data: Dataset) -> tuple[dict, np.ndarray]:
    """Metric summary plus the RMSE of each phase (pooled over all data sets); also returns the RMSE per data set."""
    summary, rmse_per_set = Mt.compute_metrics(prediction, data)
    row = dict(scenario=scenario, model=model, replicate=replicate, **summary)
    for phase, (start, end) in PHASES.items():
        row["rmse " + phase] = float(np.sqrt(((prediction - data["C_v"])[:, start:end] ** 2).mean()))
    return row, rmse_per_set


def one_replicate(r: int) -> tuple[int, list[dict], dict, dict]:
    """Evaluates PLS and M1–M4 of replicate r on S5 and S5-ref.

    Returns (r, rows of metrics, RMSE per data set keyed by (scenario, model), mean squared error per instant keyed
    by (scenario, model)).
    """
    scenarios = {name: window(data) for name, data in D.catalyst_decay_scenario().items()}
    estimates = predictions(r, scenarios)
    rows, rmse_per_set, squared_error_over_time = [], {}, {}
    for scenario, data in scenarios.items():
        for model, prediction in estimates[scenario].items():
            row, rmse_sets = _metrics_row(scenario, model, r, prediction, data)
            rows.append(row)
            rmse_per_set[(scenario, model)] = rmse_sets.astype(np.float32)
            squared_error_over_time[(scenario, model)] = ((prediction - data["C_v"]) ** 2).mean(axis=0).astype(np.float32)
    return (r, rows, rmse_per_set, squared_error_over_time)


holm = Mt.holm   # Holm–Bonferroni adjusted p-values (metrics.py)


def _untrained_references(scenarios: dict[str, Dataset], rows: list, rmse_per_set: dict, squared_error_over_time: dict) -> None:
    """MB and the constant reference (no training); stored as a single "replicate" (-1)."""
    for scenario, data in scenarios.items():
        for model, prediction in (("MB", E.model_based_sensor(data)), ("Constant", np.full_like(data["C_v"], PLANT.C0))):
            row, rmse_sets = _metrics_row(scenario, model, -1, prediction, data)
            rows.append(row)
            rmse_per_set[(scenario, model)] = [rmse_sets]
            squared_error_over_time[(scenario, model)] = [((prediction - data["C_v"]) ** 2).mean(axis=0)]


def _degradation(summary: pd.DataFrame) -> pd.DataFrame:
    """Degradation caused by the fault: RMSE in the fault phase for S5 and for the paired fault-free S5-ref."""
    degradation = pd.DataFrame({model: dict(S5=summary.loc[("S5", model), FAULT_PHASE_COLUMN],
                                            ref=summary.loc[("S5-ref", model), FAULT_PHASE_COLUMN])
                                for model in ORDER + ["Constant"]}).T
    degradation["ratio_S5_ref"] = degradation.S5 / degradation.ref
    return degradation


def _wilcoxon_s5(rmse_per_set: dict) -> pd.DataFrame:
    """Paired Wilcoxon tests between every pair of estimators on S5 (per-data-set RMSE, mean over replicates),
    with Holm correction."""
    per_set = {model: np.mean(rmse_per_set[("S5", model)], axis=0) for model in ORDER}
    tests = []
    for model_a, model_b in itertools.combinations(ORDER, 2):
        tests.append(dict(A=model_a, B=model_b, median_A=float(np.median(per_set[model_a])),
                          median_B=float(np.median(per_set[model_b])),
                          frac_sets_A_better=float((per_set[model_a] < per_set[model_b]).mean()),
                          p=Mt.wilcoxon_p(per_set[model_a], per_set[model_b])))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p)
    return tests


def _figure(time_axis: np.ndarray, squared_error_over_time: dict, degradation: pd.DataFrame) -> None:
    """Figure F13: (a) S5 error over time; (b) fault-phase RMSE with and without the fault."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[1.4, 1]))
    ax = axs[0]
    moving_rms = lambda v, w=30: np.sqrt(np.convolve(v ** 2, np.ones(w) / w, mode="same"))   # 30-min moving RMS
    for model in ORDER:
        rmse_mmol = 1e3 * np.sqrt(np.mean(squared_error_over_time[("S5", model)], axis=0))
        # The first and last 15 min are cut because the moving window is incomplete there.
        ax.plot(time_axis[15:-15], moving_rms(rmse_mmol)[15:-15], color=COLOR[model], label=LABEL[model], lw=1.6)
    ax.axvline(FAULT_ONSET, color="#898781", ls="--", lw=0.9)
    ax.text(FAULT_ONSET + 6, 0.98, "deactivation onset", transform=ax.get_xaxis_transform(), fontsize=7.5,
            color="#52514e", va="top")
    ax.set_yscale("log"); ax.yaxis.set_major_formatter(fmt); ax.xaxis.set_major_formatter(fmt)
    ax.set_xlabel("time (min)"); ax.set_ylabel("RMSE (mmol/L, log scale)"); ax.set_xlim(0, S5_HORIZON)
    ax.set_title("(a) S5 — error over time (30-min moving average)", fontsize=10, loc="left")
    ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, 0.9))
    ax = axs[1]
    y = np.arange(len(ORDER))[::-1]
    ax.barh(y + 0.18, [MOL_TO_MMOL * degradation.loc[m, "S5"] for m in ORDER], height=0.36, color=[COLOR[m] for m in ORDER],
            label="with deactivation (S5)")
    ax.barh(y - 0.18, [MOL_TO_MMOL * degradation.loc[m, "ref"] for m in ORDER], height=0.36, color="#c3c2b7",
            label="fault-free (S5-ref)")
    ax.set_yticks(y, [LABEL[m] for m in ORDER]); ax.xaxis.set_major_formatter(fmt)
    ax.set_xlabel("RMSE between 200 and 550 min (mmol/L)")
    ax.set_xlim(0, MOL_TO_MMOL * max(degradation.loc[m, "S5"] for m in ORDER) * BAR_AXIS_HEADROOM)
    ax.set_title("(b) Effect of the fault on the same data sets", fontsize=10, loc="left"); ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "F13_s5_deactivation.png"), dpi=200)
    plt.close(fig)


def run() -> None:
    """Runs this step (called by orchestrator.pipeline): tables 08_s5_*, cache/08_s5_error_over_time.npz and
    figure F13."""
    scenarios = {name: window(data) for name, data in D.catalyst_decay_scenario().items()}
    rows: list[dict] = []
    rmse_per_set: dict = {}
    squared_error_over_time: dict = {}
    _untrained_references(scenarios, rows, rmse_per_set, squared_error_over_time)
    for _, replicate_rows, replicate_rmse, replicate_error in run_tasks("08_s5", list(range(N_REPLICATES)), one_replicate,
                                                                        key=lambda r: f"r{r:02d}"):
        rows += replicate_rows
        for key, values in replicate_rmse.items():
            rmse_per_set.setdefault(key, []).append(values)
        for key, values in replicate_error.items():
            squared_error_over_time.setdefault(key, []).append(values)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(D.TAB + "/08_s5_metrics_per_replicate.csv", index=False)
    columns = (["rmse_median", "rmse_reg", "mae_reg", "r2_reg", "pct_infeasible", "mean_abs_R", "frac_sets_excursion"]
               + ["rmse " + phase for phase in PHASES])
    summary = metrics.groupby(["scenario", "model"])[columns].mean()
    summary["rmse_median_sd_replicates"] = metrics.groupby(["scenario", "model"])["rmse_median"].std()
    summary.to_csv(D.TAB + "/08_s5_summary.csv")
    degradation = _degradation(summary)
    degradation.to_csv(D.TAB + "/08_s5_degradation.csv")
    tests = _wilcoxon_s5(rmse_per_set)
    tests.to_csv(D.TAB + "/08_s5_wilcoxon.csv", index=False)
    # RMSE over time, instants 0 ... S5_HORIZON (mean over replicates)
    np.savez_compressed(CACHE + "/08_s5_error_over_time.npz",
                        **{f"{scenario}|{model}": np.sqrt(np.mean(values, axis=0))
                           for (scenario, model), values in squared_error_over_time.items()})
    _figure(scenarios["S5"]["t"], squared_error_over_time, degradation)


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run()
