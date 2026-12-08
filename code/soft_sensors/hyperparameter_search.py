"""
Pipeline step 4 — architecture and hyperparameter search in stages (plan of 23/11; validation data only, no test data).

Stages (grids and sources in soft_sensor_config.py); every configuration is trained on ALL replicates, seed = replicate:
  0 window        L in WINDOWS, M1 STAGE0_LAYERS × STAGE0_WIDTH
  1 architecture  LAYERS × WIDTHS, M1; choice by the one-standard-error rule among networks with 2–6 layers
  2 training      LEARNING_RATES × WEIGHT_DECAYS, M1
  3 verification  the N_VERIFY best architectures of stage 1 as M1 (with the stage-2 training settings), and the chosen
                  architecture and REFERENCE_ARCH as M2, M3, M4 (λ = LAMBDA_REF); reported, does not change the choice
  4 λ             LAMBDA_GRID for M3 and for M4
PLS: full grid of window × number of components.
Statistics per stage: mean ± SD and standard error over the replicates, number of diverged networks and of networks
that reached MAX_EPOCHS, Friedman test with the replicates as blocks, and Wilcoxon (Holm) of each configuration
against the chosen one.
Outputs: tables/02_search_runs.csv (one row per network), 02_search_summary.csv, 02_search_tests.csv,
02_selected_hyperparameters.json (read by the later steps) and figures/F_search_architecture.png.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare

from cstr_simulation.generate_datasets import N_REPLICATES
from . import data_preparation as D, estimators as E, metrics as Mt
from .progress import run_tasks
from .soft_sensor_config import (WINDOWS, STAGE0_LAYERS, STAGE0_WIDTH, LAYERS, WIDTHS, MIN_DEEP_LAYERS, LEARNING_RATES,
                                 WEIGHT_DECAYS, INITIAL_LR, INITIAL_WD, N_VERIFY, REFERENCE_ARCH, LAMBDA_REF,
                                 LAMBDA_GRID, PLS_WINDOWS, PLS_MAX_COMPONENTS, MAX_EPOCHS, INPUTS)

REPLICATES = list(range(N_REPLICATES))


# ----------------------------------------------------------------------------- tasks (run in worker processes)
def net_task(t: dict[str, Any]) -> dict[str, Any]:
    """Trains one network (one configuration, one replicate) and returns its validation RMSE and epochs."""
    d_train, d_valid = D.history_split(t["r"])
    model = E.train_network(t["model"], t["hp"], d_train, d_valid, seed=t["r"])
    return dict(stage=t["stage"], config=t["config"], model=t["model"], r=t["r"], rmse_valid=model["rmse_valid"],
                epochs=model["epochs"], **t["hp"])


def pls_task(hp: dict[str, Any]) -> list[dict[str, Any]]:
    """Validation RMSE (at the labels) of one PLS configuration on every replicate."""
    rows = []
    for r in REPLICATES:
        d_train, d_valid = D.history_split(r)
        prediction = E.PLSSensor(hp).fit(d_train).predict(d_valid)
        labels = D.label_mask(prediction.shape[1])
        rows.append(dict(stage="PLS", config=f"L{hp['L']}_c{hp['ncomp']}", model="PLS", r=r,
                         rmse_valid=float(np.sqrt(((prediction - d_valid["C"])[:, labels] ** 2).mean())), **hp))
    return rows


# ----------------------------------------------------------------------------- helpers
def _run_stage(stage: str, configs: list[tuple[str, str, dict[str, Any]]]) -> pd.DataFrame:
    """Trains every (config name, model, hyperparameters) on every replicate; one task per network."""
    tasks = [dict(stage=stage, config=name, model=model, hp=hp, r=r) for name, model, hp in configs for r in REPLICATES]
    rows = run_tasks(f"02_stage{stage}", tasks, net_task, key=lambda t: f"{t['config']}_{t['model']}_r{t['r']:02d}")
    return pd.DataFrame(rows)


def n_parameters(L: int, layers: int, width: int) -> int:
    """Trainable weights and biases of an MLP with len(INPUTS)·L inputs, `layers` hidden layers and one output."""
    n_in = len(INPUTS) * L
    return n_in * width + width + (layers - 1) * (width * width + width) + width + 1


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD and standard error of the validation RMSE per (stage, config, model), with failure counts."""
    keys = ["stage", "config", "model"]
    runs = runs.assign(diverged=~np.isfinite(runs.rmse_valid.astype(float)),
                       max_epochs=(runs.epochs >= MAX_EPOCHS) if "epochs" in runs else False)
    stats = runs.groupby(keys, sort=False).agg(rmse_mean=("rmse_valid", "mean"), rmse_sd=("rmse_valid", "std"),
                                                n=("rmse_valid", "size"), n_diverged=("diverged", "sum"),
                                                n_max_epochs=("max_epochs", "sum"))
    stats["rmse_se"] = stats.rmse_sd / np.sqrt(stats.n)
    first = runs.drop_duplicates(keys).set_index(keys).drop(columns=["r", "rmse_valid", "epochs", "diverged", "max_epochs"],
                                                          errors="ignore")
    return stats.join(first).reset_index()


def best(summary: pd.DataFrame) -> pd.Series:
    """Configuration with the lowest mean validation RMSE (ties: the one listed first)."""
    return summary.sort_values("rmse_mean", kind="stable").iloc[0]


def one_standard_error(summary: pd.DataFrame) -> pd.Series:
    """One-standard-error rule (Hastie; Tibshirani; Friedman, 2009): among networks with MIN_DEEP_LAYERS or more
    layers, the configuration with fewest parameters whose mean RMSE is within one standard error of the best one."""
    deep = summary[summary.layers >= MIN_DEEP_LAYERS].copy()
    top = best(deep)
    deep["n_parameters"] = [n_parameters(int(c.L), int(c.layers), int(c.width)) for c in deep.itertuples()]
    within = deep[deep.rmse_mean <= top.rmse_mean + top.rmse_se]
    return within.sort_values(["n_parameters", "layers"], kind="stable").iloc[0]


def tests(runs: pd.DataFrame, stage: str, chosen: str, model: str | None = None) -> list[dict[str, Any]]:
    """Friedman test (replicates as blocks) and Wilcoxon (Holm) of each configuration against the chosen one."""
    part = runs[(runs.stage == stage) & ((runs.model == model) if model else True)]
    table = part.pivot_table(index="r", columns="config", values="rmse_valid", sort=False)
    rows = []
    if table.shape[1] >= 3:
        rows.append(dict(stage=stage, model=model or "", test="Friedman", config="all",
                         p=float(friedmanchisquare(*[table[c] for c in table]).pvalue)))
    others = [c for c in table if c != chosen]
    p_values = [Mt.wilcoxon_p(table[c].to_numpy(), table[chosen].to_numpy()) for c in others]
    for config, p, p_holm in zip(others, p_values, Mt.holm(p_values) if p_values else []):
        rows.append(dict(stage=stage, model=model or "", test=f"Wilcoxon vs {chosen}", config=config, p=p, p_holm=p_holm))
    return rows


def figure_architecture(summary: pd.DataFrame, chosen: pd.Series) -> None:
    """Heat map of the mean validation RMSE (mmol/L) of stage 1: hidden layers × neurons per layer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = summary.pivot_table(index="layers", columns="width", values="rmse_mean") * 1e3
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    image = ax.imshow(grid.to_numpy(), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(grid.shape[1]), grid.columns); ax.set_yticks(range(grid.shape[0]), grid.index)
    ax.set_xlabel("neurons per hidden layer"); ax.set_ylabel("hidden layers")
    row, col = list(grid.index).index(chosen.layers), list(grid.columns).index(chosen.width)
    ax.scatter([col], [row], marker="o", s=120, facecolors="none", edgecolors="white", linewidths=1.5)
    fig.colorbar(image, ax=ax, label="mean validation RMSE (mmol/L)")
    fig.tight_layout(); fig.savefig(os.path.join(D.FIG, "F_search_architecture.png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------- step
def run() -> None:
    """Runs this step (called by orchestrator.pipeline)."""
    base = dict(layers=STAGE0_LAYERS, width=STAGE0_WIDTH, lr=INITIAL_LR, wd=INITIAL_WD, lam=0.0)
    all_runs, test_rows = [], []

    # stage 0 — input window
    runs = _run_stage("0", [(f"L{L}", "M1", dict(base, L=L)) for L in WINDOWS])
    s0 = summarise(runs); window = int(best(s0).L); all_runs.append(runs)
    test_rows += tests(runs, "0", f"L{window}")

    # stage 1 — architecture
    base.update(L=window)
    runs = _run_stage("1", [(f"{n}x{w}", "M1", dict(base, layers=n, width=w)) for n in LAYERS for w in WIDTHS])
    s1 = summarise(runs); arch = one_standard_error(s1); all_runs.append(runs)
    base.update(layers=int(arch.layers), width=int(arch.width))
    test_rows += tests(runs, "1", f"{base['layers']}x{base['width']}")
    figure_architecture(s1, arch)

    # stage 2 — learning rate × L2
    runs = _run_stage("2", [(f"lr{lr:g}_wd{wd:g}", "M1", dict(base, lr=lr, wd=wd))
                            for lr in LEARNING_RATES for wd in WEIGHT_DECAYS])
    s2 = summarise(runs); training = best(s2); all_runs.append(runs)
    base.update(lr=float(training.lr), wd=float(training.wd))
    test_rows += tests(runs, "2", training.config)

    # stage 3 — verification (does not change the choice)
    deep = s1[s1.layers >= MIN_DEEP_LAYERS].sort_values("rmse_mean", kind="stable").head(N_VERIFY)
    verify = [(f"{int(c.layers)}x{int(c.width)}", "M1", dict(base, layers=int(c.layers), width=int(c.width)))
              for c in deep.itertuples()]
    for arch_hp in (dict(layers=base["layers"], width=base["width"]), REFERENCE_ARCH):
        for kind in ("M2", "M3", "M4"):
            lam = LAMBDA_REF if E.NETWORKS[kind][1] else 0.0
            verify.append((f"{arch_hp['layers']}x{arch_hp['width']}", kind, dict(base, **arch_hp, lam=lam)))
    runs = _run_stage("3", verify); s3 = summarise(runs); all_runs.append(runs)
    for kind in ("M1", "M2", "M3", "M4"):
        chosen_name = f"{base['layers']}x{base['width']}"
        if chosen_name in set(runs[runs.model == kind].config):
            test_rows += tests(runs, "3", chosen_name, kind)

    # stage 4 — physics weight λ of M3 and M4
    runs = _run_stage("4", [(f"lam{lam:g}", kind, dict(base, lam=lam)) for kind in ("M3", "M4") for lam in LAMBDA_GRID])
    s4 = summarise(runs); all_runs.append(runs)
    lam = {kind: best(s4[s4.model == kind]) for kind in ("M3", "M4")}
    for kind in ("M3", "M4"):
        test_rows += tests(runs, "4", lam[kind].config, kind)

    # PLS
    pls_configs = [dict(L=L, ncomp=c) for L in PLS_WINDOWS for c in range(1, min(len(INPUTS) * L, PLS_MAX_COMPONENTS) + 1)]
    pls_runs = pd.DataFrame([row for rows in run_tasks("02_pls", pls_configs, pls_task, key=lambda h: f"L{h['L']}_c{h['ncomp']}")
                             for row in rows])
    s_pls = summarise(pls_runs); best_pls = best(s_pls); all_runs.append(pls_runs)

    # outputs
    runs_all = pd.concat(all_runs, ignore_index=True)
    runs_all.to_csv(D.TAB + "/02_search_runs.csv", index=False)
    summarise(runs_all).to_csv(D.TAB + "/02_search_summary.csv", index=False)
    pd.DataFrame(test_rows).to_csv(D.TAB + "/02_search_tests.csv", index=False)
    s2_chosen = s2[s2.config == training.config].iloc[0]
    chosen: dict[str, dict[str, Any]] = {"PLS": dict(L=int(best_pls.L), ncomp=int(best_pls.ncomp),
                                                     rmse_valid_mean=float(best_pls.rmse_mean))}
    for kind in E.NETWORKS:
        net_hp = {key: base[key] for key in E.BASE_KEYS}
        if kind in lam:
            chosen[kind] = dict(net_hp, lam=float(lam[kind].lam), rmse_valid_mean=float(lam[kind].rmse_mean))
        else:
            source = s2_chosen if kind == "M1" else s3[(s3.model == kind) &
                                                       (s3.config == f"{base['layers']}x{base['width']}")].iloc[0]
            chosen[kind] = dict(net_hp, lam=0.0, rmse_valid_mean=float(source.rmse_mean))
    Mt.save_json(chosen, "02_selected_hyperparameters.json")


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run()
