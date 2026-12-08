"""
Pipeline step 9 — paired Wilcoxon tests (with Holm correction) and figures.
Reads only the files produced by the previous steps; trains nothing (the networks of replicate 0 are reloaded for the
example figures).
"""
from __future__ import annotations

import itertools
import os
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator

from cstr_simulation.cstr_parameters import PLANT, FAULT_ONSET
from cstr_simulation.generate_datasets import (DEPLOY_DAYS, HISTORY_DAYS, LAB_INTERVAL_HISTORY, S2_LEVELS, S3_LEVELS,
                                               SLOW_DECAY_FINAL)
from orchestrator.paths import CACHE
from . import data_preparation as D, estimators as E, metrics as Mt

# ---------------------------------------------------------------- style (one fixed colour per estimator in all figures)
COLOR = {"MB": "#2a78d6", "PLS": "#eb6834", "M1": "#1baf7a", "M2": "#eda100", "M3": "#e87ba4", "M4": "#008300"}
MARKER = {"MB": "s", "PLS": "D", "M1": "o", "M2": "^", "M3": "v", "M4": "P"}
LABEL = {"MB": "MB (model-based)", "PLS": "PLS", "M1": "M1 (unconstrained)", "M2": "M2 (hard bound)",
         "M3": "M3 (penalty)", "M4": "M4 (both)"}
ORDER = ["MB", "PLS", "M1", "M2", "M3", "M4"]
STRATEGY_COLOR = {"none": "#2a78d6", "bias": "#eb6834", "retraining": "#1baf7a"}
INK, INK2, MUTED, GRID, AXIS, BACKGROUND = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
# Applied in run() only, so that importing this module does not change the global matplotlib settings.
STYLE = {"figure.facecolor": BACKGROUND, "axes.facecolor": BACKGROUND, "savefig.facecolor": BACKGROUND, "font.size": 9,
         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
         "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
         "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2, "lines.markersize": 6,
         "font.family": "DejaVu Sans"}
FMT = FuncFormatter(lambda v, _: f"{v:g}")
ABLATION_SCENARIOS = ["S1", "S2-", "S2+", "S3 k0-5%", "S3 k0+5%", "S4"]
# (effect, network WITH the constraint, network WITHOUT it): the four contrasts of the 2×2 ablation.
ABLATION_CONTRASTS = [("hard bound, without penalty", "M2", "M1"), ("hard bound, with penalty", "M4", "M3"),
                      ("penalty, without bound", "M3", "M1"), ("penalty, with bound", "M4", "M2")]


def simple_log_axis(ax: plt.Axes, ticks: Sequence[float], axis: str = "y") -> None:
    """Logarithmic axis with chosen ticks written in plain numbers (1; 2; 5; 10 ...)."""
    target = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    target.set_major_locator(FixedLocator(ticks)); target.set_major_formatter(FMT)
    target.set_minor_formatter(NullFormatter()); target.set_minor_locator(FixedLocator([]))


def v2(x: float, nd: int = 2) -> str:
    """Number formatted with nd decimals (labels on the bars)."""
    return f"{x:.{nd}f}"


def save(fig: plt.Figure, name: str) -> None:
    """Saves the figure to figures/<name> and closes it."""
    fig.savefig(os.path.join(D.FIG, name), dpi=170, bbox_inches="tight"); plt.close(fig)


def milli(v: Any) -> np.ndarray:
    """mol/L -> mmol/L (concentrations are easier to read in mmol/L)."""
    return 1e3 * np.asarray(v)


# ================================================================ 1. statistics
holm = Mt.holm   # Holm–Bonferroni adjusted p-values (metrics.py)


def _compare_pair(rmse: Any, scenario: str, model_a: str, model_b: str) -> dict[str, Any]:
    """Paired comparison of two estimators in one scenario, at two levels:
    per test data set (RMSE averaged over replicates) and per replicate (median RMSE over data sets)."""
    rmse_a, rmse_b = rmse[f"{scenario}|{model_a}"], rmse[f"{scenario}|{model_b}"]   # (replicates, data sets); MB has 1
    per_set_a, per_set_b = rmse_a.mean(axis=0), rmse_b.mean(axis=0)
    p_sets = Mt.wilcoxon_p(per_set_a, per_set_b)
    per_replicate_a, per_replicate_b = np.median(rmse_a, axis=1), np.median(rmse_b, axis=1)
    # MB is not trained: a single "replicate", repeated to pair with the network replicates. The test is then the
    # one-sample Wilcoxon test (network replicate medians against the MB value; Wilcoxon, 1945).
    one_sample = min(len(per_replicate_a), len(per_replicate_b)) == 1
    n_pairs = max(len(per_replicate_a), len(per_replicate_b))
    per_replicate_a, per_replicate_b = np.broadcast_to(per_replicate_a, n_pairs), np.broadcast_to(per_replicate_b, n_pairs)
    p_replicates = Mt.wilcoxon_p(per_replicate_a, per_replicate_b) if n_pairs > 1 else np.nan
    return dict(scenario=scenario, A=model_a, B=model_b, median_A=float(np.median(per_set_a)),
                median_B=float(np.median(per_set_b)), paired_median_diff=float(np.median(per_set_a - per_set_b)),
                frac_sets_A_better=float((per_set_a < per_set_b).mean()), p_sets=p_sets,
                frac_replicates_A_better=float((per_replicate_a < per_replicate_b).mean()), p_replicates=p_replicates,
                test_replicates="one-sample" if one_sample else "paired")


def statistics() -> pd.DataFrame:
    """Paired Wilcoxon tests between every pair of estimators in S1–S4, with Holm correction within each scenario.
    Writes and returns tables/07_wilcoxon_pairs.csv."""
    rmse = np.load(CACHE + "/03_rmse_per_set.npz")
    tables = []
    for scenario in ["S1"] + list(S2_LEVELS) + list(S3_LEVELS) + ["S4"]:
        table = pd.DataFrame([_compare_pair(rmse, scenario, a, b) for a, b in itertools.combinations(ORDER, 2)])
        table["p_sets_holm"] = holm(table.p_sets)
        table["p_replicates_holm"] = holm(table.p_replicates.fillna(1.0))
        tables.append(table)
    result = pd.concat(tables)
    result.to_csv(D.TAB + "/07_wilcoxon_pairs.csv", index=False)
    return result


def ablation_statistics() -> None:
    """Effect of each constraint in the 2×2 ablation (M1–M4 share the base configuration by construction): paired
    Wilcoxon test over the replicates, on the median RMSE of each replicate, Holm correction within each scenario.
    Writes tables/07_ablation_wilcoxon.csv."""
    rmse = np.load(CACHE + "/03_rmse_per_set.npz")
    tables = []
    for scenario in ABLATION_SCENARIOS:
        rows = []
        for effect, with_constraint, without_constraint in ABLATION_CONTRASTS:
            median_with = np.median(rmse[f"{scenario}|{with_constraint}"], axis=1)
            median_without = np.median(rmse[f"{scenario}|{without_constraint}"], axis=1)
            rows.append(dict(scenario=scenario, effect=effect, with_model=with_constraint, without_model=without_constraint,
                             rmse_with=float(median_with.mean()), rmse_without=float(median_without.mean()),
                             change_pct=float(100 * (median_with.mean() / median_without.mean() - 1)),
                             frac_replicates_improved=float((median_with < median_without).mean()),
                             p=Mt.wilcoxon_p(median_with, median_without)))
        table = pd.DataFrame(rows)
        table["p_holm"] = holm(table.p)
        tables.append(table)
    pd.concat(tables).to_csv(D.TAB + "/07_ablation_wilcoxon.csv", index=False)


# ================================================================ 2. figures
def fig_schematic() -> None:
    """F0 — schematic drawing (not data): reactor, jacket, controller, measurements and soft sensor."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    fig, ax = plt.subplots(figsize=(9.5, 4.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")
    blue, orange, green = COLOR["MB"], COLOR["PLS"], COLOR["M1"]
    def box(x, y, w, h, text, color, fs=8.5):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=BACKGROUND, ec=color, lw=1.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)
    def arrow(x0, y0, x1, y1, color=INK2, style="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, ls=style))
    ax.add_patch(Rectangle((20, 8), 24, 26, fc="#cde2fb", ec=blue, lw=1.8)); ax.add_patch(Rectangle((23, 11), 18, 23, fc=BACKGROUND, ec=blue, lw=1.8))
    ax.text(32, 23, "reactor\nA → B\n(exothermic)", ha="center", va="center", fontsize=9, color=INK)
    ax.text(32, 9.3, "cooling jacket", ha="center", va="center", fontsize=7.5, color=INK2)
    arrow(4, 38, 30, 38); arrow(30, 38, 30, 34.3); ax.text(4, 39.5, "feed: Ci, Ti  (measured)", fontsize=8, color=INK)
    arrow(41.3, 28, 56, 28); ax.text(45.5, 29.3, "outlet: C = ?", fontsize=8.5, color=INK, fontweight="bold")
    arrow(2, 14, 19.7, 14); ax.text(1, 9.2, "coolant: Tci, Qc\n(measured)", fontsize=8, color=INK)
    arrow(44.3, 12, 54, 12); ax.text(45.5, 13.3, "Tc (measured)", fontsize=8, color=INK)
    box(5, 24, 11, 6, "T\ncontroller", orange); arrow(23, 27, 16.5, 27, orange); ax.text(17.2, 28.2, "T", fontsize=8, color=INK)
    arrow(10.5, 23.6, 10.5, 14.6, orange, "--"); ax.text(11.3, 19.5, "opens/closes\nthe valve", fontsize=7.5, color=INK2)
    box(62, 22, 16, 12, "SOFT SENSOR\n(MB, PLS,\nM1–M4)", green, 9.5); arrow(78.5, 28, 91, 28, green); ax.text(80, 29.5, "estimate of C\nevery minute", fontsize=8, color=INK)
    arrow(55.5, 21.5, 61.6, 25, INK2, "--"); ax.text(46, 18.3, "6 continuous measurements\n(1 per minute)", fontsize=8, color=INK2, ha="left")
    box(62, 4, 16, 8, "laboratory:\n1 analysis of C per day\n(before: every 4 h)", MUTED, 7.5); arrow(70, 12.5, 70, 21.6, MUTED, "--"); ax.text(71, 16, "history (training) and\nmaintenance", fontsize=7.5, color=INK2)
    save(fig, "F0_schematic.png")


def fig_examples(scen: dict) -> None:
    """F1 and F2 — inputs and outputs of one S1 data set and one S4 data set (the first without excursion)."""
    for name, i, fname, title in (("S1", 0, "F1_example_normal_operation.png", "Normal operation (one S1 test data set)"),
                              ("S4", 0, "F2_example_fouling.png", "Jacket fouling from t = 200 min (one S4 data set)")):
        d = scen[name]; t = d["t"]
        i = int(np.where(~Mt.has_excursion(d))[0][0])          # first data set without excursion
        series = [("Ci_v", "Feed concentration Ci (mol/L)"), ("T_v", "Reactor temperature T (K)"), ("Qc_v", "Coolant flow rate Qc (L/min)"),
                  ("C_v", "Outlet concentration C (mol/L)")]
        if name == "S4": series = [("b", "Heat transfer factor b (–)")] + series[1:]
        fig, axs = plt.subplots(len(series), 1, figsize=(8, 1.7 * len(series)), sharex=True)
        for ax, (k, lab) in zip(axs, series):
            ax.plot(t, d[k][i], color=COLOR["MB"], lw=1.0); ax.set_title(lab, fontsize=9); ax.yaxis.set_major_formatter(FMT)
            if name == "S4": ax.axvline(FAULT_ONSET, color=MUTED, lw=0.8, ls="--")
        if name == "S4":
            axs[0].annotate("fault onset", (FAULT_ONSET, 0.45), xytext=(FAULT_ONSET + 15, 0.45), color=INK2, fontsize=8)
            axs[2].axhline(PLANT.Qc_max, color=MUTED, lw=0.8, ls=":"); axs[2].annotate("dotted line: valve limit (200 L/min)", (430, 103), color=INK2, fontsize=8)
        axs[-1].set_xlabel("time (min)"); fig.suptitle(title, x=0.125, ha="left", fontsize=11, fontweight="bold", color=INK, y=0.995)
        fig.tight_layout(); save(fig, fname)


def fig_excursion(scen: dict) -> None:
    """F11 — example of reactor extinction and re-ignition in normal operation: data set 158 of test S1."""
    d = scen["S1"]; i = 158 if d["C"].shape[0] > 158 else 0; s = slice(1000, 1160); t = d["t"][s]
    series = [("Ci_v", "Feed concentration Ci (mol/L)"), ("Qc_v", "Coolant flow rate Qc (L/min)"), ("T_v", "Reactor temperature T (K)"), ("C_v", "Outlet concentration C (mol/L)")]
    fig, axs = plt.subplots(4, 1, figsize=(8, 6.8), sharex=True)
    for ax, (k, lab) in zip(axs, series):
        ax.plot(t, d[k][i, s], color=COLOR["MB"], lw=1.2); ax.set_title(lab, fontsize=9); ax.yaxis.set_major_formatter(FMT)
    axs[1].axhline(PLANT.Qc_max, color=MUTED, lw=0.8, ls=":"); axs[1].annotate("valve at its limit (200 L/min)", (1001, 180), color=INK2, fontsize=8)
    axs[-1].set_xlabel("time (min)")
    fig.suptitle("Reactor extinction and re-ignition in normal operation (S1 data set 158)", x=0.125, ha="left", fontsize=11, fontweight="bold", color=INK, y=0.995)
    fig.tight_layout(); save(fig, "F11_example_excursion.png")


def fig_scenarios(res: pd.DataFrame) -> None:
    """F3 — median RMSE of each estimator in S1, S2- , S2+ and S4 (res: 03_scenario_summary)."""
    scen = ["S1", "S2-", "S2+", "S4"]; title = {"S1": "S1 — nominal", "S2-": "S2− — Ci 15 % lower", "S2+": "S2+ — Ci 15 % higher", "S4": "S4 — fouling"}
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for ax, c in zip(axs, scen):
        v = [milli(res.loc[(c, m), "rmse_median"]) for m in ORDER]; y = np.arange(len(ORDER))[::-1]
        ax.barh(y, v, color=[COLOR[m] for m in ORDER], height=0.62)
        for yi, vi in zip(y, v):
            ax.text(vi, yi, " " + v2(vi), va="center", ha="left", color=INK, fontsize=8)
        ax.set_yticks(y, [LABEL[m] for m in ORDER]); ax.set_title(title[c]); ax.set_xlim(0, max(v) * 1.28); ax.grid(axis="y", visible=False)
        ax.set_xlabel("median RMSE (mmol/L)"); ax.xaxis.set_major_formatter(FMT)
    fig.suptitle("Error per scenario — median RMSE over 250 test data sets (own scale in each panel)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    fig.tight_layout(); save(fig, "F3_rmse_per_scenario.png")


def fig_s3(res: pd.DataFrame) -> None:
    """F4 — median RMSE vs. k0 mismatch (S3): trained on the nominal plant, tested with altered k0."""
    x = [-20, -5, 0, 5, 20]; names = ["S3 k0-20%", "S3 k0-5%", "S1", "S3 k0+5%", "S3 k0+20%"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for m in ORDER:
        ax.plot(x, [milli(res.loc[(n, m), "rmse_median"]) for n in names], color=COLOR[m], marker=MARKER[m], label=LABEL[m])
    ax.set_title("S3 — trained on the nominal plant, tested with altered k0", fontsize=9)
    ax.set_xlabel("k0 mismatch relative to nominal (%)"); ax.set_xticks(x); simple_log_axis(ax, [1, 2, 5, 10, 20, 50])
    ax.set_ylabel("median RMSE (mmol/L, log scale)"); ax.legend(loc="upper center", ncol=2)
    fig.tight_layout(); save(fig, "F4_s3_kinetic_mismatch.png")


def smooth(v: np.ndarray, w: int = 30) -> np.ndarray:
    """Moving RMS over w instants (the input is an RMSE curve)."""
    return np.sqrt(np.convolve(v ** 2, np.ones(w) / w, mode="same"))


def fig_s4_time() -> None:
    """F5 — RMSE over time in S4 (fouling), without maintenance."""
    z = np.load(CACHE + "/03_s4_rmse_over_time.npz"); t = z["t"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for m in ORDER:
        y = milli(smooth(z[m])); ax.plot(t[15:-15], y[15:-15], color=COLOR[m], label=LABEL[m], lw=1.8)
        if m in ("MB", "PLS", "M4"): ax.text(t[-15] + 8, y[-16] * (0.93 if m == "PLS" else 1), m, color=INK, fontsize=8, va="center")
        if m == "M3": ax.text(t[-15] + 8, y[-16] * 1.08, "M1, M2, M3", color=INK, fontsize=8, va="center")
    ax.axvline(FAULT_ONSET, color=MUTED, lw=0.8, ls="--"); ax.text(FAULT_ONSET + 8, 40, "fouling onset", color=INK2, fontsize=8)
    simple_log_axis(ax, [1, 2, 5, 10, 20, 50]); ax.set_xlabel("time (min)"); ax.set_ylabel("RMSE (mmol/L, log scale)"); ax.set_xlim(0, 1330)
    ax.set_title("S4 without maintenance — error over time (30-min moving average; data sets without excursion)"); ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.2))
    save(fig, "F5_s4_error_over_time.png")


def fig_maintenance(level: str = "fast") -> None:
    """Operation with one analysis per day under slow catalyst decay: daily RMSE (mean over replicates) per strategy."""
    z = np.load(CACHE + "/05_lifecycle_curves.npz"); days = np.arange(1, DEPLOY_DAYS + 1)
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
    lab = milli(np.sqrt((z[f"{level}|Lab 24 h|—"] ** 2).mean(axis=0)))
    for ax, m in zip(axs.ravel(), ORDER):
        for strat, color in STRATEGY_COLOR.items():
            k = f"{level}|{m}|{strat}"
            if k not in z.files: continue
            ax.plot(days, milli(np.sqrt((z[k] ** 2).mean(axis=0))), color=color, label=strat, lw=1.6)
        ax.plot(days, lab, color=MUTED, lw=1.0, ls="--", label="laboratory only (1 per day)")
        ax.set_title(LABEL[m], fontsize=9); simple_log_axis(ax, [1, 2, 5, 10, 20, 50])
    for ax in axs[1]: ax.set_xlabel("day after deployment")
    for ax in axs[:, 0]: ax.set_ylabel("daily RMSE (mmol/L, log)")
    axs[0, 1].legend(title="maintenance strategy", ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.12))
    a60 = v2(SLOW_DECAY_FINAL[level])
    fig.suptitle(f"Operation with one analysis per day — slow catalyst deactivation (activity 1 → {a60} in {DEPLOY_DAYS} days)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK, y=1.0)
    fig.tight_layout(); save(fig, "F6_lifecycle_daily_analysis.png")


def fig_sensitivities(res: pd.DataFrame) -> None:
    """F7 (history length) and F8 (physics weight λ); also writes tables/07A_history_rmse.csv."""
    df = pd.read_csv(D.TAB + "/06_sensitivity_per_replicate.csv")
    base = pd.read_csv(D.TAB + "/03_metrics_per_replicate.csv"); base = base[(base.scenario == "S1") & (base.replicate >= 0) & (base.replicate < 10)]
    mb = milli(res.loc[("S1", "MB"), "rmse_median"])
    # A — length of the history available at time zero
    a = df[df.exp == "A"][["history_days", "model", "replicate", "rmse_median"]]
    a = pd.concat([a, base[base.model.isin(["PLS"] + list(E.NETWORKS))].assign(history_days=HISTORY_DAYS)[["history_days", "model", "replicate", "rmse_median"]]])
    g = a.groupby(["history_days", "model"]).rmse_median.mean().unstack().sort_index(); g.to_csv(D.TAB + "/07A_history_rmse.csv")
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m in ORDER[1:]:
        ax.plot(g.index, milli(g[m]), color=COLOR[m], marker=MARKER[m], label=LABEL[m])
    ax.axhline(mb, color=COLOR["MB"], ls="--", lw=1.5, label=LABEL["MB"] + " — does not use the history")
    simple_log_axis(ax, [1, 1.5, 2, 3, 5]); simple_log_axis(ax, list(g.index), "x")
    ax.set_xlabel("days of history (6 analyses per day)"); ax.set_ylabel("median RMSE in S1 (mmol/L, log)"); ax.set_title("A — length of the analysis history"); ax.legend(fontsize=7)
    fig.tight_layout(); save(fig, "F7_sensitivity_history.png")
    # C — lambda
    c = df[df.exp == "C"].groupby(["plant", "form", "lam"]).rmse_median.mean()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(LAMS := sorted(df[df.exp == "C"].lam.unique()), milli([c[("nominal", "exact", l)] for l in LAMS]), color=COLOR["M3"], marker="v", label="M3, exact residual (used)")
    ax.plot(LAMS, milli([c[("nominal", "euler", l)] for l in LAMS]), color=COLOR["M2"], marker="^", label="M3, Euler residual (alternative)")
    ax.axhline(mb, color=COLOR["MB"], ls="--", lw=1.5, label="MB")
    simple_log_axis(ax, LAMS, "x"); simple_log_axis(ax, [1.5, 2, 3, 4, 6]); ax.set_xlabel("physics penalty weight λ"); ax.set_ylabel("median RMSE (mmol/L, log)"); ax.set_title("C — nominal plant, test S1"); ax.legend(fontsize=7)
    fig.tight_layout(); save(fig, "F8_sensitivity_lambda.png")


def fig_parity(scen: dict) -> None:
    """F9 (estimated vs. true C, replicate 0) and F10 (five hours of an S1 data set)."""
    hp = Mt.best_hyperparameters(); dtr, dva = D.history_split(0); d = scen["S1"]
    ok = np.where(~Mt.has_excursion(d))[0][:20]; d = D.subset(d, ok)
    pred = {"MB": E.model_based_sensor(d), "PLS": E.PLSSensor(hp["PLS"]).fit(dtr).predict(d)}
    for kind in E.NETWORKS:
        pred[kind] = E.predict_network(E.get_network(kind, hp[kind], 0, dtr, dva), d)
    fig, axs = plt.subplots(2, 3, figsize=(9.5, 6.2), sharex=True, sharey=True)
    v = d["C_v"][:, Mt.INI:].ravel(); lim = (v.min() - 0.005, v.max() + 0.005)
    for ax, m in zip(axs.ravel(), ORDER):
        p = pred[m][:, Mt.INI:].ravel()
        ax.plot(v[::3], p[::3], ".", color=COLOR[m], ms=1.5, alpha=0.35, rasterized=True); ax.plot(lim, lim, color=INK2, lw=0.8)
        ax.set_title(f"{LABEL[m]}  RMSE = {v2(milli(np.sqrt(((p - v) ** 2).mean())))} mmol/L", fontsize=8.5); ax.xaxis.set_major_formatter(FMT); ax.yaxis.set_major_formatter(FMT); ax.set_xlim(lim); ax.set_ylim(lim)
    for ax in axs[1]: ax.set_xlabel("true C (mol/L)")
    for ax in axs[:, 0]: ax.set_ylabel("estimated C (mol/L)")
    fig.suptitle("Estimated vs. true in S1 (replicate 0; 20 test data sets without excursion)", x=0.01, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    fig.tight_layout(); save(fig, "F9_estimated_vs_true.png")
    # short time series
    fig, ax = plt.subplots(figsize=(9, 3.4)); s = slice(200, 500); t = d["t"][s]
    ax.plot(t, d["C_v"][0, s], color=INK, lw=2.2, label="true C")
    for m in ("MB", "PLS", "M1"):
        ax.plot(t, pred[m][0, s], color=COLOR[m], lw=1.2, label=LABEL[m])
    lab = D.label_mask(d["C"].shape[1], LAB_INTERVAL_HISTORY)[s]; ax.plot(t[lab], d["C"][0, s][lab], "o", mfc=BACKGROUND, mec=INK2, ms=7, label="analyses every 4 h (previous practice)")
    ax.yaxis.set_major_formatter(FMT); ax.set_xlabel("time (min)"); ax.set_ylabel("C (mol/L)"); ax.set_title("Five hours of an S1 test data set: what the soft sensor fills in between analyses"); ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "F10_example_time_series.png")


@matplotlib.rc_context(STYLE)   # style applied only inside this step, not to the whole process
def run() -> None:
    """Runs this step (called by orchestrator.pipeline): statistics first, then the figures F0–F11.

    Requires the outputs of steps 5–7 (tables 03_*, 06_*, cache/03_* and 05_*, networks of replicate 0).
    """
    scenario_summary = pd.read_csv(D.TAB + "/03_scenario_summary.csv", index_col=[0, 1])
    scenarios = D.test_scenarios()
    ablation_statistics()
    statistics()
    fig_schematic()
    fig_examples(scenarios)
    fig_excursion(scenarios)
    fig_scenarios(scenario_summary)
    fig_s3(scenario_summary)
    fig_s4_time()
    fig_maintenance()
    fig_sensitivities(scenario_summary)
    fig_parity(scenarios)

if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run()
