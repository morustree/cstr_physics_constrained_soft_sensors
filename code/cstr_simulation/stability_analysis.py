"""
stability_analysis.py — pipeline step 3: closed-loop stability of the CSTR under catalyst decay (supports the choice of the S5 horizon).

  1. Steady state for a fixed catalyst activity a (T = Tsp, enforced by the integral action) and eigenvalues of the
     Jacobian of the 4 ODEs (3 balances + PI integrator); same for the open loop (Qc fixed) and for slower PI tunings.
  2. Critical activity a* at which the largest real part crosses zero, and the corresponding time t* for several
     decay rates: t* = t0 + ln(1/a*) / delta.
  3. Simulations with a frozen activity (no noise, 3000 min): does the system return to the steady state or keep oscillating?
  4. Deterministic simulation of fault 1 and onset of the oscillation in noisy data sets.
Outputs: tables/08_stability_*.csv/json and figures/F12_stability_deactivation.png.
"""
from __future__ import annotations

import dataclasses
import json
import os
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve

from . import cstr
from .cstr_parameters import PLANT, FAULT_ONSET, CATALYST_DECAY_RATE, Plant
from orchestrator.paths import TAB, FIG

ACTIVITIES_IN_TABLE = (1.00, 0.90, 0.80, 0.74, 0.65)   # the critical activity a* is inserted after 0.90
DECAY_RATES = (0.0005, 0.001, 0.002, 0.005)            # 1/min, for the critical time t*
PI_INTEGRAL_TIMES = (0.2, 0.5, 1.0)                    # min; 0.2 is the tuning of Pilario and Cao
ONSET_WINDOW = 30                                      # min, moving window of the oscillation detector


def rhs(x: np.ndarray, a: float, p: Plant = PLANT) -> np.ndarray:
    """Noise-free closed-loop derivatives at nominal inputs, for a fixed catalyst activity a."""
    nominal_inputs = dict(a=a, b=1.0, k0=p.k0, Ci=p.Ci_nom, Ti=p.Ti_nom, Tci=p.Tci_nom, v1=0, v2=0, v3=0)
    return cstr.derivatives(x, nominal_inputs, p)[0]


def steady_state(a: float, p: Plant = PLANT) -> np.ndarray:
    """Closed-loop steady state (C, T, Tc, I) for a fixed a. T = Tsp (enforced by the integral action); the unknowns
    C, Tc and the integrator state I (= Qc) are found with fsolve."""
    residual = lambda unknowns: rhs(np.array([unknowns[0], p.Tsp, unknowns[1], unknowns[2]]), a, p)[:3]
    concentration, jacket_temperature, integrator = fsolve(residual, [0.1, 416.0, 148.0], xtol=1e-12)
    return np.array([concentration, p.Tsp, jacket_temperature, integrator])


def jacobian(fun: Callable[[np.ndarray], np.ndarray], x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of fun at x, with a relative step eps · max(1, |x_i|)."""
    n_states = len(x)
    matrix = np.zeros((n_states, n_states))
    for i in range(n_states):
        perturbation = np.zeros(n_states)
        perturbation[i] = eps * max(1.0, abs(x[i]))
        matrix[:, i] = (fun(x + perturbation) - fun(x - perturbation)) / (2 * perturbation[i])
    return matrix


def max_real_part(a: float, p: Plant = PLANT) -> tuple[float, float]:
    """Largest real part of the closed-loop eigenvalues at the steady state of activity a, and the magnitude of the
    imaginary part of that eigenvalue (its oscillation frequency, rad/min)."""
    state = steady_state(a, p)
    eigenvalues = np.linalg.eigvals(jacobian(lambda y: rhs(y, a, p), state))
    dominant = np.argmax(eigenvalues.real)
    return eigenvalues.real[dominant], abs(eigenvalues.imag[dominant])


def open_loop_eigs(a: float, p: Plant = PLANT) -> np.ndarray:
    """Eigenvalues of the 3 balances with Qc fixed at its closed-loop steady-state value (open loop)."""
    state = steady_state(a, p)
    coolant_flow = state[3]

    def balances(y: np.ndarray) -> np.ndarray:
        concentration, temperature, jacket_temperature = y
        rate_constant = p.k0 * np.exp(-p.E_R / temperature)
        reaction_rate = a * rate_constant * concentration
        return np.array([p.Q / p.V * (p.Ci_nom - concentration) - reaction_rate,
                         p.Q / p.V * (p.Ti_nom - temperature) - p.dHr / (p.rho * p.Cp) * reaction_rate
                         - p.UA / (p.rho * p.Cp * p.V) * (temperature - jacket_temperature),
                         coolant_flow / p.Vc * (p.Tci_nom - jacket_temperature)
                         + p.UA / (p.rho * p.Cp * p.Vc) * (temperature - jacket_temperature)])
    return np.linalg.eigvals(jacobian(balances, state[:3]))


def frozen_activity_run(a: float, t_end: float = 3000.0, p: Plant = PLANT) -> dict[str, float]:
    """Simulates the noise-free closed loop with a constant activity a, starting from its steady state with a small
    perturbation of C; returns the ranges of T, C and Qc over the last 500 min (a wide range = sustained oscillation)."""
    initial_state = steady_state(a, p)
    initial_state[0] += 0.01   # small perturbation of C
    solution = solve_ivp(lambda t, y: rhs(y, a, p), (0, t_end), initial_state, method="Radau", rtol=1e-9, atol=1e-11,
                         t_eval=np.arange(0, t_end + 1, 1.0), max_step=0.05)
    temperature, concentration = solution.y[1][-500:], solution.y[0][-500:]
    coolant_flow = np.clip(p.Kc * (solution.y[1] - p.Tsp) + solution.y[3], p.Qc_min, p.Qc_max)[-500:]
    return dict(T_min=temperature.min(), T_max=temperature.max(), C_min=concentration.min(), C_max=concentration.max(),
                Qc_min=coolant_flow.min(), Qc_max=coolant_flow.max())


def critical_time(a: float, decay_rate: float = CATALYST_DECAY_RATE) -> float:
    """Time (min) at which the activity reaches a under exponential decay that starts at FAULT_ONSET."""
    return FAULT_ONSET + np.log(1 / a) / decay_rate


def plot(d: dict, a_star: float, a_grid: np.ndarray, curves: dict[float, list[float]],
         t_of: Callable[[float], float]) -> None:
    """Figure F12: (a) deterministic simulation of fault 1; (b) largest real part vs. activity for several PI tunings."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    t = d["t"]
    ax.plot(t, d["T_v"][0], color="#2a78d6", lw=1.0, label="T (K)")
    ax.set_xlabel("time (min)"); ax.set_ylabel("T (K)")
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax2 = ax.twinx()
    ax2.plot(t, d["a"][0], color="#eb6834", lw=1.8, label="activity a")
    ax2.set_ylabel("catalyst activity a (–)"); ax2.yaxis.set_major_formatter(fmt); ax2.set_ylim(0.55, 1.02)
    for x, text in ((FAULT_ONSET, "deactivation\nonset"), (t_of(a_star), f"loss of\nstability\n(a = {a_star:.3f})")):
        ax.axvline(x, color="#898781", ls="--", lw=0.9)
        ax.text(x + 10, 374, text, fontsize=7.5, color="#52514e", va="bottom")
    ax.set_ylim(370, 510); ax.set_title("(a) Simulation without noise or disturbances", fontsize=10, loc="left")
    ax = axs[1]
    for tau_i, color in zip(curves, ("#008300", "#eda100", "#e87ba4")):
        label = f"τI = {tau_i} min" + (" (Pilario; Cao)" if tau_i == 0.2 else "")
        ax.plot(a_grid, curves[tau_i], color=color, lw=1.8, label=label)
    ax.axhline(0, color="#0b0b0b", lw=0.8); ax.axvline(a_star, color="#898781", ls="--", lw=0.9)
    ax.invert_xaxis(); ax.set_xlabel("catalyst activity a (–)"); ax.set_ylabel("largest real part of the eigenvalues (1/min)")
    ax.text(0.97, 0.04, "stable (Re < 0)", transform=ax.transAxes, ha="right", fontsize=8, color="#52514e")
    ax.text(0.03, 0.93, "unstable (Re > 0)", transform=ax.transAxes, ha="left", fontsize=8, color="#52514e")
    ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax.set_title("(b) Closed-loop stability", fontsize=10, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "F12_stability_deactivation.png"), dpi=200)
    plt.close(fig)


def _stability_table(a_star: float) -> list[dict]:
    """Steady state, largest real part and (except at a*) the long-run range of a frozen-activity run per activity."""
    activities = ACTIVITIES_IN_TABLE[:2] + (round(a_star, 3),) + ACTIVITIES_IN_TABLE[2:]
    rows = []
    for a in activities:
        state = steady_state(a)
        real_part, _ = max_real_part(a)
        row = dict(a=a, t_min=critical_time(a), C_ss=state[0], Qc_ss=state[3], max_Re_lambda=real_part)
        row.update(frozen_activity_run(a) if abs(a - a_star) > 1e-3 else {})
        rows.append(row)
    return rows


def _oscillation_onset(deterministic: dict) -> dict:
    """Onset of the oscillation: deterministic (|T - Tsp| > 1 K) and in 20 noisy data sets with fault 1, where the
    30-min moving standard deviation of T exceeds 1.5 × its maximum in 20 fault-free data sets."""
    with_fault = cstr.simulate(42, 20, catalyst_decay=True)
    fault_free = cstr.simulate(43, 20)
    moving_std = lambda T: np.lib.stride_tricks.sliding_window_view(T, ONSET_WINDOW, axis=1).std(axis=-1)
    threshold = 1.5 * moving_std(fault_free["T_v"]).max()
    onsets = [int(np.argmax(row > threshold) + ONSET_WINDOW) for row in moving_std(with_fault["T_v"]) if (row > threshold).any()]
    deviates = np.abs(deterministic["T_v"][0] - PLANT.Tsp) > 1.0
    return {"oscillation_onset_deterministic_min": int(np.argmax(deviates)),
            "oscillation_onset_noisy_min": dict(n=len(onsets), min=min(onsets), median=float(np.median(onsets)),
                                                max=max(onsets))}


def run() -> None:
    """Runs this step (called by orchestrator.pipeline): writes 08_stability_summary.json, 08_stability_table.csv
    and figure F12."""
    summary: dict = {}
    # 1–2: critical activity a* (largest real part = 0) and the corresponding times
    a_star = brentq(lambda a: max_real_part(a)[0], 0.80, 0.90, xtol=1e-6)
    _, imaginary_at_a_star = max_real_part(a_star)
    summary["a_critical"] = a_star
    summary["t_critical_min"] = critical_time(a_star)
    summary["oscillation_period_min"] = 2 * np.pi / imaginary_at_a_star
    summary["t_critical_by_rate"] = {str(rate): critical_time(a_star, rate) for rate in DECAY_RATES}
    summary["open_loop_eigenvalues"] = {str(a): [str(np.round(e, 3)) for e in open_loop_eigs(a)] for a in (1.0, 0.74)}
    rows = _stability_table(a_star)
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "08_stability_table.csv"), index=False)
    # slower PI tunings
    a_grid = np.linspace(0.55, 1.0, 46)
    curves = {tau_i: [max_real_part(a, dataclasses.replace(PLANT, tauI=tau_i))[0] for a in a_grid]
              for tau_i in PI_INTEGRAL_TIMES}
    # 3–4: deterministic simulation of fault 1 and onset of the oscillation in noisy data sets
    deterministic = cstr.simulate(1, 1, catalyst_decay=True, process_noise=False, measurement_noise=False, disturb=False)
    summary.update(_oscillation_onset(deterministic))
    with open(os.path.join(TAB, "08_stability_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    plot(deterministic, a_star, a_grid, curves, critical_time)


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run()
