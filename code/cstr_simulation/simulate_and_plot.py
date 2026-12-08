"""
simulate_and_plot.py — minimal example: simulates the reactor once and plots C, T, Tc and Qc over time.

Use:  run(fault)   or   python -m cstr_simulation.simulate_and_plot [fault]   or   cstr-soft-sensors example [fault]
      fault = none (default) | fouling | catalyst_decay | both
Without noise and without input disturbances, the curves show only the effect of the fault (comparable to Simulink
with the "Steady-state" switches on, the process noise switches v1–v3 off and the corresponding fault switch on).
The figure is saved to figures/example_<fault>.png.
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import cstr
from .cstr_parameters import PLANT, FAULT_ONSET
from orchestrator.paths import FIG

FAULTS = ("none", "fouling", "catalyst_decay", "both")
_PANELS = [("C_v", "C (mol/L)"), ("T_v", "T (K)"), ("Tc_v", "Tc (K)"), ("Qc_v", "Qc (L/min)")]


def run(fault: str = "none") -> str:
    """Simulates one noise-free data set with the chosen fault and saves the figure.

    Args:
        fault: one of FAULTS.

    Returns:
        Path of the saved figure.

    Raises:
        ValueError: if fault is not one of FAULTS.
    """
    if fault not in FAULTS:
        raise ValueError(f"fault must be one of {FAULTS}")
    simulation = cstr.simulate(seed=1, n=1, fouling=fault in ("fouling", "both"),
                               catalyst_decay=fault in ("catalyst_decay", "both"),
                               process_noise=False, measurement_noise=False, disturb=False)
    fig, axs = plt.subplots(4, 1, figsize=(7, 8), sharex=True)
    for ax, (variable, label) in zip(axs, _PANELS):
        ax.plot(simulation["t"], simulation[variable][0]); ax.set_ylabel(label); ax.grid(alpha=0.3)
        if fault != "none":
            ax.axvline(FAULT_ONSET, ls="--", color="gray")
    axs[3].axhline(PLANT.Qc_max, ls=":", color="gray"); axs[-1].set_xlabel("time (min)")
    fig.suptitle(f"CSTR of Pilario and Cao (2018) — fault: {fault}")
    path = os.path.join(FIG, f"example_{fault}.png")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run(sys.argv[1] if len(sys.argv) > 1 else "none")
