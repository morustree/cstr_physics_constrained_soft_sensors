"""
verify_simulator.py — pipeline step 1: verification of the simulator (no soft sensor is trained here).

  V1  the nominal steady state of the Python model matches the initial conditions of the Simulink model;
  V2  the RK4 integrator (step limited by stiffness) matches an independent, tightly toleranced integrator (Radau, SciPy);
  V3  the response to fouling agrees with the analytical instant at which the coolant valve saturates;
  V4  process time scales (basis for choosing the discretisation of the mass balance).

Output: tables/01_simulator_verification.json.
Use:  run(out_path=None)   or   python -m cstr_simulation.verify_simulator [out_path]
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

from . import cstr
from .cstr_parameters import PLANT as p, SAMPLING_INTERVAL, FOULING_RATE, FAULT_ONSET, DISTURBANCE_PERIOD
from .generate_datasets import SEED_TEST
from orchestrator.paths import TAB

# Initial state of the Simulink model: (C, T, Tc, integrator state = Qc).
_INITIAL_STATE = np.array([p.C0, p.T0, p.Tc0, p.Qc0])


def _check_steady_state() -> dict[str, Any]:
    """V1: derivatives at the Simulink initial point (should be ~0) and an independently solved steady state."""
    nominal_inputs = dict(a=1.0, b=1.0, k0=p.k0, Ci=p.Ci_nom, Ti=p.Ti_nom, Tci=p.Tci_nom, v1=0, v2=0, v3=0)
    derivatives_at_start, _ = cstr.derivatives(_INITIAL_STATE, nominal_inputs)

    def steady_state_residual(unknowns: np.ndarray) -> list[float]:
        """Balances at T = Tsp (enforced by the integral action); unknowns C, Tc, Qc."""
        concentration, jacket_temperature, coolant_flow = unknowns
        rate_constant = cstr.k_arrhenius(p.Tsp)
        return [p.Q/p.V*(p.Ci_nom-concentration)-rate_constant*concentration,
                p.Q/p.V*(p.Ti_nom-p.Tsp)-p.dHr/(p.rho*p.Cp)*rate_constant*concentration
                - p.UA/(p.rho*p.Cp*p.V)*(p.Tsp-jacket_temperature),
                coolant_flow/p.Vc*(p.Tci_nom-jacket_temperature)+p.UA/(p.rho*p.Cp*p.Vc)*(p.Tsp-jacket_temperature)]

    C_ss, Tc_ss, Qc_ss = fsolve(steady_state_residual, [0.2, 400.0, 100.0], xtol=1e-12)
    return {
        "V1_derivatives_at_Simulink_initial_point": dict(dC=float(derivatives_at_start[0]), dT=float(derivatives_at_start[1]),
                                                         dTc=float(derivatives_at_start[2]), dI=float(derivatives_at_start[3])),
        "V1_steady_state": dict(C=[C_ss, p.C0], Tc=[Tc_ss, p.Tc0], Qc=[Qc_ss, p.Qc0],
                                note="[computed in Python, value in the Simulink file]"),
    }


def radau(seed: int, fouling: bool, n: int = 1) -> np.ndarray:
    """Integrates the last data set (index n-1) of the seed with an implicit Radau method, one minute at a time,
    with the same random draws as cstr.simulate. Returns the state trajectory, shape (nt + 1, 4)."""
    signals = cstr.draw_random_signals(seed, n)
    set_index = n - 1
    state = _INITIAL_STATE.copy()
    trajectory = [state.copy()]
    for minute in range(signals["nt"]):
        level = minute // DISTURBANCE_PERIOD   # inputs are held for DISTURBANCE_PERIOD min

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            inputs = dict(a=1.0, k0=p.k0, Ci=signals["Ci"][level, set_index], Ti=signals["Ti"][level, set_index],
                          Tci=signals["Tci"][level, set_index], v1=signals["vproc"][0, minute, set_index],
                          v2=signals["vproc"][1, minute, set_index], v3=signals["vproc"][2, minute, set_index],
                          b=cstr.fouling_factor(t, fouling))
            return cstr.derivatives(y, inputs)[0]

        solution = solve_ivp(rhs, (minute, minute + 1), state, method="Radau", rtol=1e-10, atol=1e-12)
        state = solution.y[:, -1]
        trajectory.append(state.copy())
    return np.array(trajectory)


def _compare_rk4_with_radau() -> dict[str, Any]:
    """V2: maximum differences between the RK4 simulator and Radau, in normal operation, under fouling and in data
    set 158 of test S1 (which contains a reactor extinction/ignition)."""
    cases = [("normal", 123, False, 1), ("fouling", 123, True, 1),
             ("S1_set_158_with_ignition", SEED_TEST["S1"], False, 159)]
    comparison = {}
    for name, seed, fouling, n in cases:
        reference = radau(seed, fouling, n)
        simulated = cstr.simulate(seed, n, fouling=fouling, measurement_noise=False)
        comparison[name] = dict(
            max_diff_C=float(np.abs(simulated["C_v"][-1] - reference[:, 0]).max()),
            max_diff_T=float(np.abs(simulated["T_v"][-1] - reference[:, 1]).max()),
            max_diff_Tc=float(np.abs(simulated["Tc_v"][-1] - reference[:, 2]).max()),
            T_min_K=float(reference[:, 1].min()), T_max_K=float(reference[:, 1].max()))
    return {"V2_RK4_vs_Radau": comparison}


def _check_fouling_saturation() -> dict[str, Any]:
    """V3: instant at which the coolant valve saturates (Qc = Qc_max) under fouling, analytical vs. simulated
    (no noise, no disturbances)."""
    rate_constant = cstr.k_arrhenius(p.Tsp)
    concentration = p.Ci_nom*(p.Q/p.V)/(p.Q/p.V+rate_constant)
    heat_to_remove = -p.dHr/(p.rho*p.Cp)*rate_constant*concentration + p.Q/p.V*(p.Ti_nom-p.Tsp)   # K/min
    # With Qc = Qc_max and the jacket at steady state:
    #   Qc/Vc (Tc - Tci) = b UA/(rho Cp Vc) (T - Tc)   and   b UA/(rho Cp V) (T - Tc) = heat_to_remove
    jacket_temperature_at_saturation = p.Tci_nom + heat_to_remove*p.V/p.Vc/(p.Qc_max/p.Vc)
    b_at_saturation = heat_to_remove/(p.UA/(p.rho*p.Cp*p.V)*(p.Tsp-jacket_temperature_at_saturation))
    t_saturation_analytical = FAULT_ONSET - np.log(b_at_saturation)/FOULING_RATE
    simulated = cstr.simulate(1, 1, fouling=True, process_noise=False, measurement_noise=False, disturb=False)
    t_saturation_simulated = float(simulated["t"][np.argmax(simulated["Qc_v"][0] >= p.Qc_max - 1e-9)])
    return {"V3_fouling": dict(b_at_saturation=float(b_at_saturation),
                               t_saturation_analytical_min=float(t_saturation_analytical),
                               t_saturation_simulated_min=t_saturation_simulated,
                               T_final_K=float(simulated["T_v"][0, -1]), C_final=float(simulated["C_v"][0, -1]),
                               b_final=float(simulated["b"][0, -1]))}


def _time_scales() -> dict[str, Any]:
    """V4: time constant of C and how an explicit Euler step of one sampling interval would behave."""
    rate_constant = cstr.k_arrhenius(p.Tsp)
    kappa = p.Q/p.V + rate_constant   # decay rate of C at fixed T (1/min)
    return {"V4_time_scales": dict(k_nominal_per_min=float(rate_constant), time_constant_of_C_min=float(1/kappa),
                                   kappa_times_dt=float(kappa*SAMPLING_INTERVAL),
                                   explicit_Euler_amplification_factor=float(abs(1-kappa*SAMPLING_INTERVAL)),
                                   memory_after_1_min=float(np.exp(-kappa*SAMPLING_INTERVAL)))}


def run(out_path: str | None = None) -> dict[str, Any]:
    """Runs V1–V4, writes the report (default: tables/01_simulator_verification.json) and returns it."""
    report: dict[str, Any] = {}
    report.update(_check_steady_state())
    report.update(_compare_rk4_with_radau())
    report.update(_check_fouling_saturation())
    report.update(_time_scales())
    out_path = out_path or os.path.join(TAB, "01_simulator_verification.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
    return report


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run(sys.argv[1] if len(sys.argv) > 1 else None)
