"""
cstr.py — closed-loop CSTR of Pilario and Cao (2018), re-implemented in Python.

It is the Python counterpart of the Simulink diagram cstr_feedback.slx: it numerically integrates the 3 ODEs of the
mass and energy balances plus the ODE of the PI controller integrator, with the same input disturbances, process and
measurement noise, and faults as the diagram.

Equations (the same as the Fcn blocks of cstr_feedback.mdl):
    dC/dt  = Q/V (Ci - C) - a k C                                        + v1
    dT/dt  = Q/V (Ti - T) - a dHr k C/(rho Cp) - b UA/(rho Cp V) (T - Tc) + v2
    dTc/dt = Qc/Vc (Tci - Tc) + b UA/(rho Cp Vc) (T - Tc)                  + v3
    k = k0 exp(-E/(R T))
    Qc = sat( Kc e + I ),   e = T - Tsp,   dI/dt = (Kc/tauI) e     (PI without anti-windup, as in Simulink)

Several data sets are simulated at once (NumPy vectorisation): each state variable is a vector with one element per
data set. Integration uses the 4th-order Runge–Kutta method; the step is at most 1/SUBSTEPS min and is reduced
automatically when the system becomes stiff (reactor ignition).

Main entry point: simulate(). The other functions are its building blocks and are also used by the verification and
stability modules.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .cstr_parameters import (PLANT, SAMPLING_INTERVAL, T_END, DISTURBANCE_PERIOD, DISTURBANCE_VAR, PROCESS_NOISE_COV,
                              MEASUREMENT_NOISE_VAR, FOULING_RATE, CATALYST_DECAY_RATE, FAULT_ONSET, SUBSTEPS,
                              STABILITY_FACTOR, Plant)

# Variables recorded at every sampling instant (one column per data set).
_RECORDED_VARIABLES = ["C", "T", "Tc", "Qc", "Ci", "Ti", "Tci", "b", "a"]
# Order of the measurement-noise channels in the Simulink Mux6 block: the random draws follow this order.
_MEASUREMENT_NOISE_ORDER = ["Ci", "Ti", "C", "T", "Qc", "Tci", "Tc"]
# Variables returned both as noisy measurements (name) and as true values (name + "_v").
_OUTPUT_VARIABLES = ["C", "T", "Tc", "Qc", "Ci", "Ti", "Tci"]


def k_arrhenius(T: np.ndarray | float, k0: float = PLANT.k0, E_R: float = PLANT.E_R) -> np.ndarray | float:
    """Reaction rate constant k = k0 exp(-E/(R T)) in 1/min, for a temperature T in K."""
    return k0 * np.exp(-E_R / T)


def derivatives(x: np.ndarray, u: dict[str, Any], p: Plant = PLANT) -> tuple[np.ndarray, np.ndarray]:
    """Right-hand side of the closed-loop model.

    Args:
        x: state (C, T, Tc, I); each entry is a scalar or a vector with one value per data set.
        u: inputs and fault factors: Ci, Ti, Tci (feed and coolant inlet), v1, v2, v3 (process noise),
           a (catalyst activity), b (heat-transfer factor) and k0 (pre-exponential factor of the plant).
        p: plant parameters.

    Returns:
        (dx/dt as an array shaped like x, coolant flow rate Qc given by the saturated PI controller).
    """
    concentration, temperature, jacket_temperature, integrator = x
    control_error = temperature - p.Tsp
    coolant_flow = np.clip(p.Kc * control_error + integrator, p.Qc_min, p.Qc_max)
    rate_constant = u["k0"] * np.exp(-p.E_R / temperature)
    reaction_rate = u["a"] * rate_constant * concentration
    d_concentration = p.Q / p.V * (u["Ci"] - concentration) - reaction_rate + u["v1"]
    d_temperature = (p.Q / p.V * (u["Ti"] - temperature) - p.dHr / (p.rho * p.Cp) * reaction_rate
                     - u["b"] * p.UA / (p.rho * p.Cp * p.V) * (temperature - jacket_temperature) + u["v2"])
    d_jacket_temperature = (coolant_flow / p.Vc * (u["Tci"] - jacket_temperature)
                            + u["b"] * p.UA / (p.rho * p.Cp * p.Vc) * (temperature - jacket_temperature) + u["v3"])
    d_integrator = p.Kc / p.tauI * control_error
    return np.array([d_concentration, d_temperature, d_jacket_temperature, d_integrator]), coolant_flow


def stiffness(x: np.ndarray, u: dict[str, Any], p: Plant = PLANT) -> float:
    """Upper estimate of the largest characteristic rate of the system (1/min), over the worst data set of the batch.

    Sum of: throughput + reaction + thermal feedback of the reaction + heat transfer + jacket throughput.
    In normal operation it is ~110/min; during a reactor ignition it can exceed 10^4/min. The integration step is
    reduced accordingly, otherwise fixed-step RK4 becomes unstable.
    """
    concentration, temperature = x[0], x[1]
    rate_constant = u["k0"] * np.exp(-p.E_R / temperature)
    characteristic_rate = (p.Q / p.V + rate_constant
                           + (-p.dHr) / (p.rho * p.Cp) * rate_constant * np.abs(concentration) * p.E_R / temperature ** 2
                           + p.UA / (p.rho * p.Cp * p.V) + p.Qc_max / p.Vc + p.UA / (p.rho * p.Cp * p.Vc))
    return float(np.max(characteristic_rate))


def fouling_factor(t: float, fouling: bool, delta: float = FOULING_RATE, t0: float = FAULT_ONSET) -> float:
    """Heat-transfer factor b at time t (min).

    1 in normal operation; exp(-delta (t - t0)) after t0 when fouling is simulated (fault 2 of Pilario and Cao;
    Simulink block "HTC decay", saturated to [0, 1]).
    """
    if not fouling:
        return 1.0
    return float(np.clip(np.exp(-delta * (t - t0)), 0.0, 1.0))


def catalyst_activity(t: float, catalyst_decay: bool, delta: float = CATALYST_DECAY_RATE,
                      t0: float = FAULT_ONSET) -> float:
    """Catalyst activity a at time t (min).

    1 in normal operation; exp(-delta (t - t0)) after t0 when catalyst decay is simulated (fault 1 of Pilario and Cao;
    Simulink block "CAT decay", saturated to [0, 1]).
    """
    if not catalyst_decay:
        return 1.0
    return float(np.clip(np.exp(-delta * (t - t0)), 0.0, 1.0))


def draw_random_signals(seed: int, n: int, t_end: float = T_END, ci_mean: float = PLANT.Ci_nom,
                        process_noise: bool = True, disturb: bool = True) -> dict[str, Any]:
    """Draws, for n data sets, the input disturbances, the process noise and the measurement noise.

    Each data set has its own generator (SeedSequence.spawn), so the draws of data set i of a base seed are always the
    same, regardless of how many data sets are simulated together. (The integration step is shared by the batch, so
    the integrated trajectory of a data set may change in the 5th decimal place of C when the batch size changes; the
    data sets of this study are always generated in the same batches.)

    Returns:
        dict with Ci, Ti, Tci (levels held for DISTURBANCE_PERIOD min, shape (n_levels, n)), vproc (process noise,
        (3, nt, n)), vmeas (standard normal measurement noise, (7, nt + 1, n)), nt (number of steps) and n.
    """
    n_steps = int(t_end / SAMPLING_INTERVAL)
    n_levels = n_steps // DISTURBANCE_PERIOD + 1
    generators = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(n)]
    disturbance_draws = np.zeros((3, n_levels, n))
    process_noise_draws = np.zeros((3, n_steps, n))
    measurement_noise_draws = np.zeros((7, n_steps + 1, n))
    # The draw order inside each generator is part of the reproducibility contract: do not reorder these calls.
    for i, generator in enumerate(generators):
        disturbance_draws[:, :, i] = generator.standard_normal((3, n_levels))
        process_noise_draws[:, :, i] = generator.standard_normal((3, n_steps))
        measurement_noise_draws[:, :, i] = generator.standard_normal((7, n_steps + 1))
    disturbance_scale = 1.0 if disturb else 0.0
    feed_concentration = np.maximum(ci_mean + disturbance_scale * np.sqrt(DISTURBANCE_VAR["Ci"]) * disturbance_draws[0],
                                    0.0)  # Simulink block "0 < Ci < Inf"
    feed_temperature = PLANT.Ti_nom + disturbance_scale * np.sqrt(DISTURBANCE_VAR["Ti"]) * disturbance_draws[1]
    coolant_inlet_temperature = PLANT.Tci_nom + disturbance_scale * np.sqrt(DISTURBANCE_VAR["Tci"]) * disturbance_draws[2]
    # Band-limited white noise: standard deviation sqrt(Cov / Ts).
    process_noise_std = np.sqrt(PROCESS_NOISE_COV / SAMPLING_INTERVAL) if process_noise else 0.0
    return dict(Ci=feed_concentration, Ti=feed_temperature, Tci=coolant_inlet_temperature,
                vproc=process_noise_std * process_noise_draws, vmeas=measurement_noise_draws, nt=n_steps, n=n)


def _rk4_step(state: np.ndarray, inputs: dict[str, Any], p: Plant, start_time: float, step: float,
              fouling: bool, catalyst_decay: bool) -> np.ndarray:
    """One classical Runge–Kutta step; the fault factors b and a are evaluated at t, t + h/2 and t + h."""
    inputs["b"] = fouling_factor(start_time, fouling)
    inputs["a"] = catalyst_activity(start_time, catalyst_decay)
    k1, _ = derivatives(state, inputs, p)
    inputs["b"] = fouling_factor(start_time + step / 2, fouling)
    inputs["a"] = catalyst_activity(start_time + step / 2, catalyst_decay)
    k2, _ = derivatives(state + step / 2 * k1, inputs, p)
    k3, _ = derivatives(state + step / 2 * k2, inputs, p)
    inputs["b"] = fouling_factor(start_time + step, fouling)
    inputs["a"] = catalyst_activity(start_time + step, catalyst_decay)
    k4, _ = derivatives(state + step * k3, inputs, p)
    return state + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(seed: int, n: int, fouling: bool = False, catalyst_decay: bool = False, k0_factor: float = 1.0,
             ci_mean: float = PLANT.Ci_nom, t_end: float = T_END, process_noise: bool = True,
             measurement_noise: bool = True, disturb: bool = True, substeps: int = SUBSTEPS,
             p: Plant = PLANT) -> dict[str, np.ndarray]:
    """Simulates n data sets of the closed-loop CSTR.

    Args:
        seed: base seed of the random draws (see draw_random_signals).
        n: number of data sets simulated together.
        fouling: turns on fault 2 of Pilario and Cao (heat-transfer fouling).
        catalyst_decay: turns on fault 1 (catalyst decay); both faults together = fault 3.
        k0_factor: plant k0 / nominal k0 (kinetic mismatch, or a constant catalyst activity).
        ci_mean: mean feed concentration.
        t_end: simulated time (min).
        process_noise, measurement_noise, disturb: switch the random components on or off.
        substeps: maximum number of RK4 steps per sampling interval.
        p: plant parameters.

    Returns:
        dict of arrays shaped (n, nt + 1): measured (noisy) Ci, Ti, Tci, T, Tc, Qc, C — what an operator would see —;
        true (noise-free) values *_v, used only for evaluation; b (heat-transfer factor); a (catalyst activity, only
        when catalyst_decay=True); and t, the time in min (shape (nt + 1,)).
    """
    signals = draw_random_signals(seed, n, t_end, ci_mean, process_noise, disturb)
    n_steps = signals["nt"]
    state = np.array([np.full(n, p.C0), np.full(n, p.T0), np.full(n, p.Tc0), np.full(n, p.Qc0)])
    max_step = SAMPLING_INTERVAL / substeps
    history = {name: np.zeros((n_steps + 1, n)) for name in _RECORDED_VARIABLES}
    inputs: dict[str, Any] = dict(a=1.0, k0=p.k0 * k0_factor)

    def record(sample_index: int, time: float) -> None:
        """Updates the inputs held during the next interval and stores the current state and inputs."""
        level = min(sample_index // DISTURBANCE_PERIOD, signals["Ci"].shape[0] - 1)
        inputs.update(Ci=signals["Ci"][level], Ti=signals["Ti"][level], Tci=signals["Tci"][level],
                      b=fouling_factor(time, fouling), a=catalyst_activity(time, catalyst_decay))
        if sample_index < n_steps:
            inputs.update(v1=signals["vproc"][0, sample_index], v2=signals["vproc"][1, sample_index],
                          v3=signals["vproc"][2, sample_index])
        _, coolant_flow = derivatives(state, inputs, p)
        history["C"][sample_index], history["T"][sample_index] = state[0], state[1]
        history["Tc"][sample_index], history["Qc"][sample_index] = state[2], coolant_flow
        for name in ("Ci", "Ti", "Tci", "b", "a"):
            history[name][sample_index] = inputs[name]

    for sample_index in range(n_steps):
        time = sample_index * SAMPLING_INTERVAL
        record(sample_index, time)
        elapsed = 0.0
        # Integrates one sampling interval with RK4; the step is limited by the local stiffness (see stiffness()).
        while elapsed < SAMPLING_INTERVAL - 1e-12:
            step = min(max_step, STABILITY_FACTOR / stiffness(state, inputs, p), SAMPLING_INTERVAL - elapsed)
            state = _rk4_step(state, inputs, p, time + elapsed, step, fouling, catalyst_decay)
            elapsed += step
    record(n_steps, n_steps * SAMPLING_INTERVAL)

    output = {"t": np.arange(n_steps + 1) * SAMPLING_INTERVAL, "b": history["b"].T}
    if catalyst_decay:  # "a" is stored only when fault 1 is simulated
        output["a"] = history["a"].T
    for name in _OUTPUT_VARIABLES:
        output[name + "_v"] = history[name].T
        noise = (np.sqrt(MEASUREMENT_NOISE_VAR[name]) * signals["vmeas"][_MEASUREMENT_NOISE_ORDER.index(name)].T
                 if measurement_noise else 0.0)
        output[name] = history[name].T + noise
    return output
