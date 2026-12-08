"""
cstr_parameters.py — CSTR and data-generation parameters of Pilario and Cao (2018).

Only values taken from the paper or from the author's Simulink model are stored here:
  [PAPER]    Pilario and Cao (2018), IEEE TII 14(12): Table I, Table II and the text of the CSTR case study
  [SIMULINK] cstr_feedback.mdl / .slx v1.1.0 (Pilario, 2018, MATLAB Central File Exchange 66189)
The only exceptions are the two settings of the numerical integrator (end of file), which do not change the model.
Units: L, min, mol, K, cal — the same as in the paper and in the Simulink model.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Plant:
    """Physical and controller parameters of the CSTR (immutable; use dataclasses.replace to build a variant)."""
    Q: float = 100.0              # L/min            feed flow rate                       [PAPER] Table I
    V: float = 150.0              # L                reactor volume                       [PAPER]
    Vc: float = 10.0              # L                jacket volume                        [PAPER]
    dHr: float = -2.0e5           # cal/mol          heat of reaction                     [PAPER]
    UA: float = 7.0e5             # cal/(min K)      heat transfer coefficient x area     [PAPER]
    k0: float = 7.2e10            # 1/min            pre-exponential factor               [PAPER]
    E_R: float = 1.0e4            # K                activation energy / gas constant     [PAPER]
    rho: float = 1000.0           # g/L              density (rho = rho_c)                [PAPER]
    Cp: float = 1.0               # cal/(g K)        heat capacity (Cp = Cp_c)            [PAPER]
    # PI controller (parallel form of the Simulink PID block: P = 1, I = 5 -> Kc = 1, tau_I = Kc/I = 0.2 min)
    Kc: float = 1.0               #                  controller gain                      [PAPER] + [SIMULINK]
    tauI: float = 0.2             # min              integral time                        [PAPER] + [SIMULINK]
    Qc_min: float = 10.0          # L/min            coolant flow rate saturation limits  [PAPER] + [SIMULINK]
    Qc_max: float = 200.0         # L/min
    Tsp: float = 430.882699002514  # K               reactor temperature set point        [SIMULINK] block "Tsp (430.9 K)"
    # initial conditions = nominal steady state [SIMULINK]
    C0: float = 0.1
    T0: float = 430.882699002514
    Tc0: float = 416.723084574301
    Qc0: float = 148.550238092053  # initial condition of the PID integrator
    # nominal input values u = [Ci, Ti, Tci] [SIMULINK] (Constant blocks "Ci", "Ti", "Tci")
    Ci_nom: float = 1.0           # mol/L
    Ti_nom: float = 350.0         # K
    Tci_nom: float = 350.0        # K


PLANT = Plant()

# ----------------------------------------------------------------------------- data-generation protocol
SAMPLING_INTERVAL = 1.0       # min  [PAPER] sampling interval of all variables
T_END = 1200                  # min  [PAPER] 20 h of operation per data set (StopTime = 1200 in Simulink)
DISTURBANCE_PERIOD = 60       # min  [PAPER] inputs are perturbed around their nominal values every 60 min
# variances of the random input disturbances (Gaussian, held for 60 min) [SIMULINK]
DISTURBANCE_VAR = dict(Ci=0.002, Ti=2.0, Tci=2.0)
# process noise: 3 "Band-Limited White Noise" blocks, Cov = 1e-4, Ts = 1 min -> std = sqrt(Cov/Ts) [SIMULINK]
PROCESS_NOISE_COV = 1.0e-4
# measurement noise variances ("Random Number" blocks, Ts = 1 min) [SIMULINK]
MEASUREMENT_NOISE_VAR = dict(Ci=1e-6, Ti=0.05, C=1e-6, T=0.001, Qc=0.2, Tci=0.05, Tc=0.05)

# ----------------------------------------------------------------------------- multiplicative incipient faults
# both start after 200 min of normal operation and are saturated to [0, 1]   [PAPER] Table II + [SIMULINK]
FAULT_ONSET = 200             # min
FOULING_RATE = 0.001          # 1/min  fault 2, heat transfer fouling: b = exp(-delta (t - 200))  (block "HTC decay")
CATALYST_DECAY_RATE = 0.0005  # 1/min  fault 1, catalyst decay:        a = exp(-delta (t - 200))  (block "CAT decay")

# ----------------------------------------------------------------------------- numerical integrator
# RK4 with step <= 1/SUBSTEPS min and <= STABILITY_FACTOR/local stiffness (checked against Radau in verify_simulator.py)
SUBSTEPS = 100
STABILITY_FACTOR = 1.0
