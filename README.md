# Physics-constrained soft sensors for a CSTR subject to fouling and catalyst deactivation

Code of the study "Physics-constrained soft sensors for a CSTR subject to fouling and catalyst deactivation".
The reactor is the closed-loop CSTR of Pilario and Cao (2018), re-implemented in Python.

All the logic is in the Python packages in `code/`. The notebook and the command line only import those functions and
call them in order.

> **Output folder.** This folder contains only the code needed to run the study. Running the project creates a folder
> named `results_cstr_soft_sensors` **next to** this folder (at the same level as `cstr_soft_sensors`), on your own
> computer or in your own Google Drive, and writes there everything the run produces: simulated data, tables, figures,
> network weights and progress files. If `results_cstr_soft_sensors` already exists, the program asks before replacing
> it; you can also keep it and resume an interrupted run.

## Structure

```
cstr_soft_sensors/
├── code/
│   ├── cstr_simulation/          # reactor simulation
│   │   ├── cstr_parameters.py    #   plant, noise, disturbance and fault parameters
│   │   ├── cstr.py               #   simulator (RK4 with stiffness-limited step, vectorised)
│   │   ├── verify_simulator.py   #   step 1 — simulator verification
│   │   ├── generate_datasets.py  #   step 2 — every simulated data set (fixed seeds)
│   │   ├── stability_analysis.py #   step 3 — closed-loop stability under catalyst deactivation
│   │   └── simulate_and_plot.py  #   minimal example: one simulation and one figure
│   ├── soft_sensors/             # soft sensor models and analyses
│   │   ├── soft_sensor_config.py #   study assumptions (inputs, search, maintenance, sensitivity)
│   │   ├── data_preparation.py   #   sparse labels, input windows, physical bound, exact mass-balance discretisation
│   │   ├── estimators.py         #   MB, PLS and networks M1–M4
│   │   ├── metrics.py            #   metrics and utilities
│   │   ├── progress.py           #   task-level resumption
│   │   └── hyperparameter_search.py, final_training_evaluation.py,
│   │       lifecycle_daily_analyses.py, sensitivity_analyses.py, s5_catalyst_decay.py,
│   │       statistics_figures.py #   steps 4–9 (each module has a run() function)
│   ├── orchestrator/             # orchestration
│   │   ├── paths.py              #   data and results folders
│   │   ├── pipeline.py           #   order of the steps, status, resumption: run_all(), run_step(), status()
│   │   └── cli.py                #   command line cstr-soft-sensors (Typer)
│   └── run_all.py                # shortcut: python code/run_all.py (no installation)
├── notebooks/
│   └── run_all.ipynb             # orchestrating notebook (Google Colab or local)
├── pyproject.toml                # dependencies and the cstr-soft-sensors command
├── .gitignore
└── README.md

results_cstr_soft_sensors/        # created by the first run, next to cstr_soft_sensors/
├── data/                         # simulated data sets (data_*.npz), reproducible from the seeds
├── tables/  figures/             # results of the study
├── cache/                        # intermediate arrays and network weights
└── progress/                     # finished tasks and steps (resumption)
```

## Code guide (for new developers)

**Execution flow, end to end.** Every way of running the study goes through the same function:

```
notebooks/run_all.ipynb ─┐
code/run_all.py ─────────┼─► orchestrator.pipeline.run_all()
cstr-soft-sensors CLI ───┘        │  prepare_output()   asks/decides what to do with results_cstr_soft_sensors
                                  │  for each Step in STEPS (pipeline.py):
                                  │     run_step() ─► importlib.import_module(step.module).run()
                                  │                   └─ soft_sensors.progress.run_tasks(): one saved file per task
                                  └─ marker progress/steps/NN_<name>.json when a step finishes
```

- `orchestrator/pipeline.py` — the table `STEPS` is the single place that lists the steps, their modules, the
  recommended hardware and the output files that mark them as finished. Start reading here.
- Each step module exposes `run()`; inside it, small private functions (`_name`) do one thing each, in the order
  they are called. Public functions keep their original names and signatures.
- `cstr_simulation/cstr.py::simulate()` produces every data set; `generate_datasets.py` decides which data sets exist
  (seeds, sizes) and caches them in `data/`.
- `soft_sensors/estimators.py` holds the six estimators; a trained network is a "model dictionary"
  (`net`, `std`, `kind`, `hp`, …) described in the module docstring.
- `soft_sensors/metrics.py::compute_metrics()` defines every metric column of the result tables.

**Conventions.**
- A "data dictionary" maps variable names to arrays shaped `(n_sets, n_instants)`; `t` is the time axis (min).
  Variables ending in `_v` are true (noise-free) values, used only for evaluation.
- Units: L, min, mol, K, cal (as in Pilario and Cao, 2018). Figures show concentrations in mmol/L.
- `[PAPER]`, `[SIMULINK]` and `[ASSUMPTION]` tags in comments give the origin of every parameter.
- The order of random draws (`draw_random_signals`) and the floating-point order of the formulas are part of the reproducibility of the results: do not reorder them.
- Imports are explicit: each name is imported from the module that defines it (no `import *`).

**Observability.** The code writes no log files. Long steps print one progress line per finished task (tasks done,
elapsed time, estimated time left). Progress is also kept in files: every finished task is
saved in `progress/<step>/` and every finished step writes a marker in `progress/steps/` with its duration and end
time. `cstr-soft-sensors status` (or `pipeline.status()`, which returns the rows) shows which steps are finished.

## Installation

Python ≥ 3.10. In the folder `cstr_soft_sensors`:

```bash
pip install -e .
```

This installs the dependencies (numpy, scipy, pandas, matplotlib, scikit-learn, torch, typer) and the command
`cstr-soft-sensors`. In editable mode (`-e`) the code used is the code of this folder (pip may add a
`code/*.egg-info` folder, ignored by `.gitignore`).

## Option 1 — notebook (`notebooks/run_all.ipynb`)

Open the notebook in Google Colab or in Jupyter/VS Code and run the cells in order. The notebook installs the
dependencies (in Colab it also mounts Google Drive and finds the folder), shows the status of the steps and runs phase 1
(`pipe.run_all(stop="stability")`) and phase 2 (`pipe.run_all(on_existing="resume")`), both in a GPU runtime. In Colab it
asks for the path of the project folder in Google Drive (Enter searches the whole Drive), copies the code to the local disk, writes results locally and backs them up to Drive every 10 minutes. Tasks run in
parallel worker processes (environment variable `CSTR_WORKERS`; default: CPU cores − 1, at most 8 with a GPU). Its core is:

```python
from orchestrator import pipeline as pipe
pipe.status()                               # finished and pending steps
pipe.run_all()                              # asks before replacing an existing output folder
pipe.run_all(on_existing="resume")          # keep the output folder and continue where it stopped
pipe.run_step("final_training")             # one step (name or number)
pipe.run_step("final_training", redo=True)  # run a finished step again
```

**Resuming after a disconnection (Colab).** Reconnect, use *Runtime → Run all* and, when asked about the existing
output folder, answer `n` (keep it and resume). Nothing that is already finished is recomputed:

- a step is finished when its marker `progress/steps/NN_<name>.json` exists, or when all its output files exist;
  finished steps are skipped;
- inside a step, every finished task (e.g. one replicate) is saved in `progress/<step>/<task>.pkl` and read back
  instead of recomputed;
- each simulated data set is written once to `data/`, atomically.

## Option 2 — command line (Typer)

```bash
cstr-soft-sensors run-all                   # every step, in order (asks before replacing the output folder)
cstr-soft-sensors run-all --resume          # keep the output folder and continue where it stopped
cstr-soft-sensors --workers 6 run-all       # 6 networks trained at the same time (default: cores - 1, at most 8 with a GPU)
cstr-soft-sensors run-all --replace         # replace the output folder without asking
                                            # (required after editing the simulator, cstr.py: data/ files
                                            #  are reused when seed and parameters match)
cstr-soft-sensors run-all --stop stability  # only steps 1–3 (CPU)
cstr-soft-sensors run-all --start hyperparameter_search
cstr-soft-sensors run final_training s5     # specific steps (name or number)
cstr-soft-sensors run 5 --redo              # run a finished step again
cstr-soft-sensors status                    # status of each step
cstr-soft-sensors steps                     # list of the steps, modules and recommended hardware
cstr-soft-sensors example fouling           # one reactor simulation (none | fouling | catalyst_decay | both)
cstr-soft-sensors --quick-test run-all      # tiny version of the study, in results_cstr_soft_sensors_quick_test/
cstr-soft-sensors --output D:/other run-all # another output folder
```

Without installing the command: `python -m orchestrator.cli run-all` (inside `code/`) or `python code/run_all.py`.
After an interruption, run the command again with `--resume`; resumption works as in the notebook.

## Steps

| # | Name | Module (`run()`) | What it does | Hardware | Main outputs |
|---|---|---|---|---|---|
| 1 | `verify_simulator` | `cstr_simulation.verify_simulator` | Compares the steady state with the Simulink model, RK4 with Radau (SciPy) and the valve saturation under fouling with the analytical instant; computes the time scales | CPU | `tables/01_simulator_verification.json` |
| 2 | `generate_data` | `cstr_simulation.generate_datasets` | 30 histories of 180 days, 90 deployment periods of 60 days and 250 test data sets per scenario (S1–S5) | CPU (parallel) | `data/data_*.npz` |
| 3 | `stability` | `cstr_simulation.stability_analysis` | Closed-loop eigenvalues as a function of catalyst activity, critical activity a\* and time t\* of the loss of stability | CPU | `tables/08_stability_*`, `figures/F12` |
| 4 | `hyperparameter_search` | `soft_sensors.hyperparameter_search` | Search in stages on 30 replicates (window → architecture by the one-standard-error rule → learning rate × L2 → verification on M2–M4 → λ of M3 and M4); PLS grid; networks trained in parallel | GPU | `tables/02_*`, `figures/F_search_architecture.png` |
| 5 | `final_training` | `soft_sensors.final_training_evaluation` | Training in 30 replicates and evaluation of MB, PLS and M1–M4 (and the references Constant, Lab 4 h, Lab 24 h) in S1–S4 | GPU | `tables/03_*`, `cache/03_*`, `cache/networks/` |
| 6 | `lifecycle` | `soft_sensors.lifecycle_daily_analyses` | 60 days with one analysis per day and slow catalyst deactivation; strategies none / bias / retraining triggered by an indicator | GPU | `tables/05_*`, `cache/05_*` |
| 7 | `sensitivity` | `soft_sensors.sensitivity_analyses` | (A) history length; (C) λ × residual form on the nominal plant; (D) without the Ci measurement; (E) MB variants and residual test | GPU | `tables/06*` |
| 8 | `s5` | `soft_sensors.s5_catalyst_decay` | S5: catalyst deactivation within a 20-h data set, evaluated up to 550 min and paired with S5-ref | GPU | `tables/08_s5_*`, `figures/F13` |
| 9 | `statistics_figures` | `soft_sensors.statistics_figures` | Paired Wilcoxon tests with Holm correction (scenarios and 2×2 ablation) and figures F0–F11 | CPU | `tables/07_*`, `figures/F0–F11` |

## Simulated problem

- Before the soft sensor, the concentration C was analysed in the laboratory **every 4 h**; at time zero there is a
  **6-month history** (180 days) of these analyses and of the continuous measurements (one per minute: Ci, Ti, Tci, T,
  Tc, Qc; C is never a model input).
- The soft sensor is trained on this history (oldest 150 days for training, most recent 30 for validation).
- After deployment, C is analysed **once a day**; these analyses are used for bias correction and to decide when to
  retrain.
- Estimators: MB (mass balance with nominal parameters), PLS, M1 (unconstrained MLP), M2 (MLP with hard bound
  0 < C < Ci), M3 (MLP with a physics penalty, the residual of the exact mass-balance discretisation) and M4 (both).
- Test scenarios: S1 normal operation; S2± feed mean Ci shifted by ±15 %; S3 plant k0 different from nominal (nominal
  training); S4 fouling; S5 catalyst deactivation.

## Folders and environment variables

Folders are defined in `code/orchestrator/paths.py`. Optional environment variables: `CSTR_OUTPUT` (another output
folder) and `QUICK_TEST=1` (the global options `--output` and `--quick-test` set them).

## Reproducibility

All data depend only on the seeds in `code/cstr_simulation/generate_datasets.py`. To recompute a step from scratch,
delete its folder in `progress/` and its marker in `progress/steps/` (inside the output folder), then run it with
`--redo --resume`.

**Across machines.** The study was run twice with the same code and seeds, on Google Colab and on RunPod (hardware
below). Everything that does not depend on network training was identical (MB, reference estimators, stability), and
so were the search choices (window 3, 2 layers × 4 neurons, learning rate 10⁻², L2 10⁻⁶, PLS with 12 components,
λ = 0.0316 for M3). The only different choice was λ for M4 (0.1 on Colab, 0.0316 on RunPod), a tie within one standard
error (validation RMSE 1.159 × 1.157 mmol/L, standard error 0.015 mmol/L). Median RMSE of M1–M3 per scenario agreed
within about 0.1 mmol/L (0.003 mmol/L in S1); M4 differed more because of its λ. The conclusions are the same.

These differences are expected: the PyTorch documentation states that completely reproducible results are not
guaranteed across PyTorch releases, individual commits or platforms, nor between CPU and GPU executions, even with
identical seeds (PYTORCH, 2025). Floating-point sums on a GPU may be done in different orders, and thousands of
training epochs amplify the rounding differences.

## Run time and cost

| Step | Google Colab | RunPod |
|---|---|---|
| 1 `verify_simulator` | 4.9 min | 3.4 min |
| 2 `generate_data` | 14.0 min | 4.2 min |
| 3 `stability` | 13.1 min | 9.5 min |
| 4 `hyperparameter_search` | 98.2 min | 61.3 min |
| 5 `final_training` | 3.9 min | 3.4 min |
| 6 `lifecycle` | 13.4 min | 9.9 min |
| 7 `sensitivity` | 3.4 min | 2.7 min |
| 8 `s5` | 0.3 min | 0.2 min |
| 9 `statistics_figures` | 0.1 min | 0.1 min |
| **Total** | **151.3 min (2 h 31)** | **94.7 min (1 h 35)** |
| **Cost** | 8.16 compute units ≈ US$ 0.82 (list price US$ 9.99 per 100 units) | ≈ US$ 1.15 (1.58 h × US$ 0.73/h) |

| | Google Colab | RunPod |
|---|---|---|
| GPU | NVIDIA L4, 22.5 GB (driver 580.82.07, CUDA 13.0) | NVIDIA RTX PRO 4500 Blackwell, 32 GB |
| CPU and memory | 12 vCPUs, 53 GB RAM | 32 vCPUs (AMD EPYC 7B13), 62 GB RAM |
| Software | Python 3.13.16, PyTorch 2.14.1+cu130 (Colab default environment, December 2026) | Image runpod/pytorch (Ubuntu 24.04, Python 3.12, PyTorch 2.8.0, CUDA 12.8.1); SciPy 1.18.1, pandas 3.1.2, scikit-learn 1.9.1, Matplotlib 3.11.2, Typer 0.29.3 |
| Worker processes | 8 (default) | 20 (`--workers 20`; `--processes 24` for data generation) |

## References

ARGYLE, M. D.; BARTHOLOMEW, C. H. Heterogeneous catalyst deactivation and regeneration: a review. **Catalysts**, Basel, v. 5, n. 1, p. 145-269, 2015.

PILARIO, K. E. S.; CAO, Y. Canonical variate dissimilarity analysis for process incipient fault detection. **IEEE Transactions on Industrial Informatics**, v. 14, n. 12, p. 5308-5315, 2018.

PILARIO, K. E. S. **Feedback-controlled CSTR process for fault simulation**, version 1.1.0. MATLAB Central File Exchange, n. 66189, 2018.

PYTORCH. **Reproducibility**. PyTorch documentation, 2025. Available at: https://pytorch.org/docs/stable/notes/randomness.html.

RAISSI, M.; PERDIKARIS, P.; KARNIADAKIS, G. E. Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. **Journal of Computational Physics**, v. 378, p. 686-707, 2019.
