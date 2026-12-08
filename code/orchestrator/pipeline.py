"""
pipeline.py — the steps of the study, in order, with resumption at two levels.

All outputs go to the folder results_cstr_soft_sensors, next to the project folder (see paths.py). Before the first
step runs, an existing output folder is either replaced or kept, after asking the user (on_existing="ask"), or as
chosen with on_existing="replace" / "resume".

    step level   a step is finished when its marker progress/steps/<NN>_<name>.json exists or when all its output
                 files (for step 2, every data set in data/) exist; with "resume", finished steps are skipped.
    task level   inside a step, every finished task (e.g. one replicate) is saved in progress/<step>/
                 (soft_sensors/progress.py) and generated data sets are saved in data/; an interrupted step
                 continues where it stopped when it is run again.

    from orchestrator import pipeline as pipe
    pipe.status()                          # table of the steps
    pipe.run_all()                         # asks whether to replace or resume an existing output folder
    pipe.run_all(on_existing="resume")     # resume after an interruption, without asking
    pipe.run_all(stop="stability")         # only up to a step (e.g. the CPU steps)
    pipe.run_step("final_training")        # one step (name or number); redo=True runs a finished step again

The modules of the steps are imported only when the step runs.
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field

from . import paths


@dataclass(frozen=True)
class Step:
    number: int
    name: str
    module: str                          # module with a run() function
    description: str
    hardware: str                        # recommended hardware: "CPU" or "GPU"
    outputs: tuple = field(default=())   # files (relative to the output folder) whose existence marks the step as finished
    kwargs: tuple = field(default=())    # options of run_all passed on to run()
    check: str = ""                      # optional "module:function" returning True when the step is finished


STEPS = (
    Step(1, "verify_simulator", "cstr_simulation.verify_simulator",
         "simulator verification (steady state, RK4 vs. Radau, fouling)", "CPU",
         ("tables/01_simulator_verification.json",)),
    Step(2, "generate_data", "cstr_simulation.generate_datasets",
         "generation of every simulated data set (histories, tests S1–S5, deployment)", "CPU",
         (), ("n_processes",), "cstr_simulation.generate_datasets:all_present"),
    Step(3, "stability", "cstr_simulation.stability_analysis",
         "closed-loop stability under catalyst deactivation", "CPU",
         ("tables/08_stability_summary.json", "figures/F12_stability_deactivation.png")),
    Step(4, "hyperparameter_search", "soft_sensors.hyperparameter_search",
         "hyperparameter search (base configuration shared by M1–M4; λ of M3 and M4)", "GPU",
         ("tables/02_selected_hyperparameters.json", "tables/02_search_runs.csv")),
    Step(5, "final_training", "soft_sensors.final_training_evaluation",
         "final training (30 replicates) and evaluation in S1–S4", "GPU",
         ("tables/03_scenario_summary.csv", "cache/03_rmse_per_set.npz", "cache/03_s4_rmse_over_time.npz")),
    Step(6, "lifecycle", "soft_sensors.lifecycle_daily_analyses",
         "operation with one analysis per day and slow deactivation (none / bias / retraining)", "GPU",
         ("tables/05_lifecycle_summary.csv", "cache/05_lifecycle_curves.npz")),
    Step(7, "sensitivity", "soft_sensors.sensitivity_analyses",
         "sensitivity analyses (history length, λ, without Ci, MB variants)", "GPU",
         ("tables/06_sensitivity_per_replicate.csv", "tables/06E_model_based_sensor_variants.csv")),
    Step(8, "s5", "soft_sensors.s5_catalyst_decay",
         "S5: catalyst deactivation within a 20-h data set", "GPU",
         ("tables/08_s5_summary.csv", "figures/F13_s5_deactivation.png")),
    Step(9, "statistics_figures", "soft_sensors.statistics_figures",
         "Wilcoxon tests (Holm correction) and figures", "CPU",
         ("tables/07_wilcoxon_pairs.csv", "tables/07_ablation_wilcoxon.csv", "figures/F10_example_time_series.png")),
)
_MARKERS = os.path.join(paths.PROGRESS, "steps")
_prepared = False


def prepare_output(on_existing: str = "ask") -> None:
    """Creates the output folder. If it already has content: on_existing="ask" asks the user whether to replace it
    (its contents are deleted) or keep it and resume; "replace" and "resume" decide without asking."""
    global _prepared
    if _prepared:
        return
    if os.path.isdir(paths.OUTPUT) and os.listdir(paths.OUTPUT):
        choice = on_existing
        if choice == "ask":
            try:
                answer = input(f"The output folder already exists: {paths.OUTPUT}\n"
                               "Replace it (all its contents will be deleted)? "
                               "[y] replace / [n] keep it and resume / [a] abort: ").strip().lower()
            except EOFError:
                raise SystemExit("No answer possible here: run again with --replace or --resume "
                                 "(on_existing='replace' or 'resume').")
            choice = {"y": "replace", "yes": "replace", "n": "resume", "no": "resume"}.get(answer, "abort")
        if choice == "abort":
            raise SystemExit("Aborted: the output folder was not changed.")
        if choice == "replace":
            shutil.rmtree(paths.OUTPUT)
        elif choice != "resume":
            raise ValueError("on_existing must be 'ask', 'replace' or 'resume'")
    paths.ensure_dirs()
    _prepared = True


def get_step(step: int | str) -> Step:
    """Finds a step by number (int or str) or by name."""
    for s in STEPS:
        if str(step) in (str(s.number), s.name):
            return s
    raise KeyError(f"unknown step: {step!r}. Steps: " + ", ".join(f"{s.number}={s.name}" for s in STEPS))


def _marker(s: Step) -> str:
    return os.path.join(_MARKERS, f"{s.number:02d}_{s.name}.json")


def is_done(step: int | str) -> bool:
    """True when the step's marker exists, or its completion check / output files say it is finished."""
    s = get_step(step)
    if os.path.exists(_marker(s)):
        return True
    if s.check:
        mod, fn = s.check.split(":")
        return bool(getattr(importlib.import_module(mod), fn)())
    return bool(s.outputs) and all(os.path.exists(os.path.join(paths.RESULTS, f)) for f in s.outputs)


def status(show: bool = True) -> list[dict]:
    """Returns one row per step: number, name, hardware, state ("done" / "pending"), duration and end time when
    known, and description. Nothing is printed: the CLI and the notebook display the rows.
    `show` is kept only so that existing calls keep working; it has no effect."""
    rows = []
    for s in STEPS:
        info = {}
        if os.path.exists(_marker(s)):
            with open(_marker(s), encoding="utf-8") as f:
                info = json.load(f)
        rows.append(dict(step=s.number, name=s.name, hardware=s.hardware, state="done" if is_done(s.name) else "pending",
                         duration_min=info.get("duration_min", ""), finished_at=info.get("finished_at", ""),
                         description=s.description))
    return rows


def run_step(step: int | str, redo: bool = False, on_existing: str = "ask", **options) -> bool:
    """Runs one step. A finished step is skipped unless redo=True (its task files in progress/ are kept: delete them
    to recompute the step from scratch). Returns True if the step ran, False if it was skipped.

    The step's module is imported here and its run() is called with the options it accepts (Step.kwargs); a marker
    with the duration is written when it finishes, so an interrupted step is never marked as finished.
    """
    prepare_output(on_existing)
    s = get_step(step)
    if is_done(s.name) and not redo:
        return False
    if os.path.exists(_marker(s)):
        os.remove(_marker(s))
    t0 = time.time()
    module = importlib.import_module(s.module)
    module.run(**{k: v for k, v in options.items() if k in s.kwargs and v is not None})
    minutes = (time.time() - t0) / 60
    os.makedirs(_MARKERS, exist_ok=True)
    with open(_marker(s), "w", encoding="utf-8") as f:
        json.dump(dict(step=s.number, name=s.name, duration_min=round(minutes, 1),
                       finished_at=time.strftime("%Y-%m-%d %H:%M:%S"), quick_test=paths.QUICK), f, indent=2)
    return True


def run_all(redo: bool = False, start: int | str | None = None, stop: int | str | None = None,
            steps: list | None = None, on_existing: str = "ask", **options) -> None:
    """Runs the steps in order, skipping the finished ones (all of them again if redo=True).
    start / stop: first / last step (name or number); steps: explicit list (overrides start/stop).
    on_existing: what to do with an existing output folder ("ask", "replace" or "resume").
    options: n_processes (step 2)."""
    prepare_output(on_existing)
    if steps is not None:
        chosen = [get_step(e) for e in steps]
    else:
        a = get_step(start).number if start is not None else 1
        b = get_step(stop).number if stop is not None else len(STEPS)
        chosen = [s for s in STEPS if a <= s.number <= b]
    for s in sorted(chosen, key=lambda s: s.number):
        run_step(s.name, redo=redo, **options)


def run_quick_test() -> None:
    """Runs the tiny version of the study (QUICK_TEST) in a separate Python process, in its own output folder
    (results_cstr_soft_sensors_quick_test, replaced at every run). Its numbers only show that the environment works."""
    import subprocess, sys
    code = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, QUICK_TEST="1", PYTHONPATH=code + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop("CSTR_OUTPUT", None)
    completed = subprocess.run([sys.executable, "-m", "orchestrator.cli", "run-all", "--replace"], env=env,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode:
        raise RuntimeError(f"the quick test failed (exit code {completed.returncode}):\n{completed.stderr}")
