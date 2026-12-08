"""
cli.py — command line of the study (Typer), installed as `cstr-soft-sensors` by `pip install -e .`
Without installing:  python -m orchestrator.cli ...  (from the folder code/).

    cstr-soft-sensors run-all                   every step, in order (asks before replacing an existing output folder)
    cstr-soft-sensors run-all --resume          keep the output folder and continue where it stopped
    cstr-soft-sensors --workers 6 run-all       6 networks trained at the same time
    cstr-soft-sensors run-all --stop stability  only the CPU steps 1–3
    cstr-soft-sensors run final_training        one or more steps (name or number); --redo runs a finished step again
    cstr-soft-sensors status                    finished and pending steps
    cstr-soft-sensors steps                     list of the steps
    cstr-soft-sensors example fouling           one simulation of the reactor, with a figure
    cstr-soft-sensors --quick-test run-all      tiny version of the study, only to test the code

Outputs go to the folder results_cstr_soft_sensors, next to the project folder (see paths.py).
The global options are turned into environment variables before any module of the study is imported, because
orchestrator/paths.py reads them at import time.
"""
from __future__ import annotations

import os
from typing import List, Optional

import typer

app = typer.Typer(help="Physics-constrained soft sensors for a CSTR — runs the complete study.",
                  no_args_is_help=True, add_completion=False)


@app.callback()
def main(quick_test: bool = typer.Option(False, "--quick-test", help="Tiny version of the study, only to test the code."),
         output: Optional[str] = typer.Option(None, help="Output folder (default: results_cstr_soft_sensors next to the project folder)."),
         workers: Optional[int] = typer.Option(None, help="Processes running tasks (networks) in parallel (default: CPU cores - 1, at most 8 with a GPU).")) -> None:
    """Global options, applied before any module of the study is imported."""
    if quick_test:
        os.environ["QUICK_TEST"] = "1"
    if output:
        os.environ["CSTR_OUTPUT"] = os.path.abspath(output)
    if workers:
        os.environ["CSTR_WORKERS"] = str(workers)


def _on_existing(replace: bool, resume: bool) -> str:
    """Translates the --replace / --resume flags into pipeline.prepare_output's on_existing."""
    if replace and resume:
        raise typer.BadParameter("use either --replace or --resume")
    return "replace" if replace else "resume" if resume else "ask"


REPLACE = typer.Option(False, "--replace", help="Replace an existing output folder without asking.")
RESUME = typer.Option(False, "--resume", help="Keep an existing output folder and continue where it stopped.")


@app.command("run-all")
def run_all(redo: bool = typer.Option(False, help="Also run the finished steps again."),
            start: Optional[str] = typer.Option(None, help="First step (name or number)."),
            stop: Optional[str] = typer.Option(None, help="Last step (name or number)."),
            processes: Optional[int] = typer.Option(None, help="Parallel processes for the data generation (default: all cores)."),
            replace: bool = REPLACE, resume: bool = RESUME):
    """Runs the steps in order; with --resume, finished steps are skipped."""
    from . import pipeline
    pipeline.run_all(redo=redo, start=start, stop=stop, on_existing=_on_existing(replace, resume), n_processes=processes)


@app.command("run")
def run(steps: List[str] = typer.Argument(..., help="One or more steps (name or number)."),
        redo: bool = typer.Option(False, help="Run even if the step is already finished."),
        processes: Optional[int] = typer.Option(None, help="Parallel processes for the data generation."),
        replace: bool = REPLACE, resume: bool = RESUME):
    """Runs specific steps."""
    from . import pipeline
    pipeline.run_all(redo=redo, steps=steps, on_existing=_on_existing(replace, resume), n_processes=processes)


@app.command()
def status():
    """Shows which steps are finished and which are pending."""
    from . import paths, pipeline
    rows = pipeline.status()
    name_width = max(len(row["name"]) for row in rows)
    typer.echo(f"output folder: {paths.OUTPUT}" + ("  (QUICK TEST)" if paths.QUICK else ""))
    for row in rows:
        typer.echo(f"{row['step']:>2}  {row['name']:<{name_width}}  {row['hardware']}  {row['state']:<7}  {row['description']}")


@app.command("steps")
def list_steps():
    """Lists the steps, their modules and the recommended hardware."""
    from . import pipeline
    for s in pipeline.STEPS:
        typer.echo(f"{s.number:>2}  {s.name:<22} {s.hardware}  {s.module:<42} {s.description}")


@app.command()
def example(fault: str = typer.Argument("none", help="none | fouling | catalyst_decay | both")):
    """Simulates the reactor once, without noise, and saves the figure to figures/example_<fault>.png."""
    from cstr_simulation import simulate_and_plot
    from .paths import ensure_dirs
    ensure_dirs()
    typer.echo(simulate_and_plot.run(fault))


if __name__ == "__main__":
    app()
