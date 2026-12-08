"""
paths.py — folders read and written by the study.

The project folder (cstr_soft_sensors) holds only the code. Everything produced by a run goes to an output folder
created next to it:

    <parent>/cstr_soft_sensors/            code, notebook, README
    <parent>/results_cstr_soft_sensors/    data/ (simulated data sets), tables/, figures/, cache/, progress/

Optional environment variables (read when this module is first imported; the CLI sets them before importing):
    CSTR_OUTPUT     another output folder
    QUICK_TEST=1    tiny version of the study, written to <parent>/results_cstr_soft_sensors_quick_test/
The folders are created by ensure_dirs(), called by the pipeline after the user has decided what to do with an
existing output folder.
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project folder
QUICK = bool(os.environ.get("QUICK_TEST"))
OUTPUT = os.environ.get("CSTR_OUTPUT") or os.path.join(
    os.path.dirname(ROOT), "results_cstr_soft_sensors" + ("_quick_test" if QUICK else ""))
RESULTS = OUTPUT
DATA = os.path.join(OUTPUT, "data")             # simulated data sets (data_*.npz), reproducible from the seeds
CACHE = os.path.join(OUTPUT, "cache")           # intermediate arrays of the steps
NETS = os.path.join(CACHE, "networks")          # weights of the networks of the final training
TAB = os.path.join(OUTPUT, "tables")
FIG = os.path.join(OUTPUT, "figures")
PROGRESS = os.path.join(OUTPUT, "progress")     # one file per finished task (resumption after an interruption)


def ensure_dirs() -> None:
    """Creates the output folder and its subfolders (no error if they exist)."""
    for d in (DATA, CACHE, NETS, TAB, FIG, PROGRESS):
        os.makedirs(d, exist_ok=True)
