"""
run_all.py — runs the whole study without installing anything (only the dependencies of pyproject.toml):

    python code/run_all.py                  every step, in order (asks before replacing an existing output folder)
    QUICK_TEST=1 python code/run_all.py     tiny version of the study (results_cstr_soft_sensors_quick_test/)

It is the same as `cstr-soft-sensors run-all` (after `pip install -e .`) or `pipeline.run_all()` in the notebook.
The logic lives in the packages; this file only makes them importable and calls the pipeline.
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from orchestrator import pipeline  # noqa: E402

if __name__ == "__main__":
    pipeline.run_all()
