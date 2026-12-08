"""
generate_datasets.py — generates (or reads from the cache) every simulated data set of the study.

Problem setting (see the paper, section 3): before the soft sensor, the plant analysed C in the laboratory every 4 h,
and a 6-month history of those analyses (and of the continuous measurements, one per minute) is available at time
zero. The soft sensor is trained on this history; after its implementation, C is analysed only once a day.

  history      HISTORY_DAYS days of 24 h, nominal plant, fault-free (one history per replicate). Each day is simulated
               as an independent 24-h data set of the Pilario and Cao (2018) model, starting from the nominal steady
               state [ASSUMPTION: simplification; the process dynamics, minutes, is much faster than one day].
               Chronological split: first TRAIN_DAYS days = training, last VALID_DAYS days = validation.
  test S1–S5   N_TEST data sets of 20 h (the Pilario and Cao protocol). With one analysis
               per day, each test data set represents the interval between two consecutive analyses.
  deployment   DEPLOY_DAYS days after the implementation, with slow catalyst decay: the activity a falls exponentially
               from 1 to SLOW_DECAY_FINAL[level] at the end of the period. a is held constant within each day (it
               changes by less than 0.3 % per day), so a day with activity a is simulated with k0_factor = a (in the
               model the activity multiplies k0). Final activities stay above the loss of closed-loop stability
               (a* = 0.836, stability_analysis.py) [ASSUMPTION: rates are a design choice; deactivation time scales
               range from seconds to years in industry — Argyle and Bartholomew, 2015].

Storage: only the variables used by the soft sensors and by the metrics are kept, in float32 (the noise of the data
is many orders of magnitude larger than the float32 rounding); they are converted back to float64 when read.

Files: <output folder>/data/data_<name>.npz (folder defined in orchestrator/paths.py). They depend only on the seeds below.
Direct use:  python -m cstr_simulation.generate_datasets [n_processes]   (generates everything; resumes if interrupted)
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import zipfile
from typing import Any

import numpy as np

from . import cstr
from .cstr_parameters import PLANT
from orchestrator.paths import ROOT, QUICK, RESULTS, CACHE, DATA       # noqa: F401  (re-exported)
KEEP = ("C", "C_v", "Ci", "Ti", "Tci", "T", "Tc", "Qc", "b", "a")
KEEP_TEST = ("Ci_v", "T_v", "Qc_v")          # also kept in the test sets (used by the example figures)

# ----------------------------------------------------------------------------- study design [ASSUMPTION]
DAY = 1440                 # min
HISTORY_DAYS = 180         # 6 months of history at time zero
TRAIN_DAYS = 150           # chronological split: the oldest 150 days for training ...
VALID_DAYS = 30            # ... and the most recent 30 days for validation (early stopping, hyperparameters)
LAB_INTERVAL_HISTORY = 240     # min: one laboratory analysis every 4 h before the soft sensor (6 per day)
LAB_INTERVAL_DEPLOY = DAY      # min: one analysis per day after the soft sensor
N_REPLICATES = 30          # independent replicates (each with its own 6-month history and initialisation)
N_TEST = 250               # test data sets per scenario (as in Pilario and Cao)
DEPLOY_DAYS = 60
SLOW_DECAY_FINAL = {"slow": 0.96, "medium": 0.92, "fast": 0.88}     # activity at the end of the 60 days

if QUICK:
    HISTORY_DAYS, TRAIN_DAYS, VALID_DAYS, N_REPLICATES, N_TEST, DEPLOY_DAYS = 12, 10, 2, 3, 12, 8

S2_LEVELS = {"S2-": 0.85, "S2+": 1.15}       # shifted mean of Ci (±15 %; ref.: Lima et al., 2023, +17.6 %)
S3_LEVELS = {"S3 k0-20%": 0.80, "S3 k0-5%": 0.95, "S3 k0+5%": 1.05, "S3 k0+20%": 1.20}   # plant k0 / nominal k0

# ----------------------------------------------------------------------------- seeds (anyone obtains the same data)
SEED_HISTORY = 1000        # replicate r: SEED_HISTORY + r
SEED_TEST = dict(S1=3000, S2=4000, S3=5000, S4=6000, S5=7000)
SEED_DEPLOY = 8000         # level j, replicate r: SEED_DEPLOY + 100 j + r
S5_HORIZON = 550           # min: evaluation horizon of S5, just before the loss of closed-loop stability (t* ≈ 557 min)


Dataset = dict[str, Any]   # time series of a group of data sets: name -> array (n_sets, n_instants); "t" -> (n_instants,)


def _file_tag(name: str) -> str:
    """Turns a scenario label such as "S3 k0-20%" into a file-name fragment ("S3_k0-20pct")."""
    return name.replace(" ", "_").replace("%", "pct")


def _read_cached(path: str) -> Dataset | None:
    """Reads a stored data set (converted back to float64), or returns None if it is missing or unreadable."""
    if not os.path.exists(path):
        return None
    try:
        stored = np.load(path)
        return {key: (stored[key] if key == "t" or key.startswith("_") else stored[key].astype(np.float64))
                for key in stored.files}
    except (zipfile.BadZipFile, EOFError, ValueError):  # truncated file (session interrupted while saving): regenerate
        os.remove(path)
        return None


def generate(name: str, seed: int, n: int, **kw: Any) -> Dataset:
    """Simulates n data sets, or reads them from data/ when they were already generated.

    Args:
        name: file name stem (data_<name>.npz). Names starting with "test" also keep KEEP_TEST.
        seed: base seed of the simulation.
        n: number of data sets.
        **kw: keyword arguments passed on to cstr.simulate (t_end, k0_factor, fouling, ...).

    Returns:
        dict of float64 arrays (n, nt + 1) with the variables in KEEP (and KEEP_TEST), plus "t".

    The stored file is only a shortcut: deleting it and running again reproduces the same numbers, because everything
    depends only on the seed. Each file stores a fingerprint (seed, n, kw, kept variables) and its creation time; a
    file whose fingerprint differs from the request is regenerated. Changes to the simulator code itself are not
    detected: after editing cstr.py, run with --replace.
    """
    path = os.path.join(DATA, f"data_{name}.npz")
    kept_variables = KEEP + (KEEP_TEST if name.startswith("test") else ())
    fingerprint = json.dumps(dict(seed=seed, n=n, kw=kw, keep=kept_variables), sort_keys=True, default=repr)
    cached = _read_cached(path)
    if cached is not None:
        if str(cached.get("_fingerprint", "")) == fingerprint:
            return {key: values for key, values in cached.items() if not key.startswith("_")}
        print(f"data_{name}.npz (created {cached.get('_created', 'unknown')}) has other parameters: simulating again",
              flush=True)
    simulated = cstr.simulate(seed, n, **kw)
    stored = {"t": simulated["t"], **{key: simulated[key].astype(np.float32) for key in kept_variables if key in simulated},
              "_fingerprint": np.array(fingerprint), "_created": np.array(datetime.datetime.now().isoformat(timespec="seconds"))}
    temporary_path = path[:-4] + "_tmp.npz"
    np.savez_compressed(temporary_path, **stored)
    os.replace(temporary_path, path)  # atomic: a half-written file never has the final name
    return {key: (values if key == "t" else values.astype(np.float64)) for key, values in stored.items()
            if not key.startswith("_")}


def history(r: int) -> Dataset:
    """6-month history of replicate r: HISTORY_DAYS data sets of 24 h, in chronological order (nominal plant)."""
    return generate(f"history_r{r:02d}", SEED_HISTORY + r, HISTORY_DAYS, t_end=DAY)


def deployment(r: int, level: str) -> Dataset:
    """DEPLOY_DAYS days after deployment for replicate r, with slow catalyst decay of the given level.

    The activity is constant within each day; it is returned in the extra key "a_day" (one value per day).
    """
    level_index = list(SLOW_DECAY_FINAL).index(level)
    daily_activity = activity(level)
    days = generate(f"deployment_{level}_r{r:02d}", SEED_DEPLOY + 100 * level_index + r, DEPLOY_DAYS, t_end=DAY,
                    k0_factor=daily_activity)
    days["a_day"] = daily_activity
    return days


def activity(level: str) -> np.ndarray:
    """Catalyst activity of each deployment day: a = exp(-delta·day), with a = SLOW_DECAY_FINAL[level] on the last day."""
    decay_rate_per_day = -np.log(SLOW_DECAY_FINAL[level]) / DEPLOY_DAYS
    return np.exp(-decay_rate_per_day * np.arange(1, DEPLOY_DAYS + 1))


def test_scenarios() -> dict[str, Dataset]:
    """Test data sets of S1, S2± , the S3 levels and S4 (N_TEST per scenario), keyed by scenario label."""
    scenarios = {"S1": generate("test_S1", SEED_TEST["S1"], N_TEST)}
    for i, (label, mean_feed) in enumerate(S2_LEVELS.items()):
        scenarios[label] = generate("test_" + label, SEED_TEST["S2"] + i, N_TEST, ci_mean=mean_feed)
    for i, (label, k0_factor) in enumerate(S3_LEVELS.items()):
        scenarios[label] = generate("test_" + _file_tag(label), SEED_TEST["S3"] + i, N_TEST, k0_factor=k0_factor)
    scenarios["S4"] = generate("test_S4", SEED_TEST["S4"], N_TEST, fouling=True)
    return scenarios


def catalyst_decay_scenario() -> dict[str, Dataset]:
    """S5 (catalyst decay, fault 1 of Pilario and Cao) and its paired fault-free reference S5-ref (same seed)."""
    return {"S5": generate("test_S5", SEED_TEST["S5"], N_TEST, catalyst_decay=True),
            "S5-ref": generate("test_S5_ref", SEED_TEST["S5"], N_TEST)}


Job = tuple[str, tuple]   # (kind, arguments): kind in "test", "s5", "hist", "dep"


def _job(job: Job) -> Job:
    """Generates the data sets of one job (runs in a worker process) and returns the job, for the progress log."""
    kind, args = job
    if kind == "hist":
        history(*args)
    elif kind == "dep":
        deployment(*args)
    elif kind == "test":
        test_scenarios()
    elif kind == "s5":
        catalyst_decay_scenario()
    else:
        raise KeyError(kind)
    return job


def all_jobs() -> list[Job]:
    """Every generation job of the study, in the order they are submitted."""
    jobs: list[Job] = [("test", ()), ("s5", ())]
    jobs += [("hist", (r,)) for r in range(N_REPLICATES)]
    jobs += [("dep", (r, level)) for level in SLOW_DECAY_FINAL for r in range(N_REPLICATES)]
    return jobs


def dataset_names() -> list[str]:
    """Names (data_<name>.npz) of every data set generated by run(): used to check that the step is complete."""
    names = ["test_S1"] + ["test_" + label for label in S2_LEVELS] + ["test_" + _file_tag(label) for label in S3_LEVELS]
    names += ["test_S4", "test_S5", "test_S5_ref"]
    names += [f"history_r{r:02d}" for r in range(N_REPLICATES)]
    names += [f"deployment_{level}_r{r:02d}" for level in SLOW_DECAY_FINAL for r in range(N_REPLICATES)]
    return names


def all_present() -> bool:
    """True when every data set of the study is already in the data folder."""
    return all(os.path.exists(os.path.join(DATA, f"data_{name}.npz")) for name in dataset_names())


def run(n_processes: int | None = None) -> None:
    """Generates (or finds in data/) every data set of the study, with a pool of n_processes worker processes
    (default: all cores). Data sets already on disk are only read, so an interrupted run continues where it stopped."""
    from multiprocessing import Pool
    with Pool(n_processes or os.cpu_count()) as pool:
        for _ in pool.imap_unordered(_job, all_jobs()):
            pass   # consumes the results so that every job runs before the pool is closed


if __name__ == "__main__":
    from orchestrator.paths import ensure_dirs
    ensure_dirs()
    run(int(sys.argv[1]) if len(sys.argv) > 1 else None)
