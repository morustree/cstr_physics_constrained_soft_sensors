"""
progress.py — resumable, parallel execution of the tasks of a step (Google Colab may disconnect).

Each step splits its work into independent tasks (for example: one network on one replicate). The result of every
finished task is saved in <output folder>/progress/<script>/<task>.pkl; when the step is run again, finished tasks are
read instead of recomputed. Hence, after a disconnection it is enough to run the same notebook cell (or CLI command)
again. (The step level — which steps are finished — is handled by orchestrator.pipeline.)

Parallelism: pending tasks run in N_WORKERS processes ("spawn", required by CUDA). The networks of this study are
small, so one network leaves the GPU mostly idle (each epoch is a few short kernels whose launch cost dominates);
several processes training different networks at the same time use the GPU and the CPU cores much better.
N_WORKERS comes from the environment variable CSTR_WORKERS; default: number of CPU cores - 1, at most 8 with a GPU.
"""
from __future__ import annotations

import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, Sequence

from orchestrator.paths import PROGRESS as BASE


def _default_workers() -> int:
    """Worker processes when CSTR_WORKERS is not set."""
    import torch
    cores = os.cpu_count() or 1
    return max(1, min(cores - 1, 8)) if torch.cuda.is_available() else cores


N_WORKERS = int(os.environ.get("CSTR_WORKERS") or 0) or _default_workers()   # empty or unset: automatic


def _load_finished(path: str) -> tuple[bool, Any]:
    """Reads a saved task result. Returns (True, result), or (False, None) if the file is missing or half-written
    (a half-written file is deleted so that the task runs again; other errors are raised)."""
    if not os.path.exists(path):
        return False, None
    try:
        with open(path, "rb") as f:
            return True, pickle.load(f)
    except (pickle.UnpicklingError, EOFError):
        os.remove(path)
        return False, None


def _save(path: str, result: Any) -> None:
    """Saves a task result atomically: a half-written file never has the final name."""
    with open(path + ".tmp", "wb") as f:
        pickle.dump(result, f)
    os.replace(path + ".tmp", path)


def _init_worker() -> None:
    """One CPU thread per worker process (the processes, not the threads, provide the parallelism)."""
    import torch
    torch.set_num_threads(1)


def _run_and_save(fn: Callable[[Any], Any], task: Any, path: str) -> Any:
    """Runs one task and saves its result (in the worker process, so that a crash loses only unfinished tasks)."""
    result = fn(task)
    _save(path, result)
    return result


def _report(script: str, done: int, total: int, start: float, n_pending: int, n_new: int) -> None:
    """Progress line with the estimated remaining time (from the tasks computed in this session)."""
    elapsed = time.time() - start
    remaining = elapsed / n_new * (n_pending - n_new) if n_new else float("nan")
    print(f"[{script}] {done}/{total} tasks | {elapsed / 60:.1f} min elapsed, ~{remaining / 60:.1f} min left", flush=True)


def run_tasks(script: str, tasks: Sequence[Any], fn: Callable[[Any], Any], key: Callable[[Any], str] = str,
              workers: int | None = None) -> list[Any]:
    """Runs fn(task) for every task not yet finished and returns the list of results, in the order of tasks.

    Args:
        script: name of the progress folder of the step (e.g. "03_final_training").
        tasks: the tasks; key(task) must be unique and usable as a file name.
        fn: computes the result of one task; must be a module-level function (it is sent to worker processes).
        key: file name (without extension) of a task.
        workers: number of processes (default N_WORKERS; 1 = run in this process).
    """
    folder = os.path.join(BASE, script)
    os.makedirs(folder, exist_ok=True)
    results: list[Any] = [None] * len(tasks)
    pending = []
    for index, task in enumerate(tasks):
        path = os.path.join(folder, key(task) + ".pkl")
        found, result = _load_finished(path)
        if found:
            results[index] = result
        else:
            pending.append((index, task, path))
    total, done, start = len(tasks), len(tasks) - len(pending), time.time()
    if not pending:
        return results
    workers = min(workers or N_WORKERS, len(pending))
    every = max(1, len(pending) // 50)      # about 50 progress lines per step
    if workers == 1:
        for n_new, (index, task, path) in enumerate(pending, 1):
            results[index] = _run_and_save(fn, task, path)
            if n_new % every == 0 or n_new == len(pending):
                _report(script, done + n_new, total, start, len(pending), n_new)
        return results
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_init_worker) as pool:
        futures = {pool.submit(_run_and_save, fn, task, path): index for index, task, path in pending}
        for n_new, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()      # re-raises a task's error here
            if n_new % every == 0 or n_new == len(pending):
                _report(script, done + n_new, total, start, len(pending), n_new)
    return results
