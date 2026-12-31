"""Run model fits one after the other or in threads."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import joblib
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits


def run_tasks(
    tasks: Sequence[Callable[[], Any]], n_jobs: int | None, *, progress: str | None = None
) -> list[Any]:
    """Call every task and return the results in the order of ``tasks``.

    Threads are used rather than processes: the data is shared, custom
    estimators need not be picklable, and most estimators release the GIL
    while they fit. The BLAS and OpenMP threads inside the tasks share the
    cores, so that ``n_jobs`` tasks do not start ``n_jobs`` times as many
    threads as there are cores.

    Args:
        tasks: Functions without arguments.
        n_jobs: Number of threads as in joblib (-1: all cores). None and 1
            run the tasks in the calling thread.
        progress: Label of a progress bar (needs tqdm), or None.

    Returns:
        List of results.
    """
    bar = _progress_bar(len(tasks), progress)
    n_threads = 1 if n_jobs is None else min(joblib.effective_n_jobs(n_jobs), len(tasks))
    inner = max(1, joblib.cpu_count() // max(n_threads, 1))

    def call(task: Callable[[], Any]) -> Any:
        if n_threads > 1:
            # OpenMP limits belong to the calling thread, BLAS limits to the process
            with threadpool_limits(inner, user_api="openmp"):
                result = task()
        else:
            result = task()
        if bar is not None:
            bar.update(1)
        return result

    try:
        if n_threads <= 1:
            return [call(task) for task in tasks]
        with threadpool_limits(inner, user_api="blas"):
            return list(
                Parallel(n_jobs=n_threads, backend="threading")(delayed(call)(t) for t in tasks)
            )
    finally:
        if bar is not None:
            bar.close()


def _progress_bar(total: int, label: str | None) -> Any | None:
    if label is None:
        return None
    try:
        from tqdm import tqdm
    except ImportError:
        return None
    return tqdm(total=total, desc=label)
