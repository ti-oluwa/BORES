"""
The threads of a worker process.

BLAS and OpenMP read their budget when a worker starts, so `thread_budget_environment` sets those
variables around `Process.start()`. Numba has two limits, and a worker gets both:

- `numba.set_num_threads`, which the worker calls through `set_numba_thread_count`, is how many
  threads a kernel uses. It holds in all of numba's threading layers (`tbb`, `omp`, `workqueue`),
  for the thread that calls it.
- `NUMBA_NUM_THREADS` is the size of the pool, one thread per core unless it is set. It has to be
  there before the worker imports numba, so it comes from the parent too.

The pool matters with `workqueue`, the layer numba falls back on without TBB and OpenMP: each
kernel wakes the whole pool, however few threads it uses. `omp` starts only the threads it uses.
`tbb` starts one per core whatever the pool, but those it does not use sleep. The pool is also the
limit of a thread that never called `numba.set_num_threads`.

`NUMBA_NUM_THREADS` is never changed in the parent's `os.environ`, since numba re-reads that at each
compile and raises if the value changed. `os.putenv` changes what a new process inherits and not
`os.environ`, so numba in the parent does not see it. In a virtual environment on Windows, Python
starts a process from `os.environ`, so there the pool stays as it was and only
`numba.set_num_threads` holds.

OpenMP threads spin for a while after a kernel, by default. That is left alone: they are within the
worker's own budget, and making them sleep at once made runs slower.
"""

import contextlib
import os
import threading
import typing

from bores.errors import ValidationError
from bores.types import Integer

__all__ = ["set_numba_thread_count", "thread_budget_environment", "thread_environment"]

THREAD_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
"""
Variables that cap BLAS and OpenMP threads. `NUMBA_NUM_THREADS` is deliberately not here, see
`NUMBA_POOL_VARIABLE`. TBB has no such variable, and gets its limit from numba.
"""

NUMBA_POOL_VARIABLE = "NUMBA_NUM_THREADS"
"""Variable with the size of numba's pool, which only new processes may see. Numba names it."""

_environment_lock = threading.Lock()


def thread_environment(*, thread_count: Integer) -> dict[str, str]:
    """
    Name the environment variables that cap BLAS and OpenMP at a thread count.

    :param thread_count: Threads per worker.
    :returns: Variable name to value. `NUMBA_NUM_THREADS` is not among them.
    """
    if thread_count < 1:
        raise ValidationError(f"`thread_count` must be at least 1, got {thread_count}.")
    return {name: str(int(thread_count)) for name in THREAD_ENVIRONMENT_VARIABLES}


@contextlib.contextmanager
def _numba_pool_for_new_processes(*, thread_count: Integer) -> typing.Iterator[None]:
    """
    Limit numba's pool in the processes started meanwhile, and leave this process's `os.environ`.

    :param thread_count: Threads per worker. The pool gets no larger than this process's own, so a
        `NUMBA_NUM_THREADS` of the user still counts.
    :returns: A context manager.
    """
    import numba

    size = min(int(thread_count), int(numba.config.NUMBA_NUM_THREADS))  # type: ignore[attr-defined]
    os.putenv(NUMBA_POOL_VARIABLE, str(size))
    try:
        yield
    finally:
        value = os.environ.get(NUMBA_POOL_VARIABLE)
        if value is None:
            os.unsetenv(NUMBA_POOL_VARIABLE)
        else:
            os.putenv(NUMBA_POOL_VARIABLE, value)


@contextlib.contextmanager
def thread_budget_environment(
    *,
    thread_count: Integer,
    environment: typing.MutableMapping[str, str] | None = None,
) -> typing.Iterator[None]:
    """
    Set the thread variables of BLAS, OpenMP and numba while a worker starts, then put them back.

    A spawned worker copies the parent's environment at `Process.start()`, so wrap that call.
    A lock keeps two starts from interleaving their changes. Variables that were not set are
    removed again afterwards. `NUMBA_NUM_THREADS` never shows in `os.environ`.

    :param thread_count: Threads the new worker may use.
    :param environment: The mapping to change, `os.environ` by default. No process inherits another
        mapping, so numba's pool is left out with one.
    :returns: A context manager.
    """
    target = os.environ if environment is None else environment
    wanted = thread_environment(thread_count=thread_count)
    numba_pool = (
        _numba_pool_for_new_processes(thread_count=thread_count)
        if target is os.environ
        else contextlib.nullcontext()
    )
    with _environment_lock, numba_pool:
        saved = {name: target.get(name) for name in wanted}
        target.update(wanted)
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is None:
                    target.pop(name, None)
                else:
                    target[name] = value


def set_numba_thread_count(*, thread_count: Integer) -> int:
    """
    Cap numba's threads in the calling thread, for a worker to call before it runs a case. Every
    threading layer keeps to it.

    The count is clamped to the threads numba started with, since it cannot grow past them.

    :param thread_count: Threads wanted.
    :returns: The count that was set.
    """
    import numba

    count = max(1, min(int(thread_count), int(numba.config.NUMBA_NUM_THREADS)))  # type: ignore[attr-defined]
    numba.set_num_threads(count)
    return count
