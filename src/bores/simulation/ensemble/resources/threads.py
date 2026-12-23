"""
The threads of a worker process.

BLAS and OpenMP read their budget when a worker starts, so `thread_budget_environment` sets those
variables around `Process.start()`. `NUMBA_NUM_THREADS` is never changed here, since numba re-reads
it at each compile and a change in the parent can crash a compile in progress. A worker calls
`set_numba_thread_count` instead.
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
"""Variables that cap BLAS and OpenMP threads. `NUMBA_NUM_THREADS` is deliberately not here."""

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
def thread_budget_environment(
    *,
    thread_count: Integer,
    environment: typing.MutableMapping[str, str] | None = None,
) -> typing.Iterator[None]:
    """
    Set the BLAS and OpenMP thread variables while a worker starts, then put them back.

    A spawned worker copies the parent's environment at `Process.start()`, so wrap that call.
    A lock keeps two starts from interleaving their changes. Variables that were not set are
    removed again afterwards.

    :param thread_count: Threads the new worker may use.
    :param environment: The mapping to change, `os.environ` by default.
    :returns: A context manager.
    """
    target = os.environ if environment is None else environment
    wanted = thread_environment(thread_count=thread_count)
    with _environment_lock:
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
    Cap numba's threads in the calling thread, for a worker to call before it runs a case.

    The count is clamped to the threads numba started with, since it cannot grow past them.

    :param thread_count: Threads wanted.
    :returns: The count that was set.
    """
    import numba

    count = max(1, min(int(thread_count), int(numba.config.NUMBA_NUM_THREADS)))  # type: ignore[attr-defined]
    numba.set_num_threads(count)
    return count
