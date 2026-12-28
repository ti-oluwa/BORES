"""
How many numba threads a time step uses when nothing has chosen a count.

Two hyperthreads of one core share its caches and arithmetic units, and the kernels of a step already
keep a core busy, so a step on every logical CPU is slower than one on the physical cores. The
default count is the number of physical cores the process may run on.
"""

import functools
import os
import typing

from bores.types import Integer

__all__ = [
    "choose_thread_count",
    "count_physical_cores",
    "get_default_thread_count",
    "get_physical_core_count",
]

CPU_DIRECTORY = "/sys/devices/system/cpu"
"""Where Linux lists the CPUs and, for each, the CPUs that share its core."""


# TODO: We are not only supporting linux or UNIX based OSes, Windows and others too matter
def parse_cpu_list(text: str) -> frozenset[int]:
    """
    Reads a Linux CPU list.

    :param text: Numbers and ranges separated by commas, such as `"0,4"` or `"0-1,6"`.
    :returns: The CPUs.
    :raises ValueError: If the text is not a CPU list.
    """
    cpus: set[int] = set()
    for part in text.strip().split(","):
        first, separator, last = part.partition("-")
        cpus.update(range(int(first), int(last if separator else first) + 1))
    return frozenset(cpus)


def count_physical_cores(
    *, cpus: typing.Iterable[int], read_siblings: typing.Callable[[int], str]
) -> int:
    """
    Counts the cores the CPUs belong to: CPUs that are siblings of one another count once.

    :param cpus: The CPUs the process may run on.
    :param read_siblings: Reads the sibling list of a CPU, as `thread_siblings_list` holds it. May
        raise `OSError` or `ValueError`.
    :returns: The cores.
    :raises OSError: If a sibling list cannot be read.
    :raises ValueError: If a sibling list is not a CPU list.
    """
    cores = {min(parse_cpu_list(read_siblings(cpu))) for cpu in cpus}
    return len(cores)


def read_sibling_list(cpu: Integer) -> str:
    """
    Reads the CPUs that share a core with a CPU.

    :param cpu: The CPU.
    :returns: The list in Linux's text form.
    :raises OSError: If the system does not describe it.
    """
    with open(f"{CPU_DIRECTORY}/cpu{cpu}/topology/thread_siblings_list", encoding="ascii") as file:
        return file.read()


@functools.cache
def get_physical_core_count() -> int:
    """
    The physical cores the process may run on, worked out once.

    On Linux these are the distinct cores among the CPUs of the process's affinity mask, from the
    sibling lists of `/sys/devices/system/cpu`. Where that is not known (another system, or a
    system that does not list the siblings) it is half the logical CPUs, since two threads for each
    core is the common case, and at least one.

    :returns: The cores, at least one.
    """
    logical = os.cpu_count() or 1
    try:
        cpus = sorted(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        return max(1, count_physical_cores(cpus=cpus, read_siblings=read_sibling_list))
    except (AttributeError, OSError, ValueError):
        return max(1, logical // 2)


def get_default_thread_count() -> int:
    """
    The threads a step uses when nobody chose: the physical cores, and no more than numba's pool.

    :returns: The thread count, at least one.
    """
    import numba

    pool = int(numba.config.NUMBA_NUM_THREADS)  # type: ignore[attr-defined]
    return max(1, min(get_physical_core_count(), pool))


def choose_thread_count(*, current: Integer) -> int:
    """
    The threads a step runs on, given those numba uses now.

    A count was chosen if `NUMBA_NUM_THREADS` is set or the current count is not the whole pool
    (`numba.set_num_threads` was called with less), and then it stays. Otherwise it is the default.
    A call of `numba.set_num_threads` with the size of the pool cannot be told from no call.

    :param current: `numba.get_num_threads()`.
    :returns: The count for the step.
    """
    import numba

    pool = int(numba.config.NUMBA_NUM_THREADS)  # type: ignore[attr-defined]
    if "NUMBA_NUM_THREADS" in os.environ or current != pool:
        return int(current)
    return min(int(current), get_default_thread_count())
