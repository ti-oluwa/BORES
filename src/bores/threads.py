"""
How many numba threads a time step uses when nothing has chosen a count.

Two hyperthreads of one core share its caches and arithmetic units, and the kernels of a step already
keep a core busy, so a step on every logical CPU is slower than one on the physical cores. The
default count is the number of physical cores the process may run on.
"""

import functools
import os
import subprocess
import sys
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


def count_macos_physical_cores() -> int | None:
    """
    Asks macOS for its physical cores.

    :returns: The cores, `None` if `sysctl` is not there or gives no number.
    """
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.physicalcpu"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=True,
        )
        return int(result.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def count_windows_physical_cores() -> int | None:
    """
    Counts the processor cores that Windows lists through `GetLogicalProcessorInformation`.

    :returns: The cores, `None` if the call is not there or fails.
    """
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessorInformation(ctypes.Structure):
            _fields_ = (
                ("ProcessorMask", ctypes.c_size_t),
                ("Relationship", wintypes.DWORD),
                ("Reserved", ctypes.c_ubyte * 16),
            )

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        length = wintypes.DWORD(0)
        kernel32.GetLogicalProcessorInformation(None, ctypes.byref(length))
        size = ctypes.sizeof(ProcessorInformation)
        if length.value == 0 or length.value % size:
            return None

        buffer = (ProcessorInformation * (length.value // size))()
        if not kernel32.GetLogicalProcessorInformation(buffer, ctypes.byref(length)):
            return None

        # `RelationProcessorCore` is 0
        cores = sum(1 for entry in buffer if entry.Relationship == 0)
        return cores or None
    except (ImportError, OSError, AttributeError, ValueError):
        return None


@functools.cache
def get_physical_core_count() -> int:
    """
    The physical cores the process may run on, worked out once.

    On Linux these are the distinct cores among the CPUs of the process's affinity mask, from the
    sibling lists of `/sys/devices/system/cpu`. On macOS they are what `sysctl` reports and on
    Windows the processor cores it lists. Where that is not known (another system, or a system
    that does not list them) it is half the logical CPUs, since two threads for each core is the
    common case, and at least one.

    :returns: The cores, at least one.
    """
    logical = os.cpu_count() or 1
    if sys.platform == "darwin":
        found = count_macos_physical_cores()
    elif sys.platform == "win32":
        found = count_windows_physical_cores()
    else:
        found = None
        try:
            cpus = sorted(os.sched_getaffinity(0))  # type: ignore[attr-defined]
            found = count_physical_cores(cpus=cpus, read_siblings=read_sibling_list)
        except (AttributeError, OSError, ValueError):
            pass

    if found is None:
        return max(1, logical // 2)
    return max(1, min(found, logical))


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
