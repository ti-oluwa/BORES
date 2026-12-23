"""
What the machine can give an ensemble: cores, memory, and how to split them over workers.

The readers take the system facts as arguments (`SystemFacts`, a cgroup root directory), so a test
can pass made-up facts. `detect_system_facts` is the one function that asks the real machine.
`plan_execution` turns facts and a request into an `ExecutionPlan`: how many worker processes, how
many threads each, and the memory the ensemble may use. `workers x threads <= cores` holds for
every automatic choice.

Threads: BLAS and OpenMP read their budget when a worker starts, so `thread_budget_environment`
sets those variables around `Process.start()`. `NUMBA_NUM_THREADS` is never changed here, since
numba re-reads it at each compile and a change in the parent can crash a compile in progress. A
worker calls `set_numba_thread_count` instead.
"""

import contextlib
import logging
import os
import sys
import threading
import typing
from pathlib import Path

import attrs
import psutil

from bores.errors import ValidationError
from bores.types import Boolean, Integer, Number

__all__ = [
    "ExecutionPlan",
    "SystemFacts",
    "available_core_count",
    "available_memory",
    "detect_system_facts",
    "estimate_member_memory",
    "memory_allows_launch",
    "plan_execution",
    "read_cgroup_cpu_limit",
    "read_cgroup_memory",
    "set_numba_thread_count",
    "thread_budget_environment",
    "thread_environment",
]

logger = logging.getLogger(__name__)

MEBIBYTE = 1024**2
KIBIBYTE = 1024

CGROUP_ROOT = Path("/sys/fs/cgroup")
"""Where Linux mounts the control groups."""

WORKER_MEMORY_FLOOR = 350 * MEBIBYTE
"""Resident memory of a worker that has imported BORES and run a small case (measured)."""

MEMORY_PER_CELL = 7 * KIBIBYTE
"""Workspace bytes per cell, from Norne's workspace (a rough figure, replaced by a measurement)."""

SERIAL_ROW_LIMIT = 4096
"""Cells up to which a step runs on one thread anyway, so more threads would sit idle."""

WINDOWS_WORKER_LIMIT = 30
"""A Windows process can wait on about 63 handles and each worker needs two."""

DEFAULT_MEMORY_FRACTION = 0.8
"""Share of the available memory an ensemble may use when no budget is given."""

_UNLIMITED_CGROUP_BYTES = 1 << 60
"""A cgroup v1 limit above this means no limit (the kernel reports a huge page-aligned number)."""

THREAD_ENVIRONMENT_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
"""Variables that cap BLAS and OpenMP threads. `NUMBA_NUM_THREADS` is deliberately not here."""

_environment_lock = threading.Lock()


@attrs.frozen(kw_only=True)
class SystemFacts:
    """What the machine reports about its cores and memory."""

    logical_core_count: Integer
    """Logical cores of the machine (`os.cpu_count`)."""

    affinity_core_count: Integer | None = None
    """Cores this process may run on (`os.sched_getaffinity`), `None` where there is no such call."""

    cgroup_cpu_limit: Number | None = None
    """Cores the container is limited to (quota over period), `None` for no limit."""

    memory_available: Integer
    """Bytes the operating system says can be used without swapping."""

    memory_total: Integer
    """Bytes of physical memory."""

    cgroup_memory_limit: Integer | None = None
    """Bytes the container may use, `None` for no limit."""

    cgroup_memory_usage: Integer | None = None
    """Bytes the container already uses, `None` when unknown."""

    platform: str = "linux"
    """`sys.platform` of the machine (`"win32"` on Windows)."""


@attrs.frozen(kw_only=True)
class ExecutionPlan:
    """How an ensemble is spread over the machine."""

    worker_count: Integer
    """Worker processes that run at once (at least one)."""

    thread_count: Integer
    """Threads each worker may use (at least one)."""

    memory_budget: Integer
    """Bytes all workers together may use."""

    memory_per_member: Integer
    """Bytes assumed for the largest member, the figure the worker count was capped with."""

    core_count: Integer
    """Cores the plan was made for."""

    limited_by: str
    """What set the worker count: `"request"`, `"cores"`, `"members"`, `"memory"` or `"platform"`."""


def read_cgroup_cpu_limit(*, root: Path = CGROUP_ROOT) -> float | None:
    """
    Read the cores a container is limited to.

    Looks at cgroup v2 (`cpu.max`) and then v1 (`cpu/cpu.cfs_quota_us` over
    `cpu/cpu.cfs_period_us`).

    :param root: The cgroup mount directory.
    :returns: Quota over period, or `None` when there is no limit or the files are missing.
    """
    text = _read_text(path=root / "cpu.max")
    if text is not None:
        parts = text.split()
        if len(parts) == 2 and parts[0] != "max":
            quota, period = _parse_integer(parts[0]), _parse_integer(parts[1])
            if quota is not None and period:
                return quota / period
        return None

    quota = _parse_integer(_read_text(path=root / "cpu" / "cpu.cfs_quota_us"))
    period = _parse_integer(_read_text(path=root / "cpu" / "cpu.cfs_period_us"))
    if quota is None or period is None or quota <= 0 or period <= 0:
        return None
    return quota / period


def read_cgroup_memory(*, root: Path = CGROUP_ROOT) -> tuple[int | None, int | None]:
    """
    Read a container's memory limit and its current use.

    Looks at cgroup v2 (`memory.max`, `memory.current`) and then v1
    (`memory/memory.limit_in_bytes`, `memory/memory.usage_in_bytes`).

    :param root: The cgroup mount directory.
    :returns: `(limit, usage)` in bytes, each `None` when unlimited, unknown or the files are
        missing.
    """
    if (root / "memory.max").exists():
        return (
            _parse_limit(_read_text(path=root / "memory.max")),
            _parse_integer(_read_text(path=root / "memory.current")),
        )
    return (
        _parse_limit(_read_text(path=root / "memory" / "memory.limit_in_bytes")),
        _parse_integer(_read_text(path=root / "memory" / "memory.usage_in_bytes")),
    )


def detect_system_facts(*, cgroup_root: Path = CGROUP_ROOT) -> SystemFacts:
    """
    Ask the machine for its cores and memory.

    :param cgroup_root: The cgroup mount directory.
    :returns: The facts, with the cgroup fields `None` where there is no container limit.
    """
    affinity: int | None = None
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError):
            affinity = len(os.sched_getaffinity(0))
    memory = psutil.virtual_memory()
    limit, usage = read_cgroup_memory(root=cgroup_root)
    return SystemFacts(
        logical_core_count=os.cpu_count() or 1,
        affinity_core_count=affinity,
        cgroup_cpu_limit=read_cgroup_cpu_limit(root=cgroup_root),
        memory_available=int(memory.available),
        memory_total=int(memory.total),
        cgroup_memory_limit=limit,
        cgroup_memory_usage=usage,
        platform=sys.platform,
    )


def available_core_count(*, facts: SystemFacts) -> int:
    """
    Cores the ensemble may use: the smallest of the logical count, the CPU affinity and the
    container's CPU limit (rounded down, but never below one).

    :param facts: What the machine reports.
    :returns: At least one.
    """
    count = facts.logical_core_count
    if facts.affinity_core_count is not None:
        count = min(count, facts.affinity_core_count)
    if facts.cgroup_cpu_limit is not None:
        count = min(count, int(facts.cgroup_cpu_limit))
    return max(1, int(count))


def available_memory(*, facts: SystemFacts) -> int:
    """
    Bytes the ensemble may use: what the system has free, held down by the container's limit
    minus what the container already uses.

    :param facts: What the machine reports.
    :returns: Bytes, never negative.
    """
    available = facts.memory_available
    if facts.cgroup_memory_limit is not None:
        room = facts.cgroup_memory_limit - (facts.cgroup_memory_usage or 0)
        available = min(available, room)
    return max(0, int(available))


def estimate_member_memory(
    *,
    cell_count: Integer,
    worker_floor: Integer = WORKER_MEMORY_FLOOR,
    memory_per_cell: Integer = MEMORY_PER_CELL,
) -> int:
    """
    Estimate the memory a member needs: the floor of a worker plus its workspace.

    :param cell_count: Active cells of the member's case.
    :param worker_floor: Bytes of a worker that holds no case.
    :param memory_per_cell: Workspace bytes per cell.
    :returns: Bytes.
    """
    return int(worker_floor) + int(memory_per_cell) * max(0, int(cell_count))


def memory_allows_launch(
    *,
    memory_in_use: Integer,
    member_memory: Integer,
    memory_budget: Integer | None,
    running_count: Integer,
) -> Boolean:
    """
    Decide whether one more member fits in the memory budget.

    One member may always run, however large it is, or an ensemble of big members would never
    start.

    :param memory_in_use: Bytes the running members are assumed to use.
    :param member_memory: Bytes the candidate is assumed to use.
    :param memory_budget: Bytes all members may use, `None` for no limit.
    :param running_count: Members running now.
    :returns: `True` if the candidate may start.
    """
    if memory_budget is None or running_count == 0:
        return True
    return memory_in_use + member_memory <= memory_budget


def plan_execution(
    *,
    member_count: Integer,
    facts: SystemFacts,
    cell_counts: typing.Sequence[Integer] = (),
    member_memory: Integer | None = None,
    worker_count: Integer | None = None,
    thread_count: Integer | None = None,
    memory_budget: Integer | None = None,
    serial_row_limit: Integer = SERIAL_ROW_LIMIT,
) -> ExecutionPlan:
    """
    Choose how many workers and threads to use.

    The worker count is the smallest of the request (or the cores), the members, the memory the
    largest member needs against the budget, and a platform cap. It is never below one. Threads
    default to `cores // workers`, and to one when every member is small enough to step serially.
    A thread count given in the request is used as given.

    :param member_count: Members to run.
    :param facts: What the machine reports.
    :param cell_counts: Active cells of the members, used for the memory estimate and to see
        whether threads would help. May be empty.
    :param member_memory: Bytes assumed for the largest member, overriding the estimate.
    :param worker_count: Requested workers, `None` to choose.
    :param thread_count: Requested threads per worker, `None` to choose.
    :param memory_budget: Bytes for all workers, `None` for 80% of the available memory.
    :param serial_row_limit: Cells up to which a step uses one thread.
    :returns: The plan.
    :raises ValidationError: If a count or the memory is not positive.
    """
    for name, value in (
        ("worker_count", worker_count),
        ("thread_count", thread_count),
        ("memory_budget", memory_budget),
        ("member_memory", member_memory),
    ):
        if value is not None and value < 1:
            raise ValidationError(f"`{name}` must be at least 1, got {value}.")
    if member_count < 0:
        raise ValidationError(f"`member_count` must not be negative, got {member_count}.")

    cores = available_core_count(facts=facts)
    budget = (
        int(memory_budget)
        if memory_budget is not None
        else int(available_memory(facts=facts) * DEFAULT_MEMORY_FRACTION)
    )
    if member_memory is not None:
        per_member = int(member_memory)
    else:
        per_member = estimate_member_memory(cell_count=max(cell_counts, default=0))

    candidates: list[tuple[int, str]] = []
    if worker_count is not None:
        candidates.append((int(worker_count), "request"))
    else:
        candidates.append((cores, "cores"))
    candidates.append((max(1, int(member_count)), "members"))
    candidates.append((max(1, budget // per_member), "memory"))
    if facts.platform == "win32":
        candidates.append((WINDOWS_WORKER_LIMIT, "platform"))
    workers, limited_by = min(candidates, key=lambda candidate: candidate[0])
    workers = max(1, workers)

    if thread_count is not None:
        threads = int(thread_count)
    elif cell_counts and max(cell_counts) <= serial_row_limit:
        threads = 1
    else:
        threads = max(1, cores // workers)

    return ExecutionPlan(
        worker_count=workers,
        thread_count=threads,
        memory_budget=budget,
        memory_per_member=per_member,
        core_count=cores,
        limited_by=limited_by,
    )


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

    count = max(1, min(int(thread_count), int(numba.config.NUMBA_NUM_THREADS)))
    numba.set_num_threads(count)
    return count


def _read_text(*, path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except (OSError, ValueError):
        return None


def _parse_integer(text: str | None) -> int | None:
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_limit(text: str | None) -> int | None:
    value = _parse_integer(text)
    if value is None or value <= 0 or value >= _UNLIMITED_CGROUP_BYTES:
        return None
    return value
