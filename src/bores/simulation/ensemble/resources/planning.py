"""
How to split what the machine has over the workers of an ensemble.

The planners take a `SystemInfo`, which a test can build by hand. `plan_execution` turns it and a
request into an `ExecutionPlan`: how many worker processes, how many threads each, and the memory
the ensemble may use. `workers x threads <= cores` holds for every automatic choice, where the
cores are the physical ones unless the logical ones are asked for: a step's kernels keep a core
busy, so a second thread on it gains nothing (measured).
"""

import typing

import attrs

from bores.errors import ValidationError
from bores.simulation.ensemble.resources.system import (
    SystemInfo,
    available_core_count,
    available_memory,
)
from bores.types import Boolean, Integer, Number

__all__ = ["ExecutionPlan", "estimate_member_memory", "memory_allows_launch", "plan_execution"]

MEBIBYTE = 1024**2
"""Bytes in a mebibyte. A unit, so it is not a setting."""

KIBIBYTE = 1024
"""Bytes in a kibibyte. A unit, so it is not a setting."""

WORKER_MEMORY_FLOOR = 350 * MEBIBYTE
"""
Default of `Ensemble.worker_memory_floor`: resident memory of a worker that has imported BORES and
run a small case (measured).
"""

MEMORY_PER_CELL = 7 * KIBIBYTE
"""
Default of `Ensemble.memory_per_cell`: workspace bytes per cell, from Norne's workspace (a rough
figure, replaced by a measurement).
"""

SERIAL_ROW_LIMIT = 4096
"""
Default of `Ensemble.serial_row_limit`: cells up to which a step runs on one thread anyway, so more
threads would sit idle.
"""

WINDOWS_WORKER_LIMIT = 29
"""
Python on Windows waits on 60 handles at once in one way and, from 3.13, on more in another. Before
3.13 more than 63 are an error. Each worker needs two and the executor one, which makes 59. It is a
limit of the platform, not a preference, so it is not a setting.
"""

DEFAULT_MEMORY_FRACTION = 0.8
"""
Default of `Ensemble.memory_fraction`: share of the available memory an ensemble may use when no
budget is given.
"""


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
    info: SystemInfo,
    cell_counts: typing.Sequence[Integer] = (),
    member_memory: Integer | None = None,
    worker_count: Integer | None = None,
    thread_count: Integer | None = None,
    memory_budget: Integer | None = None,
    serial_row_limit: Integer = SERIAL_ROW_LIMIT,
    memory_fraction: Number = DEFAULT_MEMORY_FRACTION,
    worker_floor: Integer = WORKER_MEMORY_FLOOR,
    memory_per_cell: Integer = MEMORY_PER_CELL,
    use_logical_cores: Boolean = False,
) -> ExecutionPlan:
    """
    Choose how many workers and threads to use.

    The worker count is the smallest of the request (or the cores), the members, the memory the
    largest member needs against the budget, and a platform cap. It is never below one. Threads
    default to `cores // workers`, and to one when every member is small enough to step serially.
    A thread count given in the request is used as given. Without a worker count it leaves room for
    `cores // threads` workers, and with one both are taken as they are, even if that is more
    threads than cores.

    :param member_count: Members to run.
    :param info: What the machine reports.
    :param cell_counts: Active cells of the members, used for the memory estimate and to see
        whether threads would help. May be empty.
    :param member_memory: Bytes assumed for the largest member, overriding the estimate.
    :param worker_count: Requested workers, `None` to choose.
    :param thread_count: Requested threads per worker, `None` to choose.
    :param memory_budget: Bytes for all workers, `None` for 80% of the available memory.
    :param serial_row_limit: Cells up to which a step uses one thread.
    :param memory_fraction: Share of the available memory to use when there is no `memory_budget`.
    :param worker_floor: Bytes of a worker that holds no case, for the memory estimate.
    :param memory_per_cell: Workspace bytes per cell, for the memory estimate.
    :param use_logical_cores: Plan for the logical cores instead of the physical ones.
    :returns: The plan.
    :raises ValidationError: If a count or the memory is not positive, or `memory_fraction` is not
        in `(0, 1]`.
    """
    if not 0 < memory_fraction <= 1:
        raise ValidationError(f"`memory_fraction` must be in (0, 1], got {memory_fraction}.")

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

    cores = available_core_count(info=info, use_logical_cores=use_logical_cores)
    budget = (
        int(memory_budget)
        if memory_budget is not None
        else int(available_memory(info=info) * memory_fraction)
    )
    if member_memory is not None:
        per_member = int(member_memory)
    else:
        per_member = estimate_member_memory(
            cell_count=max(cell_counts, default=0),
            worker_floor=worker_floor,
            memory_per_cell=memory_per_cell,
        )

    candidates: list[tuple[int, str]] = []
    if worker_count is not None:
        candidates.append((int(worker_count), "request"))
    elif thread_count is not None:
        candidates.append((max(1, cores // int(thread_count)), "cores"))
    else:
        candidates.append((cores, "cores"))

    candidates.append((max(1, int(member_count)), "members"))
    candidates.append((max(1, budget // per_member), "memory"))
    if info.platform == "win32":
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
