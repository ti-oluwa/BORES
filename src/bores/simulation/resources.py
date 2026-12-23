"""
What the machine can give an ensemble: cores, memory, and how to split them over workers.

The readers take directories (`proc_root`, `cgroup_root`) as arguments, so a test can point them at
a made-up tree. `detect_system_info` is the one function that asks the real machine, and the
planners take a `SystemInfo`, which a test can build by hand. `plan_execution` turns it and a
request into an `ExecutionPlan`: how many worker processes, how many threads each, and the memory
the ensemble may use. `workers x threads <= cores` holds for every automatic choice, where the
cores are the physical ones unless the logical ones are asked for: a step's kernels keep a core
busy, so a second thread on it gains nothing (measured).

Threads: BLAS and OpenMP read their budget when a worker starts, so `thread_budget_environment`
sets those variables around `Process.start()`. `NUMBA_NUM_THREADS` is never changed here, since
numba re-reads it at each compile and a change in the parent can crash a compile in progress. A
worker calls `set_numba_thread_count` instead.
"""

import contextlib
import logging
import math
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
    "SystemInfo",
    "available_core_count",
    "available_memory",
    "detect_container",
    "detect_system_info",
    "estimate_member_memory",
    "memory_allows_launch",
    "plan_execution",
    "read_cgroup_cpu_limit",
    "read_cgroup_memory",
    "read_cpuset_core_count",
    "set_numba_thread_count",
    "thread_budget_environment",
    "thread_environment",
]

logger = logging.getLogger(__name__)

MEBIBYTE = 1024**2
"""Bytes in a mebibyte. A unit, so it is not a setting."""

KIBIBYTE = 1024
"""Bytes in a kibibyte. A unit, so it is not a setting."""

CGROUP_ROOT = Path("/sys/fs/cgroup")
"""Where Linux mounts the control groups. Not a setting: the functions that read it take a root to
read from instead, for tests."""

PROC_ROOT = Path("/proc")
"""Where Linux mounts the process information."""

FILESYSTEM_ROOT = Path("/")
"""The directory the container marker files (`.dockerenv`, `run/.containerenv`) sit in."""

WORKER_MEMORY_FLOOR = 350 * MEBIBYTE
"""Default of `Ensemble.worker_memory_floor`: resident memory of a worker that has imported BORES and
run a small case (measured)."""

MEMORY_PER_CELL = 7 * KIBIBYTE
"""Default of `Ensemble.memory_per_cell`: workspace bytes per cell, from Norne's workspace (a rough
figure, replaced by a measurement)."""

SERIAL_ROW_LIMIT = 4096
"""Default of `Ensemble.serial_row_limit`: cells up to which a step runs on one thread anyway, so more
threads would sit idle."""

WINDOWS_WORKER_LIMIT = 30
"""A Windows process can wait on about 63 handles and each worker needs two. It is a limit of the
operating system, not a preference, so it is not a setting."""

DEFAULT_MEMORY_FRACTION = 0.8
"""Default of `Ensemble.memory_fraction`: share of the available memory an ensemble may use when no
budget is given."""

_UNLIMITED_CGROUP_BYTES = 1 << 60
"""A cgroup v1 limit above this means no limit (the kernel reports a huge page-aligned number)."""

_CONTAINER_MARKERS = (
    ("kubernetes", ("kubepods",)),
    ("podman", ("libpod",)),
    ("docker", ("docker",)),
    ("lxc", ("lxc",)),
    ("unknown", ("containerd", "crio", "cri-", "garden", "buildah")),
)
"""Container name and the cgroup path words that give it away, most specific first."""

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
class SystemInfo:
    """
    What the machine reports about its cores and memory.

    Container limits come from Linux control groups (cgroups), read from the process's own cgroup
    and every ancestor of it, taking the tightest limit. On macOS and Windows there are no
    cgroups, so only the `psutil` and `os` values are filled in. Docker Desktop on those systems
    runs Linux in a virtual machine, so a process inside its containers still gets container
    values from cgroups. Windows job-object limits are not read. Swap limits (`memory.swap.max`)
    are ignored.
    """

    logical_core_count: Integer
    """Logical cores of the machine (`os.cpu_count`)."""

    physical_core_count: Integer | None = None
    """Physical cores of the machine (the host's, in a container), `None` where it is unknown."""

    affinity_core_count: Integer | None = None
    """Cores this process may run on (`os.sched_getaffinity`), `None` where there is no such call."""

    cpuset_core_count: Integer | None = None
    """Cores the container's cpuset allows, `None` when there is no cpuset information."""

    cgroup_cpu_limit: Number | None = None
    """Cores the container is limited to (quota over period, tightest level), `None` for no limit."""

    memory_available: Integer
    """Bytes the operating system says can be used without swapping (a host figure in a container)."""

    memory_total: Integer
    """Bytes of physical memory (the host's, even in a container)."""

    cgroup_memory_limit: Integer | None = None
    """Bytes the container may use at its tightest level, `None` for no limit."""

    cgroup_memory_usage: Integer | None = None
    """Bytes in use at that level, without reclaimable page cache, `None` when unknown."""

    container: str | None = None
    """`"docker"`, `"podman"`, `"kubernetes"`, `"lxc"`, `"unknown"` or `None` outside a container."""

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


def read_cgroup_cpu_limit(
    *, proc_root: Path = PROC_ROOT, cgroup_root: Path = CGROUP_ROOT
) -> float | None:
    """
    Read the cores a process is limited to.

    The process's cgroup is found in `proc_root/self/cgroup`. Limits are hierarchical, so the
    quota is read at that cgroup and at every ancestor up to the root, and the smallest wins.
    cgroup v2 uses `cpu.max` (`quota period` or `max`); v1 uses `cpu.cfs_quota_us` over
    `cpu.cfs_period_us` (`-1` for none).

    :param proc_root: The `/proc` directory.
    :param cgroup_root: The cgroup mount directory.
    :returns: The smallest quota over period, or `None` when there is no limit or the files are
        missing.
    """
    is_v2, levels = _controller_levels(
        controller="cpu", proc_root=proc_root, cgroup_root=cgroup_root
    )
    limits: list[float] = []
    for level in levels:
        if is_v2:
            parts = (_read_text(path=level / "cpu.max") or "").split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = _parse_integer(parts[0]), _parse_integer(parts[1])
                if quota is not None and period and quota > 0:
                    limits.append(quota / period)
        else:
            quota = _parse_integer(_read_text(path=level / "cpu.cfs_quota_us"))
            period = _parse_integer(_read_text(path=level / "cpu.cfs_period_us"))
            if quota is not None and period is not None and quota > 0 and period > 0:
                limits.append(quota / period)
    return min(limits) if limits else None


def read_cgroup_memory(
    *, proc_root: Path = PROC_ROOT, cgroup_root: Path = CGROUP_ROOT
) -> tuple[int | None, int | None]:
    """
    Read a container's memory limit and its current use.

    Limits are hierarchical, so every level from the process's cgroup up to the root is read.
    The answer is the level with the least room (limit minus use); with no limit anywhere it is
    `(None, use at the process's own level)`. Use leaves out reclaimable page cache the way
    `docker stats` does: `memory.current` minus `inactive_file` (v2), `memory.usage_in_bytes`
    minus `total_inactive_file` (v1), never below zero. In v2 a set `memory.high` below
    `memory.max` counts as the limit. A value of `max`, or a v1 value above 2**60 (the kernel's
    page-aligned "unlimited"), is no limit. Swap is ignored.

    :param proc_root: The `/proc` directory.
    :param cgroup_root: The cgroup mount directory.
    :returns: `(limit, usage)` in bytes, each `None` when unlimited, unknown or the files are
        missing.
    """
    is_v2, levels = _controller_levels(
        controller="memory", proc_root=proc_root, cgroup_root=cgroup_root
    )
    readings: list[tuple[int | None, int | None]] = []
    for level in levels:
        if is_v2:
            limit = _smallest(
                _parse_limit(_read_text(path=level / "memory.max")),
                _parse_limit(_read_text(path=level / "memory.high")),
            )
            current = _parse_integer(_read_text(path=level / "memory.current"))
            inactive = _read_stat_value(path=level / "memory.stat", key="inactive_file")
        else:
            limit = _parse_limit(_read_text(path=level / "memory.limit_in_bytes"))
            current = _parse_integer(_read_text(path=level / "memory.usage_in_bytes"))
            inactive = _read_stat_value(path=level / "memory.stat", key="total_inactive_file")
        usage = None if current is None else max(0, current - (inactive or 0))
        readings.append((limit, usage))

    limited = [reading for reading in readings if reading[0] is not None]
    if limited:
        return min(limited, key=lambda reading: (reading[0] or 0) - (reading[1] or 0))
    return (None, readings[0][1] if readings else None)


def read_cpuset_core_count(
    *, proc_root: Path = PROC_ROOT, cgroup_root: Path = CGROUP_ROOT
) -> int | None:
    """
    Count the cores the container's cpuset allows.

    Reads `cpuset.cpus.effective` (v2) or `cpuset.cpus` (v1), at the process's cgroup or the
    nearest ancestor that has a value.

    :param proc_root: The `/proc` directory.
    :param cgroup_root: The cgroup mount directory.
    :returns: The core count, or `None` when there is no cpuset information.
    """
    is_v2, levels = _controller_levels(
        controller="cpuset", proc_root=proc_root, cgroup_root=cgroup_root
    )
    name = "cpuset.cpus.effective" if is_v2 else "cpuset.cpus"
    for level in levels:
        count = _count_cpu_list(_read_text(path=level / name))
        if count:
            return count
    return None


def detect_container(
    *,
    proc_root: Path = PROC_ROOT,
    filesystem_root: Path = FILESYSTEM_ROOT,
    environment: typing.Mapping[str, str] | None = None,
) -> str | None:
    """
    Say which kind of container the process runs in.

    Checks `KUBERNETES_SERVICE_HOST`, the marker files `.dockerenv` and `run/.containerenv`, and
    path words in `proc_root/1/cgroup` and `proc_root/self/cgroup` (`kubepods`, `libpod`,
    `docker`, `lxc`). Kubernetes is tested first because its containers carry Docker markers
    too. A path that names a container runtime (`containerd`, `crio`) without saying which gives
    `"unknown"`. A process in a private cgroup namespace may show none of the path words, in
    which case the marker files decide.

    :param proc_root: The `/proc` directory.
    :param filesystem_root: The directory holding `.dockerenv` and `run/.containerenv`.
    :param environment: The environment variables, `os.environ` by default.
    :returns: `"docker"`, `"podman"`, `"kubernetes"`, `"lxc"`, `"unknown"`, or `None` outside a
        container.
    """
    env = os.environ if environment is None else environment
    paths = (
        (_read_text(path=proc_root / "1" / "cgroup") or "")
        + " "
        + (_read_text(path=proc_root / "self" / "cgroup") or "")
    ).lower()
    found: set[str] = set()
    if env.get("KUBERNETES_SERVICE_HOST"):
        found.add("kubernetes")
    if (filesystem_root / "run" / ".containerenv").exists():
        found.add("podman")
    if (filesystem_root / ".dockerenv").exists():
        found.add("docker")
    for name, words in _CONTAINER_MARKERS:
        if any(word in paths for word in words):
            found.add(name)
    for name, _ in _CONTAINER_MARKERS:
        if name in found:
            return name
    return None


def detect_system_info(
    *,
    proc_root: Path = PROC_ROOT,
    cgroup_root: Path = CGROUP_ROOT,
    filesystem_root: Path = FILESYSTEM_ROOT,
    environment: typing.Mapping[str, str] | None = None,
) -> SystemInfo:
    """
    Ask the machine for its cores, memory and container limits.

    `psutil.virtual_memory()` reports the host's memory inside a container, so the container's
    limit is kept beside it and `available_memory` holds the larger down. Without cgroups
    (macOS, Windows) the container fields stay `None`.

    :param proc_root: The `/proc` directory.
    :param cgroup_root: The cgroup mount directory.
    :param filesystem_root: The directory holding the container marker files.
    :param environment: The environment variables, `os.environ` by default.
    :returns: The system information, with the container fields `None` where there is no limit.
    """
    affinity: int | None = None
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError):
            affinity = len(os.sched_getaffinity(0))

    memory = psutil.virtual_memory()
    limit, usage = read_cgroup_memory(proc_root=proc_root, cgroup_root=cgroup_root)
    info = SystemInfo(
        logical_core_count=os.cpu_count() or 1,
        physical_core_count=psutil.cpu_count(logical=False) or None,
        affinity_core_count=affinity,
        cpuset_core_count=read_cpuset_core_count(proc_root=proc_root, cgroup_root=cgroup_root),
        cgroup_cpu_limit=read_cgroup_cpu_limit(proc_root=proc_root, cgroup_root=cgroup_root),
        memory_available=int(memory.available),
        memory_total=int(memory.total),
        cgroup_memory_limit=limit,
        cgroup_memory_usage=usage,
        container=detect_container(
            proc_root=proc_root, filesystem_root=filesystem_root, environment=environment
        ),
        platform=sys.platform,
    )
    logger.debug(
        "System: %d logical cores (%s physical, affinity %s, cpuset %s, cpu limit %s), memory %d available of "
        "%d total (container limit %s, in use %s), container %s, platform %s.",
        info.logical_core_count,
        info.physical_core_count,
        info.affinity_core_count,
        info.cpuset_core_count,
        info.cgroup_cpu_limit,
        info.memory_available,
        info.memory_total,
        info.cgroup_memory_limit,
        info.cgroup_memory_usage,
        info.container,
        info.platform,
    )
    return info


def available_core_count(*, info: SystemInfo, use_logical_cores: Boolean = False) -> int:
    """
    Cores the ensemble may use.

    The smallest of the physical core count, the CPU affinity and the cpuset size, then held down
    by the container's CPU quota. A fractional quota is rounded up (as the JVM does), so 1.5 cores
    gives 2, but never above the other counts; the result is at least one. The affinity and the
    cpuset count logical cores, and nothing here says which of them share a physical one.

    :param info: What the machine reports.
    :param use_logical_cores: Count the logical cores instead of the physical ones. The logical
        count is also used when the physical one is unknown.
    :returns: At least one.
    """
    count = info.logical_core_count
    if info.physical_core_count is not None and not use_logical_cores:
        count = min(count, info.physical_core_count)
    if info.affinity_core_count is not None:
        count = min(count, info.affinity_core_count)
    if info.cpuset_core_count is not None:
        count = min(count, info.cpuset_core_count)
    if info.cgroup_cpu_limit is not None:
        count = min(count, math.ceil(round(info.cgroup_cpu_limit, 6)))
    return max(1, int(count))


def available_memory(*, info: SystemInfo) -> int:
    """
    Bytes the ensemble may use: what the system has free, held down by the container's limit
    minus what the container already uses (page cache excluded). The system's figure is the
    host's inside a container, so it is never trusted above the container's room.

    :param info: What the machine reports.
    :returns: Bytes, never negative.
    """
    available = info.memory_available
    if info.cgroup_memory_limit is not None:
        room = info.cgroup_memory_limit - (info.cgroup_memory_usage or 0)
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
    A thread count given in the request is used as given.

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


def _smallest(*values: int | None) -> int | None:
    present = [value for value in values if value is not None]
    return min(present) if present else None


def _read_stat_value(*, path: Path, key: str) -> int | None:
    text = _read_text(path=path)
    if text is None:
        return None
    for line in text.splitlines():
        name, _, value = line.partition(" ")
        if name == key:
            return _parse_integer(value.strip())
    return None


def _count_cpu_list(text: str | None) -> int | None:
    """Count the cores in a list such as `0-3,8,10-11`."""
    if not text:
        return None
    count = 0
    for part in text.split(","):
        first, _, last = part.strip().partition("-")
        start, stop = _parse_integer(first), _parse_integer(last or first)
        if start is None or stop is None or stop < start:
            return None
        count += stop - start + 1
    return count


def _read_cgroup_entries(*, proc_root: Path) -> list[tuple[tuple[str, ...], str]]:
    """Read `proc_root/self/cgroup` as `(controllers, path)`, the v2 line having no controllers."""
    entries: list[tuple[tuple[str, ...], str]] = []
    for line in (_read_text(path=proc_root / "self" / "cgroup") or "").splitlines():
        _, _, rest = line.partition(":")
        controllers, _, path = rest.partition(":")
        entries.append((tuple(name for name in controllers.split(",") if name), path))
    return entries


def _controller_levels(
    *, controller: str, proc_root: Path, cgroup_root: Path
) -> tuple[bool, list[Path]]:
    """
    Find the cgroup directories to read for a controller, from the process's own up to the root.

    :returns: Whether the hierarchy is v2, and the directories, own level first. When the
        process's cgroup path is not below the mount (a private cgroup namespace, or v1 inside
        Docker) the mount directory itself is the only level.
    """
    entries = _read_cgroup_entries(proc_root=proc_root)
    if (cgroup_root / "cgroup.controllers").exists():
        base = cgroup_root
        path = next((path for controllers, path in entries if not controllers), "/")
        is_v2 = True
    else:
        is_v2 = False
        base, path = cgroup_root / controller, "/"
        for controllers, entry_path in entries:
            if controller in controllers:
                joined = cgroup_root / ",".join(controllers)
                base = joined if joined.is_dir() else base
                path = entry_path
                break
    parts = [part for part in path.split("/") if part not in ("", ".", "..")]
    if not (base.joinpath(*parts)).is_dir():
        return is_v2, [base]
    return is_v2, [base.joinpath(*parts[:depth]) for depth in range(len(parts), -1, -1)]


def _parse_limit(text: str | None) -> int | None:
    value = _parse_integer(text)
    if value is None or value <= 0 or value >= _UNLIMITED_CGROUP_BYTES:
        return None
    return value
