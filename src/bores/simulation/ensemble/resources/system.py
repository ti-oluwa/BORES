"""
The machine an ensemble runs on: its cores, its memory, and the container it may be in.

`detect_system_info` is the one function that asks the real machine. Its directories are arguments,
so a test can point it at a made-up tree.
"""

import contextlib
import logging
import math
import os
import sys
import typing
from pathlib import Path

import attrs
import psutil

from bores.simulation.ensemble.resources.cgroups import (
    CGROUP_ROOT,
    PROC_ROOT,
    read_cgroup_cpu_limit,
    read_cgroup_memory,
    read_cpuset_core_count,
    read_text,
)
from bores.types import Boolean, Integer, Number

__all__ = [
    "SystemInfo",
    "available_core_count",
    "available_memory",
    "detect_container",
    "detect_system_info",
]

logger = logging.getLogger(__name__)

FILESYSTEM_ROOT = Path("/")
"""The directory the container marker files (`.dockerenv`, `run/.containerenv`) sit in."""

_CONTAINER_MARKERS = (
    ("kubernetes", ("kubepods",)),
    ("podman", ("libpod",)),
    ("docker", ("docker",)),
    ("lxc", ("lxc",)),
    ("unknown", ("containerd", "crio", "cri-", "garden", "buildah")),
)
"""Container name and the cgroup path words that give it away, most specific first."""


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
        (read_text(path=proc_root / "1" / "cgroup") or "")
        + " "
        + (read_text(path=proc_root / "self" / "cgroup") or "")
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
