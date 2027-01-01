"""
What Linux control groups say about the cores and the memory a container may use.

The readers take directories (`proc_root`, `cgroup_root`) as arguments, so a test can point them at
a made-up tree.
"""

import typing
from pathlib import Path

__all__ = [
    "MemoryLevel",
    "find_memory_levels",
    "read_cgroup_cpu_limit",
    "read_cgroup_memory",
    "read_cpuset_core_count",
    "read_level_room",
]

CGROUP_ROOT = Path("/sys/fs/cgroup")
"""Where Linux mounts the control groups. Not a setting: the functions that read it take a root to
read from instead, for tests."""

PROC_ROOT = Path("/proc")
"""Where Linux mounts the process information."""

_UNLIMITED_CGROUP_BYTES = 1 << 60
"""A cgroup v1 limit above this means no limit (the kernel reports a huge page-aligned number)."""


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
            parts = (read_text(path=level / "cpu.max") or "").split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = _parse_integer(parts[0]), _parse_integer(parts[1])
                if quota is not None and period and quota > 0:
                    limits.append(quota / period)
        else:
            quota = _parse_integer(read_text(path=level / "cpu.cfs_quota_us"))
            period = _parse_integer(read_text(path=level / "cpu.cfs_period_us"))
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
                _parse_limit(read_text(path=level / "memory.max")),
                _parse_limit(read_text(path=level / "memory.high")),
            )
            current = _parse_integer(read_text(path=level / "memory.current"))
            inactive = _read_stat_value(path=level / "memory.stat", key="inactive_file")
        else:
            limit = _parse_limit(read_text(path=level / "memory.limit_in_bytes"))
            current = _parse_integer(read_text(path=level / "memory.usage_in_bytes"))
            inactive = _read_stat_value(path=level / "memory.stat", key="total_inactive_file")
        usage = None if current is None else max(0, current - (inactive or 0))
        readings.append((limit, usage))

    limited = [reading for reading in readings if reading[0] is not None]
    if limited:
        return min(limited, key=lambda reading: (reading[0] or 0) - (reading[1] or 0))
    return (None, readings[0][1] if readings else None)


class MemoryLevel(typing.NamedTuple):
    """A control group level with a memory limit, and the files its use is read from."""

    limit: int
    """The limit in bytes."""

    usage_path: Path
    """The file with the bytes in use."""

    statistics_path: Path
    """The file with the statistics, which has the reclaimable page cache."""

    reclaimable_key: str
    """The statistic that counts the page cache the kernel can take back."""


def find_memory_levels(
    *, proc_root: Path = PROC_ROOT, cgroup_root: Path = CGROUP_ROOT
) -> tuple[MemoryLevel, ...]:
    """
    Finds the control group levels that limit the memory of the process. They do not move while it
    runs, so they are found once and read with `read_level_room`, which is far cheaper than
    `read_cgroup_memory`.

    :param proc_root: The `/proc` directory.
    :param cgroup_root: The cgroup mount directory.
    :returns: The levels with a limit, empty where there is none.
    """
    is_v2, levels = _controller_levels(
        controller="memory", proc_root=proc_root, cgroup_root=cgroup_root
    )
    found: list[MemoryLevel] = []
    for level in levels:
        if is_v2:
            limit = _smallest(
                _parse_limit(read_text(path=level / "memory.max")),
                _parse_limit(read_text(path=level / "memory.high")),
            )
            names = ("memory.current", "inactive_file")
        else:
            limit = _parse_limit(read_text(path=level / "memory.limit_in_bytes"))
            names = ("memory.usage_in_bytes", "total_inactive_file")

        if limit is not None:
            found.append(MemoryLevel(limit, level / names[0], level / "memory.stat", names[1]))
    return tuple(found)


def read_level_room(*, level: MemoryLevel) -> int | None:
    """
    Reads what a control group level still has room for.

    :param level: The level.
    :returns: The limit less the use, page cache that can be taken back left out, or `None` where
        the use cannot be read.
    """
    current = _parse_integer(read_text(path=level.usage_path))
    if current is None:
        return None

    inactive = _read_stat_value(path=level.statistics_path, key=level.reclaimable_key)
    return level.limit - max(0, current - (inactive or 0))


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
        count = _count_cpu_list(read_text(path=level / name))
        if count:
            return count
    return None


def read_text(*, path: Path) -> str | None:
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
    text = read_text(path=path)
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
    for line in (read_text(path=proc_root / "self" / "cgroup") or "").splitlines():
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
