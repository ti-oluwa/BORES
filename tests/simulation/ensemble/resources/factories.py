"""Made-up machines and control group trees for the tests of the resources."""

from pathlib import Path

from bores.simulation.ensemble.resources.system import SystemInfo

GIB = 1024**3


def make_info(**changes: object) -> SystemInfo:
    values: dict = {
        "logical_core_count": 8,
        "memory_available": 10 * GIB,
        "memory_total": 16 * GIB,
    }
    values.update(changes)
    return SystemInfo(**values)


def write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def write_many(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        write(root, name, text)


def make_v2(tmp_path: Path, own_path: str, files: dict[str, str]) -> tuple[Path, Path]:
    """A fake `/proc` and v2 cgroup mount; `files` are relative to the mount."""
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    write(proc, "self/cgroup", f"0::{own_path}\n")
    write(cgroup, "cgroup.controllers", "cpu memory")
    write_many(cgroup, files)
    return proc, cgroup


def make_v1(tmp_path: Path, own_path: str, files: dict[str, str]) -> tuple[Path, Path]:
    """A fake `/proc` and v1 mounts (`cpu,cpuacct`, `memory`, `cpuset`)."""
    proc, cgroup = tmp_path / "proc", tmp_path / "cgroup"
    write(
        proc,
        "self/cgroup",
        f"4:cpu,cpuacct:{own_path}\n3:memory:{own_path}\n2:cpuset:{own_path}\n1:name=systemd:/\n",
    )
    write_many(cgroup, files)
    return proc, cgroup
