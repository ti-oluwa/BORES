"""Tests for `bores.simulation.ensemble.resources.cgroups`."""

from pathlib import Path

import pytest

from bores.simulation.ensemble.resources.cgroups import (
    read_cgroup_cpu_limit,
    read_cgroup_memory,
    read_cpuset_core_count,
)
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from tests.simulation.ensemble.resources.factories import GIB, make_v1, make_v2, write


class TestReadCgroupCpuLimit:
    """The CPU limit is the tightest quota from the process's cgroup up to the root."""

    @pytest.mark.parametrize(
        ("files", "expected"),
        [
            ({"cpu.max": "200000 100000\n"}, 2.0),
            ({"cpu.max": "50000 100000\n"}, 0.5),
            ({"cpu.max": "max 100000\n"}, None),
            ({"cpu.max": "garbage"}, None),
            ({}, None),
        ],
    )
    def test_a_private_v2_namespace_reads_the_mount_root(
        self, tmp_path: Path, files: dict[str, str], expected: float | None
    ) -> None:
        proc, cgroup = make_v2(tmp_path, "/", files)
        assert read_cgroup_cpu_limit(proc_root=proc, cgroup_root=cgroup) == expected

    def test_an_ancestor_with_a_tighter_quota_wins_in_v2(self, tmp_path: Path) -> None:
        proc, cgroup = make_v2(
            tmp_path,
            "/system.slice/job.service",
            {
                "cpu.max": "max 100000",
                "system.slice/cpu.max": "100000 100000",
                "system.slice/job.service/cpu.max": "400000 100000",
            },
        )
        assert read_cgroup_cpu_limit(proc_root=proc, cgroup_root=cgroup) == 1.0

    @pytest.mark.parametrize(
        ("files", "expected"),
        [
            (
                {
                    "cpu,cpuacct/pod/cpu.cfs_quota_us": "300000",
                    "cpu,cpuacct/pod/cpu.cfs_period_us": "100000",
                    "cpu,cpuacct/cpu.cfs_quota_us": "-1",
                    "cpu,cpuacct/cpu.cfs_period_us": "100000",
                },
                3.0,
            ),
            (
                {
                    "cpu,cpuacct/pod/cpu.cfs_quota_us": "-1",
                    "cpu,cpuacct/pod/cpu.cfs_period_us": "100000",
                },
                None,
            ),
            (
                {
                    "cpu,cpuacct/pod/cpu.cfs_quota_us": "-1",
                    "cpu,cpuacct/pod/cpu.cfs_period_us": "100000",
                    "cpu,cpuacct/cpu.cfs_quota_us": "150000",
                    "cpu,cpuacct/cpu.cfs_period_us": "100000",
                },
                1.5,
            ),
        ],
    )
    def test_v1_reads_the_cpu_mount_at_each_level(
        self, tmp_path: Path, files: dict[str, str], expected: float | None
    ) -> None:
        proc, cgroup = make_v1(tmp_path, "/pod", files)
        assert read_cgroup_cpu_limit(proc_root=proc, cgroup_root=cgroup) == expected

    def test_a_missing_proc_falls_back_to_the_mount_root(self, tmp_path: Path) -> None:
        write(tmp_path, "cgroup/cgroup.controllers", "cpu")
        write(tmp_path, "cgroup/cpu.max", "100000 100000")
        assert (
            read_cgroup_cpu_limit(proc_root=tmp_path / "none", cgroup_root=tmp_path / "cgroup")
            == 1.0
        )

    def test_a_path_missing_below_the_mount_reads_the_mount_root(self, tmp_path: Path) -> None:
        """Docker on v1 shows `/docker/<id>` while the mount is already that cgroup."""
        proc, cgroup = make_v1(
            tmp_path,
            "/docker/abc",
            {"cpu/cpu.cfs_quota_us": "200000", "cpu/cpu.cfs_period_us": "100000"},
        )
        assert read_cgroup_cpu_limit(proc_root=proc, cgroup_root=cgroup) == 2.0


class TestReadCgroupMemory:
    """Memory limit and use come from the level with the least room, without page cache."""

    @pytest.mark.parametrize(
        ("files", "expected"),
        [
            ({"memory.max": "1073741824\n", "memory.current": "1048576\n"}, (GIB, MEBIBYTE)),
            ({"memory.max": "max\n", "memory.current": "5\n"}, (None, 5)),
            ({"memory.max": "max\n"}, (None, None)),
            ({}, (None, None)),
            (
                {
                    "memory.max": str(GIB),
                    "memory.current": str(500 * MEBIBYTE),
                    "memory.stat": f"anon 1\ninactive_file {200 * MEBIBYTE}\n",
                },
                (GIB, 300 * MEBIBYTE),
            ),
            (
                {
                    "memory.max": str(GIB),
                    "memory.current": "100",
                    "memory.stat": "inactive_file 900",
                },
                (GIB, 0),
            ),
            (
                {"memory.max": str(2 * GIB), "memory.high": str(GIB), "memory.current": "7"},
                (GIB, 7),
            ),
            ({"memory.max": str(GIB), "memory.high": "max", "memory.current": "7"}, (GIB, 7)),
        ],
    )
    def test_v2_private_namespace(
        self, tmp_path: Path, files: dict[str, str], expected: tuple
    ) -> None:
        proc, cgroup = make_v2(tmp_path, "/", files)
        assert read_cgroup_memory(proc_root=proc, cgroup_root=cgroup) == expected

    def test_the_level_with_the_least_room_wins_in_v2(self, tmp_path: Path) -> None:
        proc, cgroup = make_v2(
            tmp_path,
            "/kubepods/pod1/ctr",
            {
                "kubepods/pod1/ctr/memory.max": "max",
                "kubepods/pod1/ctr/memory.current": str(GIB),
                "kubepods/pod1/memory.max": str(2 * GIB),
                "kubepods/pod1/memory.current": str(GIB + MEBIBYTE),
                "kubepods/memory.max": str(100 * GIB),
                "kubepods/memory.current": str(50 * GIB),
            },
        )
        assert read_cgroup_memory(proc_root=proc, cgroup_root=cgroup) == (2 * GIB, GIB + MEBIBYTE)

    def test_without_any_limit_the_own_levels_use_is_returned(self, tmp_path: Path) -> None:
        proc, cgroup = make_v2(
            tmp_path,
            "/user.slice",
            {
                "memory.max": "max",
                "memory.current": str(9 * GIB),
                "user.slice/memory.max": "max",
                "user.slice/memory.current": str(GIB),
            },
        )
        assert read_cgroup_memory(proc_root=proc, cgroup_root=cgroup) == (None, GIB)

    @pytest.mark.parametrize(
        ("limit", "expected_limit"),
        [(str(2 * GIB), 2 * GIB), ("9223372036854771712", None), ("-1", None)],
    )
    def test_v1_reads_the_memory_mount_and_subtracts_inactive_file(
        self, tmp_path: Path, limit: str, expected_limit: int | None
    ) -> None:
        proc, cgroup = make_v1(
            tmp_path,
            "/pod",
            {
                "memory/pod/memory.limit_in_bytes": limit,
                "memory/pod/memory.usage_in_bytes": str(GIB),
                "memory/pod/memory.stat": f"cache 5\ntotal_inactive_file {GIB // 4}\n",
                "memory/memory.limit_in_bytes": "9223372036854771712",
            },
        )
        assert read_cgroup_memory(proc_root=proc, cgroup_root=cgroup) == (
            expected_limit,
            GIB - GIB // 4,
        )

    def test_v1_ancestor_limit_applies(self, tmp_path: Path) -> None:
        proc, cgroup = make_v1(
            tmp_path,
            "/pod",
            {
                "memory/pod/memory.limit_in_bytes": "9223372036854771712",
                "memory/pod/memory.usage_in_bytes": "10",
                "memory/memory.limit_in_bytes": str(GIB),
                "memory/memory.usage_in_bytes": "20",
            },
        )
        assert read_cgroup_memory(proc_root=proc, cgroup_root=cgroup) == (GIB, 20)


class TestReadCpusetCoreCount:
    """The cpuset size comes from the effective list at the nearest level that has one."""

    @pytest.mark.parametrize(
        ("text", "expected"), [("0-3\n", 4), ("0,2,4-5", 4), ("7", 1), ("", None), ("a-b", None)]
    )
    def test_v2_counts_the_effective_list(
        self, tmp_path: Path, text: str, expected: int | None
    ) -> None:
        proc, cgroup = make_v2(tmp_path, "/a", {"a/cpuset.cpus.effective": text})
        assert read_cpuset_core_count(proc_root=proc, cgroup_root=cgroup) == expected

    def test_an_empty_level_defers_to_its_parent(self, tmp_path: Path) -> None:
        proc, cgroup = make_v2(
            tmp_path, "/a", {"a/cpuset.cpus.effective": "", "cpuset.cpus.effective": "0-1"}
        )
        assert read_cpuset_core_count(proc_root=proc, cgroup_root=cgroup) == 2

    def test_v1_reads_cpuset_cpus(self, tmp_path: Path) -> None:
        proc, cgroup = make_v1(tmp_path, "/a", {"cpuset/a/cpuset.cpus": "0-2"})
        assert read_cpuset_core_count(proc_root=proc, cgroup_root=cgroup) == 3

    def test_no_files_means_no_information(self, tmp_path: Path) -> None:
        proc, cgroup = make_v2(tmp_path, "/", {})
        assert read_cpuset_core_count(proc_root=proc, cgroup_root=cgroup) is None
