"""Tests for `bores.simulation.ensemble.resources.system`."""

import os
from pathlib import Path

import pytest

from bores.simulation.ensemble.resources import system
from bores.simulation.ensemble.resources.system import (
    available_core_count,
    available_memory,
    detect_container,
    detect_system_info,
)
from tests.simulation.ensemble.resources.factories import GIB, make_info, make_v2, write


class TestDetectContainer:
    """The container kind comes from the environment, marker files and cgroup path words."""

    @pytest.mark.parametrize(
        ("cgroup_text", "marker", "environment", "expected"),
        [
            ("0::/\n", None, {}, None),
            ("0::/user.slice/user-1000.slice/session-2.scope\n", None, {}, None),
            ("0::/\n", ".dockerenv", {}, "docker"),
            ("0::/system.slice/docker-abc.scope\n", None, {}, "docker"),
            ("12:memory:/docker/abc\n", None, {}, "docker"),
            ("0::/\n", "run/.containerenv", {}, "podman"),
            ("0::/user.slice/libpod-abc.scope\n", None, {}, "podman"),
            ("0::/kubepods/burstable/pod1/abc\n", None, {}, "kubernetes"),
            ("0::/\n", ".dockerenv", {"KUBERNETES_SERVICE_HOST": "10.0.0.1"}, "kubernetes"),
            ("0::/\n", None, {"KUBERNETES_SERVICE_HOST": "10.0.0.1"}, "kubernetes"),
            ("0::/lxc.payload.c1/init.scope\n", None, {}, "lxc"),
            ("0::/system.slice/cri-containerd-abc.scope\n", None, {}, "unknown"),
            ("0::/crio-abc\n", None, {}, "unknown"),
        ],
    )
    def test_each_marker_names_its_container(
        self,
        tmp_path: Path,
        cgroup_text: str,
        marker: str | None,
        environment: dict[str, str],
        expected: str | None,
    ) -> None:
        write(tmp_path, "proc/1/cgroup", cgroup_text)
        write(tmp_path, "proc/self/cgroup", cgroup_text)
        if marker is not None:
            write(tmp_path, f"root/{marker}", "")
        assert (
            detect_container(
                proc_root=tmp_path / "proc",
                filesystem_root=tmp_path / "root",
                environment=environment,
            )
            == expected
        )

    def test_missing_files_mean_no_container(self, tmp_path: Path) -> None:
        assert (
            detect_container(proc_root=tmp_path, filesystem_root=tmp_path, environment={}) is None
        )


class TestDetectSystemInfo:
    """The machine gives plausible information, read from the given trees."""

    def test_the_information_is_positive_and_uses_the_given_trees(self, tmp_path: Path) -> None:
        proc, cgroup = make_v2(
            tmp_path,
            "/",
            {"cpu.max": "100000 100000", "memory.max": str(GIB), "cpuset.cpus.effective": "0"},
        )
        info = detect_system_info(
            proc_root=proc, cgroup_root=cgroup, filesystem_root=tmp_path, environment={}
        )
        assert info.logical_core_count >= 1
        assert info.memory_available > 0
        assert info.cgroup_cpu_limit == 1.0
        assert info.cgroup_memory_limit == GIB
        assert info.cpuset_core_count == 1
        assert info.container is None
        assert available_core_count(info=info) == 1

    def test_a_host_with_no_limits_has_empty_container_fields(self, tmp_path: Path) -> None:
        info = detect_system_info(
            proc_root=tmp_path / "p",
            cgroup_root=tmp_path / "c",
            filesystem_root=tmp_path,
            environment={},
        )
        assert info.cgroup_cpu_limit is None
        assert info.cgroup_memory_limit is None
        assert info.cpuset_core_count is None
        assert info.container is None

    @pytest.mark.parametrize("platform", ["win32", "darwin"])
    def test_a_system_without_proc_cgroups_or_affinity_gives_its_cores_and_memory(
        self, platform: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(system.sys, "platform", platform)
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
        info = detect_system_info(
            proc_root=tmp_path / "p",
            cgroup_root=tmp_path / "c",
            filesystem_root=tmp_path,
            environment={},
        )
        assert info.platform == platform
        assert info.affinity_core_count is None
        assert 1 <= available_core_count(info=info) <= info.logical_core_count
        assert available_memory(info=info) == info.memory_available > 0

    def test_the_detection_is_logged_at_debug(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("DEBUG", logger="bores.simulation.ensemble.resources"):
            detect_system_info(
                proc_root=tmp_path, cgroup_root=tmp_path, filesystem_root=tmp_path, environment={}
            )
        assert any("logical cores" in record.getMessage() for record in caplog.records)


class TestAvailableCoreCount:
    """The core count is the smallest of the logical count, affinity, cpuset and container quota rounded up."""

    @pytest.mark.parametrize(
        ("changes", "expected"),
        [
            ({}, 8),
            ({"affinity_core_count": 4}, 4),
            ({"cgroup_cpu_limit": 2.5}, 3),
            ({"cgroup_cpu_limit": 1.5}, 2),
            ({"cgroup_cpu_limit": 2.0}, 2),
            ({"cgroup_cpu_limit": 20.0}, 8),
            ({"cpuset_core_count": 3}, 3),
            ({"cpuset_core_count": 3, "cgroup_cpu_limit": 1.2}, 2),
            ({"affinity_core_count": 4, "cgroup_cpu_limit": 6.0}, 4),
            ({"cgroup_cpu_limit": 0.4}, 1),
            ({"affinity_core_count": 16}, 8),
        ],
    )
    def test_the_smallest_limit_wins_and_is_at_least_one(
        self, changes: dict, expected: int
    ) -> None:
        assert available_core_count(info=make_info(**changes)) == expected

    @pytest.mark.parametrize(
        ("changes", "expected"),
        [
            ({"physical_core_count": 4}, 4),
            ({"physical_core_count": None}, 8),
            ({"physical_core_count": 4, "affinity_core_count": 2}, 2),
            ({"physical_core_count": 4, "affinity_core_count": 6}, 4),
            ({"physical_core_count": 4, "cgroup_cpu_limit": 1.5}, 2),
            ({"physical_core_count": 4, "cgroup_cpu_limit": 6.0}, 4),
        ],
    )
    def test_physical_cores_hold_down_the_logical_ones_where_they_are_known(
        self, changes: dict, expected: int
    ) -> None:
        assert available_core_count(info=make_info(**changes)) == expected

    def test_logical_cores_are_counted_when_asked_for(self) -> None:
        info = make_info(physical_core_count=4)
        assert available_core_count(info=info, use_logical_cores=True) == 8


class TestAvailableMemory:
    """Container room holds down the memory the system reports free."""

    @pytest.mark.parametrize(
        ("changes", "expected"),
        [
            ({}, 10 * GIB),
            ({"cgroup_memory_limit": 4 * GIB}, 4 * GIB),
            ({"cgroup_memory_limit": 4 * GIB, "cgroup_memory_usage": 3 * GIB}, GIB),
            ({"cgroup_memory_limit": 20 * GIB}, 10 * GIB),
            ({"cgroup_memory_limit": GIB, "cgroup_memory_usage": 2 * GIB}, 0),
        ],
    )
    def test_the_smaller_of_system_and_container_room_is_used(
        self, changes: dict, expected: int
    ) -> None:
        assert available_memory(info=make_info(**changes)) == expected
