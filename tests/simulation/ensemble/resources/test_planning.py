"""Tests for `bores.simulation.ensemble.resources.planning`."""

import os
from pathlib import Path

import pytest

from bores.errors import ValidationError
from bores.simulation.ensemble.resources.planning import (
    MEBIBYTE,
    WORKER_MEMORY_FLOOR,
    SystemInfo,
    available_core_count,
    available_memory,
    detect_container,
    detect_system_info,
    estimate_member_memory,
    memory_allows_launch,
    plan_execution,
    read_cgroup_cpu_limit,
    read_cgroup_memory,
    read_cpuset_core_count,
    set_numba_thread_count,
    thread_budget_environment,
)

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

    def test_the_detection_is_logged_at_debug(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("DEBUG", logger="bores.simulation.ensemble.resources.planning"):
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


class TestEstimateMemberMemory:
    """A member needs a worker's floor plus workspace per cell."""

    def test_no_cells_costs_the_floor(self) -> None:
        assert estimate_member_memory(cell_count=0) == WORKER_MEMORY_FLOOR

    def test_the_floor_and_the_cost_per_cell_can_be_given(self) -> None:
        assert estimate_member_memory(cell_count=10, worker_floor=100, memory_per_cell=3) == 130

    def test_each_cell_adds_workspace(self) -> None:
        small = estimate_member_memory(cell_count=1000)
        large = estimate_member_memory(cell_count=2000)
        assert large - small == estimate_member_memory(cell_count=1000) - WORKER_MEMORY_FLOOR


class TestMemoryAllowsLaunch:
    """A launch needs room in the budget, except for the first member."""

    @pytest.mark.parametrize(
        ("in_use", "member", "budget", "running", "expected"),
        [
            (0, 10, 5, 0, True),
            (4, 1, 5, 1, True),
            (4, 2, 5, 1, False),
            (4, 2, None, 1, True),
        ],
    )
    def test_the_sum_must_fit_unless_nothing_runs(
        self, in_use: int, member: int, budget: int | None, running: int, expected: bool
    ) -> None:
        assert (
            memory_allows_launch(
                memory_in_use=in_use,
                member_memory=member,
                memory_budget=budget,
                running_count=running,
            )
            is expected
        )


class TestPlanExecution:
    """Workers and threads follow the cores, members and memory."""

    def test_workers_default_to_cores_with_one_thread_each(self) -> None:
        plan = plan_execution(
            member_count=100, info=make_info(), cell_counts=[100_000], member_memory=GIB // 4
        )
        assert (plan.worker_count, plan.thread_count) == (8, 1)
        assert plan.limited_by == "cores"

    def test_few_members_leave_threads_for_each_worker(self) -> None:
        plan = plan_execution(member_count=2, info=make_info(), cell_counts=[100_000])
        assert (plan.worker_count, plan.thread_count) == (2, 4)
        assert plan.limited_by == "members"

    def test_small_cases_get_one_thread(self) -> None:
        plan = plan_execution(member_count=2, info=make_info(), cell_counts=[300, 4096])
        assert plan.thread_count == 1

    def test_memory_caps_the_workers(self) -> None:
        plan = plan_execution(
            member_count=100,
            info=make_info(),
            member_memory=GIB,
            memory_budget=3 * GIB + 1,
        )
        assert plan.worker_count == 3
        assert plan.limited_by == "memory"

    def test_the_default_budget_is_most_of_the_available_memory(self) -> None:
        plan = plan_execution(member_count=1, info=make_info(cgroup_memory_limit=5 * GIB))
        assert plan.memory_budget == int(5 * GIB * 0.8)

    @pytest.mark.parametrize(("fraction", "expected"), [(0.5, 2.5), (1.0, 5.0)])
    def test_the_memory_fraction_sets_the_default_budget(
        self, fraction: float, expected: float
    ) -> None:
        plan = plan_execution(
            member_count=1, info=make_info(cgroup_memory_limit=5 * GIB), memory_fraction=fraction
        )
        assert plan.memory_budget == int(expected * GIB)

    @pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
    def test_a_memory_fraction_out_of_range_is_refused(self, fraction: float) -> None:
        with pytest.raises(ValidationError, match="memory_fraction"):
            plan_execution(member_count=1, info=make_info(), memory_fraction=fraction)

    def test_the_serial_row_limit_decides_which_cases_get_one_thread(self) -> None:
        plan = plan_execution(
            member_count=2, info=make_info(), cell_counts=[300, 4096], serial_row_limit=100
        )
        assert plan.thread_count > 1

    def test_the_memory_estimate_follows_the_floor_and_the_cost_per_cell(self) -> None:
        # Room for four members of 1 GiB, or two of 2 GiB
        kwargs = {"member_count": 100, "info": make_info(), "memory_budget": 4 * GIB}
        assert plan_execution(**kwargs, worker_floor=GIB).worker_count == 4
        assert plan_execution(**kwargs, worker_floor=2 * GIB).worker_count == 2
        per_cell = plan_execution(
            **kwargs, cell_counts=[10], worker_floor=GIB, memory_per_cell=GIB // 10
        )
        assert per_cell.worker_count == 2

    def test_at_least_one_worker_runs_even_if_a_member_exceeds_the_budget(self) -> None:
        plan = plan_execution(member_count=5, info=make_info(), member_memory=GIB, memory_budget=1)
        assert plan.worker_count == 1

    def test_a_requested_count_is_used_and_threads_follow(self) -> None:
        plan = plan_execution(
            member_count=50,
            info=make_info(),
            cell_counts=[10**6],
            worker_count=2,
            member_memory=GIB // 4,
        )
        assert (plan.worker_count, plan.thread_count) == (2, 4)
        assert plan.limited_by == "request"

    def test_a_requested_thread_count_is_kept(self) -> None:
        plan = plan_execution(member_count=50, info=make_info(), cell_counts=[10], thread_count=3)
        assert plan.thread_count == 3

    def test_windows_caps_the_workers(self) -> None:
        info = make_info(logical_core_count=128, platform="win32", memory_available=1000 * GIB)
        plan = plan_execution(member_count=500, info=info, member_memory=1)
        assert plan.worker_count == 30
        assert plan.limited_by == "platform"

    @pytest.mark.parametrize(
        "arguments",
        [{"worker_count": 0}, {"thread_count": 0}, {"memory_budget": 0}, {"member_count": -1}],
    )
    def test_nonsense_counts_are_refused(self, arguments: dict) -> None:
        arguments = {"member_count": 1, **arguments}
        with pytest.raises(ValidationError):
            plan_execution(info=make_info(), **arguments)

    @pytest.mark.parametrize(
        ("use_logical_cores", "expected"), [(False, (4, 1, 4)), (True, (8, 1, 8))]
    )
    def test_the_plan_is_made_for_physical_cores_unless_asked_otherwise(
        self, use_logical_cores: bool, expected: tuple[int, int, int]
    ) -> None:
        plan = plan_execution(
            member_count=100,
            info=make_info(physical_core_count=4),
            member_memory=GIB // 4,
            use_logical_cores=use_logical_cores,
        )
        assert (plan.worker_count, plan.thread_count, plan.core_count) == expected

    @pytest.mark.parametrize("cores", [1, 2, 6, 16])
    def test_automatic_workers_times_threads_never_exceed_cores(self, cores: int) -> None:
        for members in (1, 3, 40):
            plan = plan_execution(
                member_count=members,
                info=make_info(logical_core_count=cores),
                cell_counts=[10**6],
            )
            assert plan.worker_count * plan.thread_count <= cores


class TestThreadBudgetEnvironment:
    """The BLAS and OpenMP variables are set around a start and restored."""

    def test_variables_are_set_inside_and_restored_after(self) -> None:
        environment = {"OMP_NUM_THREADS": "9", "KEEP": "1"}
        with thread_budget_environment(thread_count=3, environment=environment):
            assert environment["OMP_NUM_THREADS"] == "3"
            assert environment["OPENBLAS_NUM_THREADS"] == "3"
            assert environment["MKL_NUM_THREADS"] == "3"
        assert environment == {"OMP_NUM_THREADS": "9", "KEEP": "1"}

    def test_variables_are_restored_after_an_error(self) -> None:
        environment: dict[str, str] = {}
        with pytest.raises(RuntimeError):
            with thread_budget_environment(thread_count=2, environment=environment):
                raise RuntimeError("start failed")
        assert environment == {}

    def test_numba_threads_are_never_touched(self) -> None:
        environment: dict[str, str] = {}
        with thread_budget_environment(thread_count=2, environment=environment):
            assert "NUMBA_NUM_THREADS" not in environment

    def test_the_real_environment_is_used_by_default(self) -> None:
        before = os.environ.get("OMP_NUM_THREADS")
        with thread_budget_environment(thread_count=2):
            assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ.get("OMP_NUM_THREADS") == before

    def test_a_thread_count_below_one_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            with thread_budget_environment(thread_count=0, environment={}):
                pass


class TestSetNumbaThreadCount:
    """A worker can lower numba's threads but not raise them past its start-up count."""

    def test_the_count_is_clamped_and_applied(self) -> None:
        import numba

        before = numba.get_num_threads()
        try:
            assert set_numba_thread_count(thread_count=1) == 1
            assert numba.get_num_threads() == 1
            assert set_numba_thread_count(thread_count=10**6) == numba.config.NUMBA_NUM_THREADS
        finally:
            numba.set_num_threads(before)
