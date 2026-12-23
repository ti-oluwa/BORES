"""Tests for `bores.simulation.resources`."""

import os
from pathlib import Path

import pytest

from bores.errors import ValidationError
from bores.simulation.resources import (
    MEBIBYTE,
    WORKER_MEMORY_FLOOR,
    SystemFacts,
    available_core_count,
    available_memory,
    detect_system_facts,
    estimate_member_memory,
    memory_allows_launch,
    plan_execution,
    read_cgroup_cpu_limit,
    read_cgroup_memory,
    set_numba_thread_count,
    thread_budget_environment,
)

GIB = 1024**3


def make_facts(**changes: object) -> SystemFacts:
    values: dict = {
        "logical_core_count": 8,
        "memory_available": 10 * GIB,
        "memory_total": 16 * GIB,
    }
    values.update(changes)
    return SystemFacts(**values)


def write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


class TestReadCgroupCpuLimit:
    """The container CPU limit is read from cgroup v2 or v1 files."""

    @pytest.mark.parametrize(
        ("files", "expected"),
        [
            ({"cpu.max": "200000 100000\n"}, 2.0),
            ({"cpu.max": "50000 100000\n"}, 0.5),
            ({"cpu.max": "max 100000\n"}, None),
            ({"cpu/cpu.cfs_quota_us": "300000", "cpu/cpu.cfs_period_us": "100000"}, 3.0),
            ({"cpu/cpu.cfs_quota_us": "-1", "cpu/cpu.cfs_period_us": "100000"}, None),
            ({"cpu.max": "garbage"}, None),
            ({}, None),
        ],
    )
    def test_the_limit_is_quota_over_period(
        self, tmp_path: Path, files: dict[str, str], expected: float | None
    ) -> None:
        for name, text in files.items():
            write(tmp_path, name, text)
        assert read_cgroup_cpu_limit(root=tmp_path) == expected


class TestReadCgroupMemory:
    """The container memory limit and use are read from cgroup v2 or v1 files."""

    @pytest.mark.parametrize(
        ("files", "expected"),
        [
            ({"memory.max": "1073741824\n", "memory.current": "1048576\n"}, (GIB, MEBIBYTE)),
            ({"memory.max": "max\n", "memory.current": "5\n"}, (None, 5)),
            (
                {
                    "memory/memory.limit_in_bytes": str(2 * GIB),
                    "memory/memory.usage_in_bytes": "7",
                },
                (2 * GIB, 7),
            ),
            ({"memory/memory.limit_in_bytes": "9223372036854771712"}, (None, None)),
            ({}, (None, None)),
        ],
    )
    def test_limit_and_use_come_from_the_files(
        self, tmp_path: Path, files: dict[str, str], expected: tuple
    ) -> None:
        for name, text in files.items():
            write(tmp_path, name, text)
        assert read_cgroup_memory(root=tmp_path) == expected


class TestDetectSystemFacts:
    """The real machine gives plausible facts."""

    def test_the_facts_are_positive_and_use_the_given_cgroup_root(self, tmp_path: Path) -> None:
        write(tmp_path, "cpu.max", "100000 100000")
        write(tmp_path, "memory.max", str(GIB))
        facts = detect_system_facts(cgroup_root=tmp_path)
        assert facts.logical_core_count >= 1
        assert facts.memory_available > 0
        assert facts.memory_total >= facts.memory_available
        assert facts.cgroup_cpu_limit == 1.0
        assert facts.cgroup_memory_limit == GIB
        assert available_core_count(facts=facts) == 1


class TestAvailableCoreCount:
    """The core count is the smallest of the logical count, affinity and container limit."""

    @pytest.mark.parametrize(
        ("changes", "expected"),
        [
            ({}, 8),
            ({"affinity_core_count": 4}, 4),
            ({"cgroup_cpu_limit": 2.5}, 2),
            ({"affinity_core_count": 4, "cgroup_cpu_limit": 6.0}, 4),
            ({"cgroup_cpu_limit": 0.4}, 1),
            ({"affinity_core_count": 16}, 8),
        ],
    )
    def test_the_smallest_limit_wins_and_is_at_least_one(
        self, changes: dict, expected: int
    ) -> None:
        assert available_core_count(facts=make_facts(**changes)) == expected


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
        assert available_memory(facts=make_facts(**changes)) == expected


class TestEstimateMemberMemory:
    """A member needs a worker's floor plus workspace per cell."""

    def test_no_cells_costs_the_floor(self) -> None:
        assert estimate_member_memory(cell_count=0) == WORKER_MEMORY_FLOOR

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
            member_count=100, facts=make_facts(), cell_counts=[100_000], member_memory=GIB // 4
        )
        assert (plan.worker_count, plan.thread_count) == (8, 1)
        assert plan.limited_by == "cores"

    def test_few_members_leave_threads_for_each_worker(self) -> None:
        plan = plan_execution(member_count=2, facts=make_facts(), cell_counts=[100_000])
        assert (plan.worker_count, plan.thread_count) == (2, 4)
        assert plan.limited_by == "members"

    def test_small_cases_get_one_thread(self) -> None:
        plan = plan_execution(member_count=2, facts=make_facts(), cell_counts=[300, 4096])
        assert plan.thread_count == 1

    def test_memory_caps_the_workers(self) -> None:
        plan = plan_execution(
            member_count=100,
            facts=make_facts(),
            member_memory=GIB,
            memory_budget=3 * GIB + 1,
        )
        assert plan.worker_count == 3
        assert plan.limited_by == "memory"

    def test_the_default_budget_is_most_of_the_available_memory(self) -> None:
        plan = plan_execution(member_count=1, facts=make_facts(cgroup_memory_limit=5 * GIB))
        assert plan.memory_budget == int(5 * GIB * 0.8)

    def test_at_least_one_worker_runs_even_if_a_member_exceeds_the_budget(self) -> None:
        plan = plan_execution(
            member_count=5, facts=make_facts(), member_memory=GIB, memory_budget=1
        )
        assert plan.worker_count == 1

    def test_a_requested_count_is_used_and_threads_follow(self) -> None:
        plan = plan_execution(
            member_count=50,
            facts=make_facts(),
            cell_counts=[10**6],
            worker_count=2,
            member_memory=GIB // 4,
        )
        assert (plan.worker_count, plan.thread_count) == (2, 4)
        assert plan.limited_by == "request"

    def test_a_requested_thread_count_is_kept(self) -> None:
        plan = plan_execution(
            member_count=50, facts=make_facts(), cell_counts=[10], thread_count=3
        )
        assert plan.thread_count == 3

    def test_windows_caps_the_workers(self) -> None:
        facts = make_facts(logical_core_count=128, platform="win32", memory_available=1000 * GIB)
        plan = plan_execution(member_count=500, facts=facts, member_memory=1)
        assert plan.worker_count == 30
        assert plan.limited_by == "platform"

    @pytest.mark.parametrize(
        "arguments",
        [{"worker_count": 0}, {"thread_count": 0}, {"memory_budget": 0}, {"member_count": -1}],
    )
    def test_nonsense_counts_are_refused(self, arguments: dict) -> None:
        arguments = {"member_count": 1, **arguments}
        with pytest.raises(ValidationError):
            plan_execution(facts=make_facts(), **arguments)

    @pytest.mark.parametrize("cores", [1, 2, 6, 16])
    def test_automatic_workers_times_threads_never_exceed_cores(self, cores: int) -> None:
        for members in (1, 3, 40):
            plan = plan_execution(
                member_count=members,
                facts=make_facts(logical_core_count=cores),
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
