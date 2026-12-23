"""Tests for `bores.simulation.ensemble.resources.planning`."""

import pytest

from bores.errors import ValidationError
from bores.simulation.ensemble.resources.planning import (
    WINDOWS_WORKER_LIMIT,
    WORKER_MEMORY_FLOOR,
    estimate_member_memory,
    memory_allows_launch,
    plan_execution,
)
from tests.simulation.ensemble.resources.factories import GIB, make_info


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

    @pytest.mark.parametrize(("threads", "workers"), [(4, 2), (3, 2), (8, 1), (100, 1)], ids=str)
    def test_a_requested_thread_count_alone_leaves_fewer_workers(
        self, threads: int, workers: int
    ) -> None:
        plan = plan_execution(
            member_count=50, info=make_info(), member_memory=GIB // 4, thread_count=threads
        )
        assert (plan.worker_count, plan.thread_count) == (workers, threads)
        assert plan.limited_by == "cores"

    def test_both_counts_are_used_as_requested(self) -> None:
        plan = plan_execution(
            member_count=50,
            info=make_info(),
            member_memory=GIB // 4,
            worker_count=6,
            thread_count=4,
        )
        assert (plan.worker_count, plan.thread_count) == (6, 4)

    def test_windows_caps_the_workers(self) -> None:
        info = make_info(logical_core_count=128, platform="win32", memory_available=1000 * GIB)
        plan = plan_execution(member_count=500, info=info, member_memory=1)
        assert plan.worker_count == WINDOWS_WORKER_LIMIT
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
