"""Tests for `bores.simulation.case.memory`."""

import sys

import pytest

import bores.simulation.case.memory as memory
import bores.simulation.case.run as case_run
from bores.constants import Constants
from bores.errors import CaseLoadError, MemoryLimitError
from bores.simulation.case.deck import load_case
from bores.simulation.case.memory import (
    MEBIBYTE,
    estimate_memory,
    resolve_memory_limit,
)
from bores.simulation.case.run import run_case
from bores.simulation.ensemble.resources import cgroups
from bores.simulation.runspec.options.memory import MemoryOptions
from tests.factories import SPE1_DECK
from tests.simulation.factories import build_case
from tests.solvers.factories import make_tiny_case


def estimate_of(name: str) -> memory.MemoryEstimate:
    case, _, _ = make_tiny_case(name=name)
    return estimate_memory(case=case, runspec=case.runspec)


class TestEstimateMemory:
    def test_total_is_the_sum_of_its_components(self):
        estimate = estimate_of("three_phase")
        parts = (
            estimate.code
            + estimate.cell_arrays
            + estimate.reservoir
            + estimate.grid
            + estimate.topology
            + estimate.jacobian
            + estimate.linear_solver
            + estimate.wells
            + estimate.history
        )
        assert estimate.total == parts

    def test_a_cell_takes_more_memory_for_each_component_it_balances(self):
        two = estimate_of("dead_oil_water")
        three = estimate_of("three_phase")
        assert (two.components, three.components) == (2, 3)
        assert two.cell_arrays / two.active_cells < three.cell_arrays / three.active_cells
        assert two.linear_solver / two.active_cells < three.linear_solver / three.active_cells

    def test_more_cells_take_more_memory_in_every_part_that_follows_the_cells(self):
        small = estimate_of("three_phase")
        large = estimate_of("layered_five_spot")
        assert large.active_cells != small.active_cells
        bigger, smaller = (
            (large, small) if large.active_cells > small.active_cells else (small, large)
        )
        for part in ("cell_arrays", "reservoir", "topology", "jacobian", "linear_solver"):
            assert getattr(bigger, part) > getattr(smaller, part)


class TestResolveMemoryLimit:
    def test_the_fraction_applies_to_what_the_process_holds_and_what_is_free(self, monkeypatch):
        monkeypatch.setattr(memory, "read_process_rss", lambda: 100.0)
        monkeypatch.setattr(memory, "read_available_memory", lambda: 900 * MEBIBYTE)
        limit = resolve_memory_limit(options=MemoryOptions(memory_fraction=0.5))
        assert limit is not None
        assert limit.limit == 500 * MEBIBYTE
        assert limit.source == "memory_fraction"

    def test_the_smaller_of_the_absolute_limit_and_the_fraction_wins(self, monkeypatch):
        monkeypatch.setattr(memory, "read_process_rss", lambda: 100.0)
        monkeypatch.setattr(memory, "read_available_memory", lambda: 900 * MEBIBYTE)
        limit = resolve_memory_limit(
            options=MemoryOptions(maximum_memory=300 * MEBIBYTE, memory_fraction=0.5)
        )
        assert limit is not None
        assert (limit.limit, limit.source) == (300 * MEBIBYTE, "maximum_memory")

    def test_only_the_absolute_limit_applies_where_the_available_memory_is_unknown(
        self, monkeypatch
    ):
        monkeypatch.setattr(memory, "read_available_memory", lambda: None)
        assert resolve_memory_limit(options=MemoryOptions()) is None
        limit = resolve_memory_limit(options=MemoryOptions(maximum_memory=2**30))
        assert limit is not None
        assert limit.limit == 2**30

    def test_no_limit_is_resolved_when_the_check_is_off(self, monkeypatch):
        monkeypatch.setattr(memory, "read_available_memory", lambda: 2**40)
        assert resolve_memory_limit(options=MemoryOptions(limit_memory=False)) is None


class TestReserve:
    def test_a_run_stops_when_the_system_is_down_to_the_reserve_it_keeps_free(self, monkeypatch):
        readings = iter([2**34])
        monkeypatch.setattr(memory, "read_available_memory", lambda: next(readings, MEBIBYTE))
        constants = Constants()
        constants.MEMORY_CHECK_INTERVAL = 2
        case = build_case(days=200.0).update(
            runspec=lambda runspec: runspec.update(constants=constants)
        )
        with pytest.raises(MemoryLimitError, match="free on the system") as caught:
            list(run_case(case))
        assert caught.value.step == 2

    def test_a_reserve_of_zero_is_no_check(self, monkeypatch):
        monkeypatch.setattr(memory, "read_available_memory", lambda: 2**34)
        limit = resolve_memory_limit(options=MemoryOptions(minimum_free_memory=0))
        assert limit is not None
        assert limit.reserve == 0

    def test_a_limit_from_outside_the_run_spec_holds_the_run(self):
        case = build_case()
        with pytest.raises(MemoryLimitError, match="memory_limit"):
            list(run_case(case, memory_limit=MEBIBYTE))


def raise_unreadable() -> None:
    raise OSError("unreadable")


class TestMemoryThatCannotBeRead:
    """Windows and macOS are only simulated here, through `sys.platform`."""

    @pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
    @pytest.mark.parametrize("reader", [lambda: None, raise_unreadable])
    def test_the_run_goes_on_without_the_check(self, monkeypatch, platform, reader):
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(memory, "read_process_rss", reader)
        monkeypatch.setattr(memory.psutil, "virtual_memory", reader)
        case = build_case()
        list(run_case(case))
        assert case.summary is not None

    @pytest.mark.parametrize("platform", ["win32", "darwin"])
    def test_control_groups_are_read_on_linux_alone(self, monkeypatch, platform):
        def find() -> None:
            raise AssertionError("control groups were read")

        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(cgroups, "find_memory_levels", find)
        monkeypatch.setattr(memory, "_memory_levels", None)
        assert memory.read_available_memory() is not None


class TestMemoryLimitOfALoad:
    def test_a_deck_too_large_for_the_limit_is_refused_before_its_grid_is_built(self, tmp_path):
        path = tmp_path / "big.DATA"
        path.write_text(
            "RUNSPEC\nTITLE\n big\nFIELD\nDIMENS\n 1000 1000 100 /\n", encoding="utf-8"
        )
        with pytest.raises(MemoryLimitError, match="100,000,000 cells"):
            load_case(path)

    def test_a_deck_can_be_given_as_a_path(self, tmp_path):
        # A deck read from a path is read as ASCII, which the comments of SPE1 are not
        path = tmp_path / "SPE1CASE1.DATA"
        path.write_text(SPE1_DECK.read_bytes().decode("ascii", "ignore"), encoding="ascii")
        case = load_case(str(path), temperature=200.0)
        assert case.model.reservoir.grid.n_cells == 300

    def test_something_that_is_not_a_deck_is_refused_by_name(self):
        with pytest.raises(CaseLoadError, match="int"):
            load_case(3)  # type: ignore[arg-type]


class TestMemoryLimitOfARun:
    def test_a_run_over_its_limit_is_refused_before_the_workspace_is_built(self, monkeypatch):
        def refuse_to_build(**_: object) -> None:
            raise AssertionError("The workspace was built")

        monkeypatch.setattr(case_run, "build_solver_workspace", refuse_to_build)
        case = build_case().update(
            runspec=lambda runspec: runspec.update(
                memory_options=MemoryOptions(maximum_memory=MEBIBYTE)
            )
        )
        with pytest.raises(MemoryLimitError, match="Jacobian") as caught:
            list(run_case(case))
        assert "maximum_memory" in str(caught.value)
        assert caught.value.step is None

    def test_a_run_whose_process_grows_past_the_limit_stops_with_the_step_it_reached(
        self, monkeypatch
    ):
        readings = iter([100.0])
        # The limit and the guard read once each, then the process holds far more than it may
        monkeypatch.setattr(memory, "read_process_rss", lambda: next(readings, 1e9))
        constants = Constants()
        constants.MEMORY_CHECK_INTERVAL = 2
        case = build_case(days=200.0).update(
            runspec=lambda runspec: runspec.update(
                constants=constants, memory_options=MemoryOptions(maximum_memory=10 * 2**30)
            )
        )
        with pytest.raises(MemoryLimitError, match="stopped after 2 steps") as caught:
            list(run_case(case))
        assert (caught.value.step, caught.value.summary.steps) == (2, 2)
        assert caught.value.time > 0
        assert caught.value.summary.stop_reason is not None
