"""Tests for the rate searches of `bores.wells.resolution.solve.search`, over a stand-in solve."""

import types
import typing

import numpy as np
import pytest

from bores.types import Boolean, Number
from bores.wells.resolution.solve import search
from bores.wells.resolution.solve.connections import FixedPointResult


def make_result(*, total_rate: Number) -> FixedPointResult:
    """A converged solve that carries `total_rate` as its reservoir-condition oil rate."""
    return FixedPointResult(
        converged=True,
        previous_total_rate=total_rate,
        total_rate=total_rate,
        oil_rate=total_rate,
        water_rate=0.0,
        gas_rate=0.0,
        surface_oil_rate=total_rate,
        surface_water_rate=0.0,
        surface_gas_rate=0.0,
    )


@pytest.fixture(autouse=True)
def run_the_workspace_helpers_in_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """The searches run as Python here, so the helpers that read their stand-in workspace do."""
    for name in ("save_connection_rates", "restore_connection_rates"):
        monkeypatch.setattr(search, name, getattr(search, name).py_func)


def make_workspace() -> types.SimpleNamespace:
    """A well's workspace as far as the rate search reads it: three connection rates."""
    return types.SimpleNamespace(
        connection_oil_rates=np.zeros(2),
        connection_water_rates=np.zeros(2),
        connection_gas_rates=np.zeros(2),
    )


def run_search(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rate_at: typing.Callable[[Number], Number],
    target: Number,
    low: Number,
    high: Number,
    is_injector: Boolean,
    max_bisections: int = 200,
) -> tuple[search.BisectionResult, list[Number]]:
    """
    Runs the uniform rate search over a well whose rate at a reference pressure is `rate_at`,
    and returns what it ended with and the pressures it solved at.
    """
    solved: list[Number] = []
    workspace = make_workspace()

    def solve(*, reference_pressure: Number, **_: typing.Any) -> FixedPointResult:
        solved.append(reference_pressure)
        # A solve leaves its connection rates in the workspace for the next to start from
        workspace.connection_oil_rates[:] = reference_pressure
        return make_result(total_rate=rate_at(reference_pressure))

    monkeypatch.setattr(search, "solve_uniform", solve)
    result = search.bisect_uniform.py_func(
        workspace=workspace,
        relevant_oil=True,
        relevant_water=False,
        relevant_gas=False,
        is_injector=is_injector,
        radial_flow_constant=1.0,
        max_iterations=10,
        tolerance=1e-6,
        target=target,
        low=low,
        high=high,
        reservoir_condition=True,
        max_bisections=max_bisections,
        rate_tolerance=1e-6,
        bracket_closure_tolerance=1e-9,
    )
    return result, solved


class TestRateSearch:
    """The search for the reference pressure that gives a rate target."""

    @pytest.mark.parametrize(
        ("is_injector", "intercept", "slope", "expected"),
        [(True, 2000.0, 100.0, 2250.0), (False, 4500.0, -100.0, 4250.0)],
    )
    def test_a_target_the_rate_passes_through_is_hit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        is_injector: bool,
        intercept: Number,
        slope: Number,
        expected: Number,
    ) -> None:
        result, _ = run_search(
            monkeypatch,
            rate_at=lambda pressure: slope * (pressure - intercept),
            target=25_000.0,
            low=500.0,
            high=6000.0,
            is_injector=is_injector,
        )
        assert result.target_hit
        assert result.bhp == pytest.approx(expected, rel=1e-6)

    def test_a_rate_that_jumps_over_the_target_ends_on_the_side_that_flows_the_right_way(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # An injector whose rate goes from backflow to far above the target at one pressure.
        result, _ = run_search(
            monkeypatch,
            rate_at=lambda pressure: -4.8e5 if pressure < 2500.0 else 9.3e6,
            target=1.28e6,
            low=1000.0,
            high=6000.0,
            is_injector=True,
        )
        assert not result.target_hit
        assert result.result.oil_rate == 9.3e6
        assert result.bhp == pytest.approx(2500.0, rel=1e-8)
        assert result.bhp >= 2500.0

    def test_the_nearest_trial_is_solved_again_from_the_rates_it_left_itself(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seeds: list[tuple[Number, Number]] = []
        workspace = make_workspace()

        def solve(*, reference_pressure: Number, **_: typing.Any) -> FixedPointResult:
            seeds.append((reference_pressure, workspace.connection_oil_rates[0]))
            workspace.connection_oil_rates[:] = reference_pressure
            rate = (
                -4.8e5
                if reference_pressure < 2500.0
                else 9.3e6 - 1e3 * (reference_pressure - 2500.0)
            )
            # The nearest trial is the first above the jump, and the later ones are further off
            return make_result(total_rate=rate)._replace(converged=reference_pressure >= 2500.0)

        monkeypatch.setattr(search, "solve_uniform", solve)
        result = search.bisect_uniform.py_func(
            workspace=workspace,
            relevant_oil=True,
            relevant_water=False,
            relevant_gas=False,
            is_injector=True,
            radial_flow_constant=1.0,
            max_iterations=10,
            tolerance=1e-6,
            target=1.28e6,
            low=1000.0,
            high=6000.0,
            reservoir_condition=True,
            max_bisections=200,
            rate_tolerance=1e-6,
            bracket_closure_tolerance=1e-9,
        )
        last_pressure, seed = seeds[-1]
        assert last_pressure == result.bhp
        assert [pressure for pressure, _ in seeds].count(result.bhp) == 2
        assert result.result.converged
        # It starts from the rates the nearest trial left, not those of the trial before it
        assert seed == result.bhp

    def test_a_search_stops_once_its_bracket_has_closed_on_a_jump(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, solved = run_search(
            monkeypatch,
            rate_at=lambda pressure: -4.8e5 if pressure < 2500.0 else 9.3e6,
            target=1.28e6,
            low=1000.0,
            high=6000.0,
            is_injector=True,
        )
        assert len(solved) < 100

    def test_a_producer_whose_rate_jumps_ends_on_the_side_that_flows_the_right_way(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, _ = run_search(
            monkeypatch,
            rate_at=lambda pressure: 9.3e6 if pressure < 2500.0 else -4.8e5,
            target=1.28e6,
            low=500.0,
            high=6000.0,
            is_injector=False,
        )
        assert not result.target_hit
        assert result.result.oil_rate == 9.3e6
        assert result.bhp < 2500.0

    def test_a_target_beyond_the_rate_at_the_bracket_ends_on_the_nearest_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, _ = run_search(
            monkeypatch,
            rate_at=lambda pressure: 100.0 * (6000.0 - pressure),
            target=1e9,
            low=500.0,
            high=6000.0,
            is_injector=False,
        )
        assert not result.target_hit
        assert result.bhp == pytest.approx(500.0, rel=1e-6)
        assert result.result.oil_rate == pytest.approx(100.0 * (6000.0 - result.bhp))

    def test_the_answer_is_solved_again_when_it_was_not_the_last_trial(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result, solved = run_search(
            monkeypatch,
            rate_at=lambda pressure: -4.8e5 if pressure < 2500.0 else 9.3e6,
            target=1.28e6,
            low=1000.0,
            high=6000.0,
            is_injector=True,
        )
        assert solved[-1] == result.bhp


class TestReferencePressureRange:
    """The reference pressures a rate search has to cover."""

    def test_the_range_is_the_lowest_and_the_highest_cell_pressure_at_the_connections(
        self,
    ) -> None:
        workspace = types.SimpleNamespace(
            connection_fluids=types.SimpleNamespace(pressures=np.array([3100.0, 3000.0, 3050.0]))
        )
        lowest, highest = search.get_reference_pressure_range.py_func(
            workspace=typing.cast("typing.Any", workspace)
        )
        assert (lowest, highest) == (3000.0, 3100.0)
