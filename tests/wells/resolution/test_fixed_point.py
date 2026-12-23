"""Tests for `bores.wells.resolution.fixed_point`."""

import types
import typing

import numpy as np
import pytest

from bores.types import Boolean, Number
from bores.wells.resolution import fixed_point
from bores.wells.resolution.fixed_point import FixedPointResult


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
        monkeypatch.setattr(fixed_point, name, getattr(fixed_point, name).py_func)


def make_workspace() -> types.SimpleNamespace:
    """A well's workspace as far as the rate search reads it: three connection rates."""
    return types.SimpleNamespace(
        connection_oil_rates=np.zeros(2),
        connection_water_rates=np.zeros(2),
        connection_gas_rates=np.zeros(2),
    )


def search(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rate_at: typing.Callable[[Number], Number],
    target: Number,
    low: Number,
    high: Number,
    is_injector: Boolean,
    max_bisections: int = 200,
) -> tuple[fixed_point.BisectionResult, list[Number]]:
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

    monkeypatch.setattr(fixed_point, "solve_uniform", solve)
    result = fixed_point.bisect_uniform.py_func(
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
        result, _ = search(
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
        result, _ = search(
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

        monkeypatch.setattr(fixed_point, "solve_uniform", solve)
        result = fixed_point.bisect_uniform.py_func(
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
        _, solved = search(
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
        result, _ = search(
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
        result, _ = search(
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
        result, solved = search(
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

    def fluids(self, pressures: list[Number]) -> types.SimpleNamespace:
        count = len(pressures)
        return types.SimpleNamespace(
            pressures=np.array(pressures),
            oil_densities=np.full(count, 50.0),
            water_densities=np.full(count, 62.0),
            gas_densities=np.full(count, np.nan),
        )

    def get_range(
        self, *, pressures: list[Number], depths: list[Number], reference: Number, scale: Number
    ) -> tuple[Number, Number]:
        workspace = types.SimpleNamespace(
            connection_fluids=self.fluids(pressures),
            representative_depths=np.array(depths),
        )
        return fixed_point.get_reference_pressure_range.py_func(
            workspace=typing.cast("typing.Any", workspace),
            reference_depth=reference,
            column_scale=scale,
        )

    def test_a_reference_depth_at_the_connections_leaves_the_cell_pressures_as_the_range(
        self,
    ) -> None:
        lowest, highest = self.get_range(
            pressures=[3000.0, 3100.0], depths=[5000.0, 5000.0], reference=5000.0, scale=0.0069
        )
        assert (lowest, highest) == (3000.0, 3100.0)

    def test_a_reference_depth_below_a_connection_raises_the_top_by_the_densest_column(
        self,
    ) -> None:
        _, highest = self.get_range(
            pressures=[3000.0, 3000.0], depths=[5000.0, 5200.0], reference=5400.0, scale=0.0069
        )
        # The shallower connection has 400 ft of water above the reference depth.
        assert highest == pytest.approx(3000.0 + 0.0069 * 62.0 * 400.0)

    def test_a_reference_depth_above_a_connection_lowers_the_bottom_by_the_densest_column(
        self,
    ) -> None:
        lowest, _ = self.get_range(
            pressures=[3000.0, 3100.0], depths=[5000.0, 5200.0], reference=4800.0, scale=0.0069
        )
        assert lowest == pytest.approx(3000.0 - 0.0069 * 62.0 * 200.0)
