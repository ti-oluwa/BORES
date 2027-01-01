"""Tests for `bores.solvers.unknowns.variables`."""

import typing

import numba
import numpy as np
import pytest

from bores.solvers.unknowns.variables import (
    extrapolate_variables,
    pack_variables,
    unpack_variables,
)

N_CELLS = 9
ROW_TO_CELL = np.array([0, 2, 3, 5, 6, 8], dtype=np.int32)
SENTINEL = -777.0

SATURATED, UNDERSATURATED_OIL, UNDERSATURATED_GAS, UNDERSATURATED_WATER, DRY_GAS = 0, 1, 2, 3, 4
DRY_SATURATED, DRY_UNDERSATURATED_GAS = 5, 6


class SystemCase(typing.NamedTuple):
    water_column: int
    switch_column: int
    tags: tuple[int, ...]
    has_oil: bool


SYSTEMS = {
    "dead_oil_water": SystemCase(1, -1, (SATURATED,), True),
    "three_phase": SystemCase(1, 2, (SATURATED, UNDERSATURATED_OIL, UNDERSATURATED_GAS), True),
    "gas_water": SystemCase(-1, 1, (SATURATED, UNDERSATURATED_WATER), False),
    "gas_water_vapor": SystemCase(-1, 1, (SATURATED, DRY_GAS), False),
}


class State(typing.NamedTuple):
    pressure: np.ndarray
    water: np.ndarray
    oil: np.ndarray
    gas: np.ndarray
    solution_gor: np.ndarray
    vaporized: np.ndarray
    dissolved: np.ndarray
    water_vapor: np.ndarray


def make_state(system: SystemCase, tags: np.ndarray, *, seed: int = 3) -> State:
    """A valid state: each row's saturations sum to one and its tag's quantity is set."""
    rng = np.random.default_rng(seed)
    state = State(*(np.full(N_CELLS, SENTINEL) for _ in range(8)))
    for row, cell in enumerate(ROW_TO_CELL):
        state.pressure[cell] = rng.uniform(1000.0, 5000.0)
        sw = rng.uniform(0.1, 0.5)
        sg = rng.uniform(0.05, 0.3)
        tag = tags[row]
        if tag == UNDERSATURATED_OIL:
            sg = 0.0
            state.solution_gor[cell] = rng.uniform(50.0, 500.0)
        elif tag == UNDERSATURATED_GAS:
            sg = 1.0 - sw
            state.vaporized[cell] = rng.uniform(1e-6, 1e-4)
        elif tag == UNDERSATURATED_WATER:
            sg = 0.0
            sw = 1.0
            state.dissolved[cell] = rng.uniform(1.0, 20.0)
        elif tag == DRY_GAS:
            sg = 1.0
            state.water_vapor[cell] = rng.uniform(1e-6, 1e-4)
        if not system.has_oil:
            sw = 1.0 - sg
        state.water[cell] = sw
        state.gas[cell] = sg
        if system.has_oil:
            state.oil[cell] = 1.0 - sw - sg
    return state


def pack(system: SystemCase, tags: np.ndarray, state: State) -> np.ndarray:
    n_variables = 1 + (system.water_column >= 0) + (system.switch_column >= 0)
    x = np.full((len(ROW_TO_CELL), n_variables), np.nan)
    pack_variables(
        pressure=state.pressure,
        water_saturation=state.water,
        gas_saturation=state.gas,
        solution_gor=state.solution_gor,
        vaporized_oil_ratio=state.vaporized,
        gas_solubility_in_water=state.dissolved,
        vaporized_water_ratio=state.water_vapor,
        tag=tags,
        row_to_cell=ROW_TO_CELL,
        water_column=system.water_column,
        switch_column=system.switch_column,
        out_x=x,
    )
    return x


def unpack(system: SystemCase, tags: np.ndarray, x: np.ndarray) -> State:
    out = State(*(np.full(N_CELLS, SENTINEL) for _ in range(8)))
    unpack_variables(
        x=x,
        tag=tags,
        row_to_cell=ROW_TO_CELL,
        has_oil=system.has_oil,
        vaporizes_water=False,
        water_column=system.water_column,
        switch_column=system.switch_column,
        out_pressure=out.pressure,
        out_water_saturation=out.water,
        out_oil_saturation=out.oil,
        out_gas_saturation=out.gas,
        out_solution_gor=out.solution_gor,
        out_vaporized_oil_ratio=out.vaporized,
        out_gas_solubility_in_water=out.dissolved,
        out_vaporized_water_ratio=out.water_vapor,
    )
    return out


def tags_for(system: SystemCase) -> np.ndarray:
    return np.array(
        [system.tags[row % len(system.tags)] for row in range(len(ROW_TO_CELL))], dtype=np.int8
    )


@pytest.mark.parametrize("name", sorted(SYSTEMS))
class TestVariableRoundTrip:
    """Pack, unpack and pack again gives the same unknowns, whatever the tags."""

    def test_packing_what_was_unpacked_is_bitwise_the_same(self, name: str) -> None:
        system = SYSTEMS[name]
        tags = tags_for(system)
        first = pack(system, tags, make_state(system, tags))
        second = pack(system, tags, unpack(system, tags, first))
        np.testing.assert_array_equal(second, first)

    def test_the_unpacked_saturations_sum_to_one(self, name: str) -> None:
        system = SYSTEMS[name]
        tags = tags_for(system)
        out = unpack(system, tags, pack(system, tags, make_state(system, tags)))
        cells = ROW_TO_CELL
        gas = np.where(out.gas[cells] == SENTINEL, 0.0, out.gas[cells])
        oil = out.oil[cells] if system.has_oil else 0.0
        np.testing.assert_allclose(out.water[cells] + oil + gas, 1.0, rtol=0.0, atol=1e-15)

    def test_cells_without_a_row_are_not_touched(self, name: str) -> None:
        system = SYSTEMS[name]
        tags = tags_for(system)
        out = unpack(system, tags, pack(system, tags, make_state(system, tags)))
        without_row = np.setdiff1d(np.arange(N_CELLS), ROW_TO_CELL)
        for array in out:
            assert np.all(array[without_row] == SENTINEL)

    def test_a_ratio_is_written_only_where_its_tag_makes_it_the_unknown(self, name: str) -> None:
        system = SYSTEMS[name]
        tags = tags_for(system)
        out = unpack(system, tags, pack(system, tags, make_state(system, tags)))
        for array, wanted in (
            (out.solution_gor, UNDERSATURATED_OIL),
            (out.vaporized, UNDERSATURATED_GAS),
            (out.dissolved, UNDERSATURATED_WATER),
        ):
            written = array[ROW_TO_CELL] != SENTINEL
            np.testing.assert_array_equal(written, tags == wanted)

    def test_the_vapor_ratio_is_the_unknown_of_a_dry_row_and_nan_for_the_other_rows_of_a_gas_water_system(
        self, name: str
    ) -> None:
        system = SYSTEMS[name]
        tags = tags_for(system)
        out = unpack(system, tags, pack(system, tags, make_state(system, tags)))
        written = out.water_vapor[ROW_TO_CELL]
        if system.has_oil:
            assert np.all(written == SENTINEL)
            return
        np.testing.assert_array_equal(np.isnan(written), tags != DRY_GAS)
        np.testing.assert_array_equal(out.gas[ROW_TO_CELL][tags == DRY_GAS], 1.0)
        np.testing.assert_array_equal(out.water[ROW_TO_CELL][tags == DRY_GAS], 0.0)

    @pytest.mark.parametrize("threads", [1, 4])
    def test_any_thread_count_gives_the_same_result(self, name: str, threads: int) -> None:
        system = SYSTEMS[name]
        tags = tags_for(system)
        state = make_state(system, tags)
        reference = pack(system, tags, state)
        previous = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            x = pack(system, tags, state)
            out = unpack(system, tags, x)
        finally:
            numba.set_num_threads(previous)
        np.testing.assert_array_equal(x, reference)
        np.testing.assert_array_equal(pack(system, tags, out), reference)


UPDATE_DEFAULTS = dict(
    relaxation=1.0,
    has_oil=True,
    maximum_pressure_change_relative=0.3,
    maximum_pressure_fall_relative=0.5,
    maximum_saturation_change=0.2,
    maximum_ratio_change_relative=1.0,
    minimum_pressure=14.7,
    maximum_switches=3,
    switch_tolerance=1e-6,
    can_leave_saturated=True,
    can_go_dry=False,
    row_to_cell=np.array([0], dtype=np.int32),
    water_vapor_curve=np.array([2e-5]),
    gas_presence_saturation=1e-3,
    oil_presence_saturation=1e-3,
    can_dry_with_oil=False,
)


def update_one_row(
    *,
    x: list[float],
    dx: list[float],
    tag: int = SATURATED,
    ratio_scale: float = 0.0,
    critical_water: float = np.nan,
    critical_gas: float = np.nan,
    switches: int = 0,
    water_column: int = 1,
    switch_column: int = 2,
    **overrides: float,
) -> tuple[np.ndarray, np.ndarray]:
    from bores.solvers.unknowns.variables import apply_newton_update

    x_array = np.array([x], dtype=np.float64)
    applied = np.zeros_like(x_array)
    apply_newton_update(
        x=x_array,
        update=np.array([dx], dtype=np.float64),
        tag=np.array([tag], dtype=np.int8),
        water_column=water_column,
        switch_column=switch_column,
        ratio_scale=np.array([ratio_scale]),
        critical_water_saturation=np.array([critical_water]),
        critical_gas_saturation=np.array([critical_gas]),
        switch_count=np.array([switches], dtype=np.int8),
        out_applied=applied,
        **{**UPDATE_DEFAULTS, **overrides},
    )
    return x_array[0], applied[0]


class TestChopAtTheRegimeEdge:
    """A row about to change regime takes only the part of its update that reaches the edge."""

    def test_free_gas_going_negative_takes_the_part_that_reaches_zero(self) -> None:
        # Sg 0.05 falls by 0.1 (half of the step lands at the edge): the pressure and water
        # changes are cut by the same fraction, and the gas ends just below zero
        x, applied = update_one_row(x=[1000.0, 0.3, 0.05], dx=[40.0, 0.04, -0.1])
        fraction = (0.05 + 2e-6) / 0.1
        assert applied == pytest.approx([40.0 * fraction, 0.04 * fraction, -(0.05 + 2e-6)])
        assert x[2] == pytest.approx(-2e-6)

    def test_a_saturated_row_in_the_water_zone_is_not_chopped_at_the_edge(self) -> None:
        # No oil is left (Sw 0.9995) to dissolve the gas of a row, so the row has no regime to
        # switch to and its gas may pass zero in one step
        _, applied = update_one_row(
            x=[1000.0, 0.9995, 0.0], dx=[40.0, 0.0, -0.1], water_column=1, switch_column=2
        )
        assert applied == pytest.approx([40.0, 0.0, -0.1])

    def test_a_ratio_passing_its_saturated_value_is_cut_alone(self) -> None:
        # The saturated value moves with the pressure, so the rest of the row takes its full step
        x, applied = update_one_row(
            x=[1000.0, 0.3, 90.0],
            dx=[60.0, 0.0, 40.0],
            tag=UNDERSATURATED_WATER,
            ratio_scale=100.0,
            maximum_ratio_change_relative=1.0,
        )
        assert applied[0] == pytest.approx(60.0)
        assert x[2] == pytest.approx(100.0 * (1.0 + 2e-6))

    @pytest.mark.parametrize(
        ("tag", "x", "dx", "ratio_scale"),
        [
            (SATURATED, [1000.0, 0.3, 0.05], [40.0, 0.04, -0.03], 0.0),
            (UNDERSATURATED_WATER, [1000.0, 0.3, 50.0], [40.0, 0.0, 30.0], 100.0),
        ],
    )
    def test_an_update_that_stays_in_its_regime_is_untouched(
        self, tag: int, x: list[float], dx: list[float], ratio_scale: float
    ) -> None:
        _, applied = update_one_row(x=x, dx=dx, tag=tag, ratio_scale=ratio_scale)
        assert applied == pytest.approx(dx)

    def test_a_row_with_no_regime_to_switch_to_keeps_its_full_pressure_change(self) -> None:
        # Sg 0 asks to go to -0.05 and nothing can take the cell: its pressure must still move
        x, applied = update_one_row(
            x=[1000.0, 0.3, 0.0], dx=[100.0, 0.0, -0.05], can_leave_saturated=False
        )
        assert applied[0] == pytest.approx(100.0)
        assert x[2] == pytest.approx(-0.05)

    def test_a_row_that_used_its_switches_is_not_chopped(self) -> None:
        _, applied = update_one_row(x=[1000.0, 0.3, 0.05], dx=[40.0, 0.04, -0.1], switches=3)
        assert applied[0] == pytest.approx(40.0)


class TestUpdateChopping:
    """Each limit holds, keeps the direction of what it limits, and leaves the rest alone."""

    @pytest.mark.parametrize(
        ("change", "expected"), [(600.0, 300.0), (-2000.0, -300.0), (50.0, 50.0)]
    )
    def test_the_pressure_change_is_at_most_a_fraction_of_the_pressure(
        self, change: float, expected: float
    ) -> None:
        x, applied = update_one_row(x=[1000.0, 0.3, 0.1], dx=[change, 0.0, 0.0])
        assert applied[0] == pytest.approx(expected)
        assert x[0] == pytest.approx(1000.0 + expected)

    @pytest.mark.parametrize(
        ("change", "expected"),
        [(-2000.0, -200.0), (2000.0, 800.0), (-150.0, -150.0)],
        ids=["fall-limited", "rise-not", "small-fall"],
    )
    def test_a_fall_of_the_pressure_has_its_own_limit(
        self, change: float, expected: float
    ) -> None:
        x, applied = update_one_row(
            x=[1000.0, 0.3, 0.1],
            dx=[change, 0.0, 0.0],
            maximum_pressure_change_relative=0.8,
            maximum_pressure_fall_relative=0.2,
        )
        assert applied[0] == pytest.approx(expected)
        assert x[0] == pytest.approx(1000.0 + expected)

    def test_the_change_limit_also_limits_a_fall(self) -> None:
        _, applied = update_one_row(
            x=[1000.0, 0.3, 0.1],
            dx=[-2000.0, 0.0, 0.0],
            maximum_pressure_change_relative=0.1,
            maximum_pressure_fall_relative=0.5,
        )
        assert applied[0] == pytest.approx(-100.0)

    def test_the_pressure_stays_above_the_minimum(self) -> None:
        x, _ = update_one_row(
            x=[20.0, 0.3, 0.1],
            dx=[-100.0, 0.0, 0.0],
            maximum_pressure_change_relative=1.0,
            maximum_pressure_fall_relative=1.0,
        )
        assert x[0] == pytest.approx(14.7)

    def test_water_and_gas_saturation_changes_are_scaled_together(self) -> None:
        _, applied = update_one_row(x=[1000.0, 0.3, 0.1], dx=[0.0, 0.4, -0.1])
        assert applied[1:] == pytest.approx([0.2, -0.05])

    def test_saturation_changes_under_the_limit_are_untouched(self) -> None:
        _, applied = update_one_row(x=[1000.0, 0.3, 0.1], dx=[0.0, 0.05, -0.1])
        assert applied[1:] == pytest.approx([0.05, -0.1])

    def test_the_relaxation_scales_the_whole_update(self) -> None:
        _, applied = update_one_row(x=[1000.0, 0.3, 0.1], dx=[100.0, 0.1, 0.1], relaxation=0.5)
        assert applied == pytest.approx([50.0, 0.05, 0.05])

    @pytest.mark.parametrize(
        ("value", "ratio_scale", "change", "expected"),
        [
            (100.0, 400.0, 1000.0, 400.0),
            (100.0, 400.0, -1000.0, -400.0),
            (0.0, 400.0, 1000.0, 400.0),
        ],
    )
    def test_a_ratio_changes_by_at_most_a_fraction_of_the_larger_of_it_and_its_saturated_value(
        self, value: float, ratio_scale: float, change: float, expected: float
    ) -> None:
        _, applied = update_one_row(
            x=[1000.0, 0.3, value],
            dx=[0.0, 0.0, change],
            tag=UNDERSATURATED_OIL,
            ratio_scale=ratio_scale,
            switches=3,  # a row that may not switch is not chopped at its regime edge
        )
        assert applied[2] == pytest.approx(expected)

    def test_a_saturation_crossing_its_critical_value_stops_just_above_it(self) -> None:
        x, _ = update_one_row(x=[1000.0, 0.3, 0.1], dx=[0.0, -0.25, 0.0], critical_water=0.2)
        assert x[1] == pytest.approx(0.2 + 1e-6)

    @pytest.mark.parametrize(
        ("start", "critical"), [(0.15, 0.2), (0.3, np.nan)], ids=["already below", "rule off"]
    )
    def test_the_critical_value_rule_leaves_other_saturations_alone(
        self, start: float, critical: float
    ) -> None:
        x, _ = update_one_row(x=[1000.0, start, 0.1], dx=[0.0, -0.1, 0.0], critical_water=critical)
        assert x[1] == pytest.approx(start - 0.1)

    def test_water_saturation_stays_between_zero_and_one(self) -> None:
        low, _ = update_one_row(
            x=[1000.0, 0.1, 0.0], dx=[0.0, -0.2, 0.0], maximum_saturation_change=1.0
        )
        high, _ = update_one_row(
            x=[1000.0, 0.9, 0.0], dx=[0.0, 0.2, 0.0], maximum_saturation_change=1.0
        )
        assert low[1] == 0.0
        assert high[1] == 1.0


SWITCH_DEFAULTS = dict(
    allow_undersaturated_oil=True,
    allow_undersaturated_gas=True,
    allow_undersaturated_water=False,
    allow_dry_gas=False,
    switch_tolerance=1e-6,
    maximum_switches=3,
    oil_presence_saturation=1e-3,
    stb_to_volume_factor=5.614583,
)
RS_SAT, RV_SAT, RSW_SAT, RVW_SAT = 500.0, 1e-4, 10.0, 2e-5
BO, BG, BW = 1.2, 0.01, 1.0
SURFACE_DENSITIES = np.array([[50.0, 62.4, 0.06]])


class TestGasSaturationOfAGasWaterRow:
    def test_free_gas_cannot_pass_all_the_pore_space(self) -> None:
        x, applied = update_one_row(
            x=[1000.0, 0.9], dx=[0.0, 0.3], water_column=-1, switch_column=1, has_oil=False
        )
        assert x[1] == pytest.approx(1.0)
        assert applied[1] == pytest.approx(0.1)

    def test_a_row_with_oil_is_left_to_the_oil_switch(self) -> None:
        x, _ = update_one_row(
            x=[1000.0, 0.3, 0.9], dx=[0.0, 0.0, 0.15], maximum_saturation_change=0.2
        )
        assert x[2] == pytest.approx(1.05)


def switch_one_row(
    *,
    x: list[float],
    tag: int,
    water_column: int = 1,
    switch_column: int = 2,
    switches: int = 0,
    **overrides: object,
) -> tuple[np.ndarray, int, int]:
    from bores.solvers.unknowns.variables import apply_variable_switching

    x_array = np.array([x], dtype=np.float64)
    tags = np.array([tag], dtype=np.int8)
    counts = np.array([switches], dtype=np.int8)
    apply_variable_switching(
        x=x_array,
        tag=tags,
        switch_count=counts,
        row_to_cell=np.array([0], dtype=np.int32),
        has_oil=water_column >= 0,
        water_column=water_column,
        switch_column=switch_column,
        saturated_solution_gas_oil_ratio=np.array([RS_SAT]),
        saturated_vaporized_oil_gas_ratio=np.array([RV_SAT]),
        saturated_gas_solubility_in_water=np.array([RSW_SAT]),
        saturated_vaporized_water_gas_ratio=np.array([RVW_SAT]),
        surface_densities=SURFACE_DENSITIES,
        oil_formation_volume_factor=np.array([BO]),
        water_formation_volume_factor=np.array([BW]),
        gas_formation_volume_factor=np.array([BG]),
        **{**SWITCH_DEFAULTS, **overrides},  # type: ignore[arg-type]
    )
    return x_array[0], int(tags[0]), int(counts[0])


class TestVariableSwitching:
    """Every transition, the mass it keeps, and the guards against flipping."""

    def test_gas_that_vanishes_leaves_the_oil_at_its_bubble_point(self) -> None:
        x, tag, count = switch_one_row(x=[3000.0, 0.2, -1e-3], tag=SATURATED)
        assert (tag, count) == (UNDERSATURATED_OIL, 1)
        assert x[2] == RS_SAT

    def test_gas_that_vanishes_from_a_water_zone_cell_is_clamped_to_zero(self) -> None:
        x, tag, count = switch_one_row(x=[3000.0, 0.9999, -1e-3], tag=SATURATED)
        assert (tag, count) == (SATURATED, 0)
        assert x[2] == 0.0

    def test_without_undersaturated_oil_negative_gas_is_clamped(self) -> None:
        x, tag, _ = switch_one_row(
            x=[3000.0, 0.2, -1e-3], tag=SATURATED, allow_undersaturated_oil=False
        )
        assert (tag, x[2]) == (SATURATED, 0.0)

    def test_gas_within_the_tolerance_of_zero_keeps_its_tag(self) -> None:
        x, tag, count = switch_one_row(x=[3000.0, 0.2, -1e-9], tag=SATURATED)
        assert (tag, count, x[2]) == (SATURATED, 0, -1e-9)

    def test_oil_that_vanishes_leaves_the_gas_at_its_dew_point(self) -> None:
        x, tag, count = switch_one_row(x=[3000.0, 0.2, 0.8 + 1e-3], tag=SATURATED)
        assert (tag, count) == (UNDERSATURATED_GAS, 1)
        assert x[2] == RV_SAT

    def test_a_cell_full_of_water_stays_saturated_when_its_oil_runs_out(self) -> None:
        # With no room for gas there is nothing to hold vaporized oil
        x, tag, _ = switch_one_row(x=[3000.0, 1.0, 1e-3], tag=SATURATED)

        assert (tag, x[2]) == (SATURATED, 0.0)

    def test_dissolved_gas_past_the_bubble_point_becomes_the_free_gas_that_holds_its_mass(
        self,
    ) -> None:
        excess = 10.0
        x, tag, count = switch_one_row(x=[3000.0, 0.2, RS_SAT + excess], tag=UNDERSATURATED_OIL)
        free_gas = x[2]
        oil = 1.0 - 0.2
        assert (tag, count) == (SATURATED, 1)
        # Mass of the gas in the oil's excess equals that of the free gas, per unit of rho_gas_sc.
        assert free_gas / BG == pytest.approx(excess * oil / (5.614583 * BO), rel=1e-12)

    def test_vaporized_oil_past_the_dew_point_becomes_the_oil_that_holds_its_mass(self) -> None:
        excess = 2e-5
        x, tag, count = switch_one_row(x=[3000.0, 0.2, RV_SAT + excess], tag=UNDERSATURATED_GAS)
        gas = 1.0 - 0.2
        oil = 1.0 - 0.2 - x[2]
        assert (tag, count) == (SATURATED, 1)
        assert oil / BO == pytest.approx(excess * 5.614583 * gas / BG, rel=1e-12)

    def test_dissolved_gas_past_the_solubility_limit_becomes_free_gas_in_gas_water(self) -> None:
        excess = 0.5
        x, tag, count = switch_one_row(
            x=[3000.0, RSW_SAT + excess],
            tag=UNDERSATURATED_WATER,
            water_column=-1,
            switch_column=1,
            allow_undersaturated_water=True,
        )
        assert (tag, count) == (SATURATED, 1)
        assert x[1] / BG == pytest.approx(excess / (5.614583 * BW), rel=1e-12)

    def test_free_gas_that_vanishes_in_gas_water_leaves_the_water_at_its_limit(self) -> None:
        x, tag, _ = switch_one_row(
            x=[3000.0, -1e-3],
            tag=SATURATED,
            water_column=-1,
            switch_column=1,
            allow_undersaturated_water=True,
        )
        assert (tag, x[1]) == (UNDERSATURATED_WATER, RSW_SAT)

    @pytest.mark.parametrize(
        ("tag", "x"),
        [
            (UNDERSATURATED_OIL, [3000.0, 0.2, RS_SAT * (1 + 5e-7)]),
            (UNDERSATURATED_GAS, [3000.0, 0.2, RV_SAT * (1 + 5e-7)]),
        ],
    )
    def test_a_ratio_within_the_tolerance_of_its_curve_does_not_switch(
        self, tag: int, x: list[float]
    ) -> None:
        _, new_tag, count = switch_one_row(x=x, tag=tag)
        assert (new_tag, count) == (tag, 0)

    @pytest.mark.parametrize(
        ("tag", "x"),
        [
            (SATURATED, [3000.0, 0.2, -1e-3]),
            (UNDERSATURATED_OIL, [3000.0, 0.2, RS_SAT + 10.0]),
            (UNDERSATURATED_GAS, [3000.0, 0.2, RV_SAT + 1e-5]),
        ],
    )
    def test_a_cell_that_has_used_its_switches_is_held(self, tag: int, x: list[float]) -> None:
        _, new_tag, count = switch_one_row(x=x, tag=tag, switches=3)
        assert (new_tag, count) == (tag, 3)

    @pytest.mark.parametrize(
        ("tag", "x"),
        [
            (SATURATED, [3000.0, 0.2, -1e-3]),
            (UNDERSATURATED_OIL, [3000.0, 0.2, RS_SAT + 10.0]),
            (UNDERSATURATED_GAS, [3000.0, 0.2, RV_SAT + 1e-5]),
        ],
    )
    def test_a_second_pass_over_the_result_switches_nothing(
        self, tag: int, x: list[float]
    ) -> None:
        once, new_tag, _ = switch_one_row(x=x, tag=tag)
        _, final_tag, count = switch_one_row(x=list(once), tag=new_tag, switches=1)
        assert (final_tag, count) == (new_tag, 1)

    def test_oil_that_has_run_out_leaves_undersaturated_oil_with_no_free_gas(self) -> None:
        x, tag, count = switch_one_row(x=[3000.0, 1.0 - 1e-4, 100.0], tag=UNDERSATURATED_OIL)
        assert (tag, count, x[2]) == (SATURATED, 1, 0.0)

    def test_gas_that_has_run_out_leaves_undersaturated_gas_with_the_rest_of_the_pore(
        self,
    ) -> None:
        x, tag, count = switch_one_row(x=[3000.0, 1.0 - 1e-4, 5e-5], tag=UNDERSATURATED_GAS)
        assert (tag, count) == (SATURATED, 1)
        assert x[2] == pytest.approx(1e-4)

    @pytest.mark.parametrize("tag", [UNDERSATURATED_OIL, UNDERSATURATED_GAS])
    def test_a_negative_ratio_is_set_to_zero(self, tag: int) -> None:
        x, new_tag, _ = switch_one_row(x=[3000.0, 0.2, -1.0], tag=tag)
        assert (new_tag, x[2]) == (tag, 0.0)


class TestRatioScale:
    def test_each_row_gets_the_saturated_ratio_of_its_own_regime_and_cell(self) -> None:
        from bores.solvers.unknowns.variables import fill_ratio_scale

        tags = np.array([0, 1, 2, 3, 1], dtype=np.int8)
        row_to_cell = np.array([4, 3, 2, 1, 0], dtype=np.int32)
        scale = np.full(5, -1.0)
        fill_ratio_scale(
            tag=tags,
            row_to_cell=row_to_cell,
            oil_curve=np.array([10.0, 11.0, 12.0, 13.0, 14.0]),
            gas_curve=np.array([20.0, 21.0, 22.0, 23.0, 24.0]),
            water_curve=np.array([30.0, 31.0, 32.0, 33.0, 34.0]),
            water_vapor_curve=np.array([40.0, 41.0, 42.0, 43.0, 44.0]),
            out_scale=scale,
        )
        np.testing.assert_array_equal(scale, [0.0, 13.0, 22.0, 31.0, 10.0])

    def test_a_dry_row_gets_the_saturated_vapor_ratio_of_its_cell(self) -> None:
        from bores.solvers.unknowns.variables import fill_ratio_scale

        scale = np.full(2, -1.0)
        fill_ratio_scale(
            tag=np.array([DRY_GAS, SATURATED], dtype=np.int8),
            row_to_cell=np.array([1, 0], dtype=np.int32),
            oil_curve=np.zeros(2),
            gas_curve=np.zeros(2),
            water_curve=np.zeros(2),
            water_vapor_curve=np.array([40.0, 41.0]),
            out_scale=scale,
        )
        np.testing.assert_array_equal(scale, [41.0, 0.0])


class TestDryGas:
    """A gas-water row whose gas takes all the pore space holds less water than it could."""

    MOBILE: typing.ClassVar[dict[str, int]] = {"water_column": -1, "switch_column": 1}

    @staticmethod
    def wetness() -> float:
        """`k`, the volume that a unit of the vapor ratio adds to the gas as a fraction of it."""
        return 5.614583 * SURFACE_DENSITIES[0, 1] / SURFACE_DENSITIES[0, 2]

    def held_water(self, *, gas: float, vapor: float, tag: int) -> float:
        """The water in the pore volume of unit size, in stock-tank barrels."""
        f, k = 5.614583, self.wetness()
        if tag == DRY_GAS:
            wet_bg = BG * (1.0 + k * vapor) / (1.0 + k * RVW_SAT)
            return f * vapor / wet_bg
        return (1.0 - gas) / BW + f * RVW_SAT * gas / BG

    def test_gas_past_the_pore_space_dries_the_row_and_keeps_the_water(self) -> None:
        x, tag, count = switch_one_row(
            x=[3000.0, 1.0 + 1e-3], tag=SATURATED, allow_dry_gas=True, **self.MOBILE
        )
        assert (tag, count) == (DRY_GAS, 1)
        before = self.held_water(gas=1.0 + 1e-3, vapor=0.0, tag=SATURATED)
        assert self.held_water(gas=1.0, vapor=x[1], tag=DRY_GAS) == pytest.approx(
            before, rel=1e-12
        )
        assert 0.0 <= x[1] <= RVW_SAT

    def test_gas_past_the_pore_space_is_held_at_one_where_the_row_may_not_dry(self) -> None:
        x, tag, count = switch_one_row(
            x=[3000.0, 1.0 + 1e-3], tag=SATURATED, allow_dry_gas=False, **self.MOBILE
        )
        assert (tag, count, x[1]) == (SATURATED, 0, 1.0)

    def test_a_dry_row_that_takes_more_water_than_its_gas_holds_condenses_it(self) -> None:
        x, tag, count = switch_one_row(
            x=[3000.0, RVW_SAT * 1.001], tag=DRY_GAS, allow_dry_gas=True, **self.MOBILE
        )
        assert (tag, count) == (SATURATED, 1)
        assert 0.0 < x[1] < 1.0
        before = self.held_water(gas=1.0, vapor=RVW_SAT * 1.001, tag=DRY_GAS)
        assert self.held_water(gas=x[1], vapor=RVW_SAT, tag=SATURATED) == pytest.approx(
            before, rel=1e-12
        )

    def test_a_dry_row_that_may_not_switch_stops_at_the_saturated_ratio(self) -> None:
        x, tag, count = switch_one_row(
            x=[3000.0, RVW_SAT * 2.0],
            tag=DRY_GAS,
            allow_dry_gas=True,
            switches=3,
            **self.MOBILE,
        )
        assert (tag, count, x[1]) == (DRY_GAS, 3, RVW_SAT)

    def test_a_dry_row_below_the_saturated_ratio_keeps_its_tag(self) -> None:
        x, tag, count = switch_one_row(
            x=[3000.0, RVW_SAT * 0.5], tag=DRY_GAS, allow_dry_gas=True, **self.MOBILE
        )
        assert (tag, count, x[1]) == (DRY_GAS, 0, RVW_SAT * 0.5)

    def test_a_negative_vapor_ratio_is_set_to_zero(self) -> None:
        x, tag, _ = switch_one_row(
            x=[3000.0, -1.0], tag=DRY_GAS, allow_dry_gas=True, **self.MOBILE
        )
        assert (tag, x[1]) == (DRY_GAS, 0.0)

    def test_a_row_that_can_go_dry_may_pass_the_pore_space_by_the_margin_only(self) -> None:
        x, applied = update_one_row(
            x=[1000.0, 0.9],
            dx=[0.0, 0.3],
            water_column=-1,
            switch_column=1,
            has_oil=False,
            can_go_dry=True,
        )
        assert x[1] == pytest.approx(1.0 + 2e-6)
        assert applied[1] == pytest.approx(0.1 + 2e-6)

    def test_a_dry_row_changes_its_vapor_ratio_by_at_most_a_fraction_of_the_saturated_one(
        self,
    ) -> None:
        _, applied = update_one_row(
            x=[1000.0, 1e-5],
            dx=[0.0, 1.0],
            tag=DRY_GAS,
            ratio_scale=2e-5,
            water_column=-1,
            switch_column=1,
            has_oil=False,
            can_go_dry=True,
            switches=3,
        )
        assert applied[1] == pytest.approx(2e-5)


class TestUpdateOfWaterVaporRows:
    """The `Sw` column of a row with no liquid water holds a ratio, and a wet row may run out of water."""

    DRY: typing.ClassVar[dict[str, typing.Any]] = {"can_dry_with_oil": True}

    def test_the_water_ratio_of_a_dry_row_stops_just_past_its_saturated_value(self) -> None:
        x, applied = update_one_row(
            x=[3000.0, 1e-5, 0.5], dx=[0.0, 4e-5, 0.0], tag=DRY_SATURATED, **self.DRY
        )
        assert x[1] == pytest.approx(2e-5, rel=1e-5)
        assert applied[1] == pytest.approx(1e-5, rel=1e-4)

    def test_the_water_ratio_of_a_dry_row_does_not_go_below_zero(self) -> None:
        x, _ = update_one_row(
            x=[3000.0, 1e-5, 0.5], dx=[0.0, -1.0, 0.0], tag=DRY_SATURATED, **self.DRY
        )
        assert x[1] == 0.0

    def test_the_water_ratio_takes_no_part_in_the_common_saturation_factor(self) -> None:
        _, applied = update_one_row(
            x=[3000.0, 1e-5, 0.5], dx=[0.0, 1e-5, 0.3], tag=DRY_SATURATED, **self.DRY
        )
        assert applied[1] == pytest.approx(1e-5)
        assert applied[2] == pytest.approx(0.2)

    def test_the_gas_saturation_of_a_dry_row_stops_just_below_zero(self) -> None:
        x, _ = update_one_row(
            x=[3000.0, 1e-5, 0.1], dx=[0.0, 0.0, -0.5], tag=DRY_SATURATED, **self.DRY
        )
        assert x[2] == pytest.approx(-2e-6, abs=1e-12)

    def test_the_oil_ratio_of_a_dry_gas_without_oil_phase_is_chopped_like_any_ratio(self) -> None:
        x, _ = update_one_row(
            x=[3000.0, 1e-5, 0.9e-4],
            dx=[0.0, 0.0, 4e-4],
            tag=DRY_UNDERSATURATED_GAS,
            ratio_scale=1e-4,
            **self.DRY,
        )
        assert x[2] == pytest.approx(1e-4 * (1.0 + 2e-6), rel=1e-9)

    @pytest.mark.parametrize(
        ("tag", "gas", "ratio_scale"),
        [(SATURATED, 0.5, 0.0), (UNDERSATURATED_GAS, 1e-4, 1e-4)],
    )
    def test_a_wet_row_with_gas_may_take_its_water_to_just_below_zero(
        self, tag: int, gas: float, ratio_scale: float
    ) -> None:
        x, _ = update_one_row(
            x=[3000.0, 0.01, gas],
            dx=[0.0, -0.5, 0.0],
            tag=tag,
            ratio_scale=ratio_scale,
            critical_water=0.2,
            **self.DRY,
        )
        assert x[1] == pytest.approx(-2e-6, abs=1e-12)

    def test_a_wet_row_with_almost_no_gas_stops_at_zero_water(self) -> None:
        x, _ = update_one_row(
            x=[3000.0, 0.01, 1e-3], dx=[0.0, -0.5, 0.0], tag=SATURATED, **self.DRY
        )
        assert x[1] == 0.0

    def test_a_wet_row_in_a_model_without_dry_tags_keeps_its_water_at_zero(self) -> None:
        x, _ = update_one_row(x=[3000.0, 0.01, 0.5], dx=[0.0, -0.5, 0.0], tag=SATURATED)
        assert x[1] == 0.0


F = 5.614583
VAPOR_DEFAULTS = dict(
    allow_dry_undersaturated_gas=True,
    switch_tolerance=1e-6,
    maximum_switches=3,
    gas_presence_saturation=1e-3,
    stb_to_volume_factor=F,
)


def switch_water_vapor_row(
    *, x: list[float], tag: int, switches: int = 0, **overrides: object
) -> tuple[np.ndarray, int, int]:
    """
    Switches one row of a model with oil whose gas carries water.

    :param x: The row of unknowns.
    :param tag: The tag of the row.
    :param switches: The switches the row has made.
    :param overrides: Arguments of `apply_water_vapor_switching` that differ from `VAPOR_DEFAULTS`.
    :returns: The row, its tag and its switch count afterwards.
    """
    from bores.solvers.unknowns.variables import apply_water_vapor_switching

    x_array = np.array([x], dtype=np.float64)
    tags = np.array([tag], dtype=np.int8)
    counts = np.array([switches], dtype=np.int8)
    apply_water_vapor_switching(
        x=x_array,
        tag=tags,
        switch_count=counts,
        row_to_cell=np.array([0], dtype=np.int32),
        water_column=1,
        switch_column=2,
        saturated_vaporized_oil_gas_ratio=np.array([RV_SAT]),
        saturated_vaporized_water_gas_ratio=np.array([RVW_SAT]),
        oil_formation_volume_factor=np.array([BO]),
        water_formation_volume_factor=np.array([BW]),
        gas_formation_volume_factor=np.array([BG]),
        **{**VAPOR_DEFAULTS, **overrides},  # type: ignore[arg-type]
    )
    return x_array[0], int(tags[0]), int(counts[0])


def held_water(*, water: float, ratio: float, gas: float) -> float:
    """Water per unit of pore volume and of water density: liquid plus the vapor in the gas."""
    return water / BW + F * ratio * gas / BG


class TestWaterVaporSwitching:
    """Every transition between the wet and the dry tags keeps the water of the row."""

    def test_a_saturated_row_out_of_water_becomes_dry_with_the_water_it_held(self) -> None:
        x, tag, count = switch_water_vapor_row(x=[3000.0, -1e-5, 0.5], tag=SATURATED)
        assert (tag, count) == (DRY_SATURATED, 1)
        assert held_water(water=0.0, ratio=x[1], gas=0.5) == pytest.approx(
            held_water(water=-1e-5, ratio=RVW_SAT, gas=0.5), rel=1e-12
        )
        assert x[2] == 0.5

    def test_a_gas_without_oil_phase_out_of_water_keeps_its_oil_ratio_and_the_water_it_held(
        self,
    ) -> None:
        x, tag, count = switch_water_vapor_row(x=[3000.0, -1e-5, 5e-5], tag=UNDERSATURATED_GAS)
        assert (tag, count) == (DRY_UNDERSATURATED_GAS, 1)
        assert x[2] == 5e-5
        assert held_water(water=0.0, ratio=x[1], gas=1.0) == pytest.approx(
            held_water(water=-1e-5, ratio=RVW_SAT, gas=1.0 + 1e-5), rel=1e-12
        )

    def test_a_row_with_almost_no_gas_cannot_go_dry(self) -> None:
        x, tag, count = switch_water_vapor_row(x=[3000.0, -1e-3, 1e-3], tag=SATURATED)
        assert (tag, count, x[1]) == (SATURATED, 0, 0.0)

    def test_the_water_ratio_never_goes_below_zero_when_the_row_held_little(self) -> None:
        x, tag, _ = switch_water_vapor_row(x=[3000.0, -0.5, 0.5], tag=SATURATED)
        assert (tag, x[1]) == (DRY_SATURATED, 0.0)

    def test_a_dry_row_past_its_saturated_ratio_condenses_the_excess_water(self) -> None:
        x, tag, count = switch_water_vapor_row(x=[3000.0, 2.5e-5, 0.5], tag=DRY_SATURATED)
        assert (tag, count) == (SATURATED, 1)
        assert held_water(water=x[1], ratio=RVW_SAT, gas=0.5) == pytest.approx(
            held_water(water=0.0, ratio=2.5e-5, gas=0.5), rel=1e-12
        )

    def test_a_dry_gas_without_oil_phase_past_its_saturated_ratio_condenses_water(self) -> None:
        x, tag, count = switch_water_vapor_row(
            x=[3000.0, 2.5e-5, 5e-5], tag=DRY_UNDERSATURATED_GAS
        )
        assert (tag, count) == (UNDERSATURATED_GAS, 1)
        assert x[2] == 5e-5
        assert held_water(water=x[1], ratio=RVW_SAT, gas=1.0 - x[1]) == pytest.approx(
            held_water(water=0.0, ratio=2.5e-5, gas=1.0), rel=1e-12
        )

    def test_a_dry_row_whose_gas_is_gone_condenses_the_water_the_gas_held(self) -> None:
        x, tag, count = switch_water_vapor_row(x=[3000.0, 1e-5, 5e-4], tag=DRY_SATURATED)
        assert (tag, count) == (SATURATED, 1)
        assert held_water(water=x[1], ratio=0.0, gas=5e-4) == pytest.approx(
            held_water(water=0.0, ratio=1e-5, gas=5e-4), rel=1e-12
        )
        assert x[2] == 5e-4

    def test_a_dry_row_whose_gas_takes_all_the_pore_space_becomes_a_gas_with_no_oil_phase(
        self,
    ) -> None:
        x, tag, count = switch_water_vapor_row(x=[3000.0, 1e-5, 1.0 + 1e-3], tag=DRY_SATURATED)
        assert (tag, count) == (DRY_UNDERSATURATED_GAS, 1)
        assert x[2] == RV_SAT

    def test_without_that_tag_the_gas_saturation_stops_at_one(self) -> None:
        x, tag, count = switch_water_vapor_row(
            x=[3000.0, 1e-5, 1.0 + 1e-3], tag=DRY_SATURATED, allow_dry_undersaturated_gas=False
        )
        assert (tag, count, x[2]) == (DRY_SATURATED, 0, 1.0)

    def test_a_dry_gas_past_its_dew_point_drops_the_oil_that_holds_its_mass(self) -> None:
        x, tag, count = switch_water_vapor_row(
            x=[3000.0, 1e-5, RV_SAT + 2e-5], tag=DRY_UNDERSATURATED_GAS
        )
        assert (tag, count) == (DRY_SATURATED, 1)
        assert (1.0 - x[2]) / BO == pytest.approx(2e-5 * F / BG, rel=1e-12)

    @pytest.mark.parametrize(
        ("tag", "x", "column", "clamped"),
        [
            (SATURATED, [3000.0, -1e-5, 0.5], 1, 0.0),
            (DRY_SATURATED, [3000.0, 2.5e-5, 0.5], 1, RVW_SAT),
            (DRY_UNDERSATURATED_GAS, [3000.0, 1e-5, 2e-4], 2, RV_SAT),
        ],
    )
    def test_a_row_that_used_its_switches_is_clamped_and_keeps_its_tag(
        self, tag: int, x: list[float], column: int, clamped: float
    ) -> None:
        out, new_tag, count = switch_water_vapor_row(x=x, tag=tag, switches=3)
        assert (new_tag, count) == (tag, 3)
        assert out[column] == clamped

    def test_a_negative_water_ratio_is_set_to_zero(self) -> None:
        x, tag, _ = switch_water_vapor_row(x=[3000.0, -1e-6, 5e-5], tag=DRY_UNDERSATURATED_GAS)
        assert (tag, x[1]) == (DRY_UNDERSATURATED_GAS, 0.0)


class TestRatioScaleOfDryRows:
    """The scale of a ratio that is an unknown follows the curve of its own regime."""

    def test_a_dry_gas_without_oil_phase_is_scaled_by_its_oil_ratio_curve(self) -> None:
        from bores.solvers.unknowns.variables import fill_ratio_scale

        scale = np.full(2, -1.0)
        fill_ratio_scale(
            tag=np.array([DRY_UNDERSATURATED_GAS, DRY_SATURATED], dtype=np.int8),
            row_to_cell=np.array([1, 0], dtype=np.int32),
            oil_curve=np.zeros(2),
            gas_curve=np.array([20.0, 21.0]),
            water_curve=np.zeros(2),
            water_vapor_curve=np.array([40.0, 41.0]),
            out_scale=scale,
        )
        np.testing.assert_array_equal(scale, [21.0, 0.0])


class TestExtrapolateVariables:
    """A first guess made from the change of the last step."""

    def extrapolate(
        self, *, x: list[list[float]], earlier: list[list[float]], tags: tuple, earlier_tags: tuple
    ) -> np.ndarray:
        moved = np.array(x, dtype=np.float64)
        extrapolate_variables(
            x=moved,
            tag=np.array(tags, dtype=np.int8),
            earlier_x=np.array(earlier, dtype=np.float64),
            earlier_tag=np.array(earlier_tags, dtype=np.int8),
            factor=2.0,
            water_column=1,
            switch_column=2,
            maximum_pressure_change_relative=0.1,
            maximum_saturation_change=0.05,
            presence_saturation=1e-6,
            minimum_pressure=14.7,
        )
        return moved

    def test_the_change_is_carried_on_in_proportion(self) -> None:
        moved = self.extrapolate(
            x=[[1000.0, 0.30, 0.10]],
            earlier=[[990.0, 0.29, 0.11]],
            tags=(SATURATED,),
            earlier_tags=(SATURATED,),
        )

        np.testing.assert_allclose(moved, [[1020.0, 0.32, 0.08]])

    def test_the_changes_are_limited(self) -> None:
        moved = self.extrapolate(
            x=[[1000.0, 0.50, 0.10]],
            earlier=[[500.0, 0.30, 0.10]],
            tags=(SATURATED,),
            earlier_tags=(SATURATED,),
        )

        np.testing.assert_allclose(moved, [[1100.0, 0.55, 0.10]])

    def test_a_row_that_changed_phases_stays(self) -> None:
        start = [[1000.0, 0.30, 0.10]]

        moved = self.extrapolate(
            x=start,
            earlier=[[900.0, 0.20, 500.0]],
            tags=(SATURATED,),
            earlier_tags=(UNDERSATURATED_OIL,),
        )

        np.testing.assert_array_equal(moved, start)

    def test_a_dissolved_ratio_is_not_moved(self) -> None:
        moved = self.extrapolate(
            x=[[1000.0, 0.30, 500.0]],
            earlier=[[990.0, 0.30, 400.0]],
            tags=(UNDERSATURATED_OIL,),
            earlier_tags=(UNDERSATURATED_OIL,),
        )

        np.testing.assert_allclose(moved, [[1020.0, 0.30, 500.0]])

    def test_a_move_that_would_use_up_the_free_gas_keeps_the_saturations(self) -> None:
        moved = self.extrapolate(
            x=[[1000.0, 0.30, 0.02]],
            earlier=[[1000.0, 0.29, 0.05]],
            tags=(SATURATED,),
            earlier_tags=(SATURATED,),
        )

        np.testing.assert_array_equal(moved, [[1000.0, 0.30, 0.02]])
