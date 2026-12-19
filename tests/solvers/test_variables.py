"""Tests for `bores.solvers.variables`."""

import typing

import numba
import numpy as np
import pytest

from bores.solvers.variables import pack_variables, unpack_variables

N_CELLS = 9
ROW_TO_CELL = np.array([0, 2, 3, 5, 6, 8], dtype=np.int32)
SENTINEL = -777.0

SATURATED, UNDERSATURATED_OIL, UNDERSATURATED_GAS, UNDERSATURATED_WATER = 0, 1, 2, 3


class SystemCase(typing.NamedTuple):
    water_column: int
    switch_column: int
    tags: tuple[int, ...]
    has_oil: bool


SYSTEMS = {
    "dead_oil_water": SystemCase(1, -1, (SATURATED,), True),
    "three_phase": SystemCase(1, 2, (SATURATED, UNDERSATURATED_OIL, UNDERSATURATED_GAS), True),
    "gas_water": SystemCase(-1, 1, (SATURATED, UNDERSATURATED_WATER), False),
}


class State(typing.NamedTuple):
    pressure: np.ndarray
    water: np.ndarray
    oil: np.ndarray
    gas: np.ndarray
    solution_gor: np.ndarray
    vaporized: np.ndarray
    dissolved: np.ndarray


def make_state(system: SystemCase, tags: np.ndarray, *, seed: int = 3) -> State:
    """A valid state: each row's saturations sum to one and its tag's quantity is set."""
    rng = np.random.default_rng(seed)
    state = State(*(np.full(N_CELLS, SENTINEL) for _ in range(7)))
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
        tag=tags,
        row_to_cell=ROW_TO_CELL,
        water_column=system.water_column,
        switch_column=system.switch_column,
        out_x=x,
    )
    return x


def unpack(system: SystemCase, tags: np.ndarray, x: np.ndarray) -> State:
    out = State(*(np.full(N_CELLS, SENTINEL) for _ in range(7)))
    unpack_variables(
        x=x,
        tag=tags,
        row_to_cell=ROW_TO_CELL,
        has_oil=system.has_oil,
        water_column=system.water_column,
        switch_column=system.switch_column,
        out_pressure=out.pressure,
        out_water_saturation=out.water,
        out_oil_saturation=out.oil,
        out_gas_saturation=out.gas,
        out_solution_gor=out.solution_gor,
        out_vaporized_oil_ratio=out.vaporized,
        out_gas_solubility_in_water=out.dissolved,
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
