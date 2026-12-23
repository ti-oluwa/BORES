"""What a `PVTTable` query returns does not depend on how the inputs are laid out in memory."""

import typing

import numpy as np
import pytest

from bores.blackoil.pvt.tables import PVTTable
from tests.blackoil.pvt.synthetic_tables import (
    PRESSURES,
    TEMPERATURES,
    build_dead_oil_table,
    build_gas_table,
    build_oil_table,
    build_water_table,
)

COUNT = 24
"""Cells per query, a multiple of 6 so the 2-D layouts divide evenly."""


def make_oil() -> PVTTable:
    return build_oil_table(with_undersaturated_tables=True, dtype=np.dtype(np.float64))


def make_oil_on_compressibility() -> PVTTable:
    return build_oil_table(with_undersaturated_tables=False, dtype=np.dtype(np.float64))


def make_gas() -> PVTTable:
    return build_gas_table(dtype=np.dtype(np.float64))


TABLES: dict[str, typing.Callable[[], PVTTable]] = {
    "live_oil": make_oil,
    "compressibility_oil": make_oil_on_compressibility,
    "wet_gas": make_gas,
}

OIL_PROPERTIES = (
    "formation_volume_factor",
    "db_dp",
    "viscosity",
    "dμ_dp",
    "density",
    "dρ_dp",
    "solution_gas_to_oil_ratio",
    "compressibility",
)
GAS_PROPERTIES = ("formation_volume_factor", "db_dp", "viscosity", "dμ_dp", "density", "dρ_dp")


def make_state(
    table: PVTTable, *, seed: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pressure, temperature, `Rs` or `Rv` and a regime for `COUNT` cells, both regimes present."""
    rng = np.random.default_rng(seed)
    pressure = rng.uniform(PRESSURES[1], PRESSURES[-2], COUNT)
    temperature = rng.uniform(TEMPERATURES[0] + 1.0, TEMPERATURES[-1] - 1.0, COUNT)
    if table._phase.name == "OIL":
        state = rng.uniform(40.0, 700.0, COUNT)
    else:
        state = rng.uniform(1e-5, 9e-5, COUNT)
    saturated = np.arange(COUNT) % 2 == 0
    return pressure, temperature, state, saturated


def query_all(
    table: PVTTable,
    pressure: typing.Any,
    temperature: typing.Any,
    state: typing.Any,
    saturated: typing.Any,
) -> dict[str, typing.Any]:
    """Every property the simulator reads from the table, for the given inputs."""
    results: dict[str, typing.Any] = {}
    if table._phase.name == "OIL":
        bubble_point = table.bubble_point_pressure(temperature=temperature, solution_gor=state)
        results["bubble_point_pressure"] = bubble_point
        arguments = {
            "solution_gor": state,
            "bubble_point_pressure": bubble_point,
            "saturated": saturated,
        }
        names = OIL_PROPERTIES
    else:
        arguments = {"vaporized_oil_ratio": state, "saturated": saturated}
        names = GAS_PROPERTIES
    for name in names:
        results[name] = getattr(table, name)(pressure, temperature, **arguments)
    return results


def assert_same(actual: dict[str, typing.Any], expected: dict[str, typing.Any]) -> None:
    for name, value in expected.items():
        np.testing.assert_array_equal(
            np.asarray(actual[name]), np.asarray(value), err_msg=name, strict=False
        )


@pytest.fixture(params=sorted(TABLES))
def table(request: pytest.FixtureRequest) -> PVTTable:
    return TABLES[request.param]()


class TestInputLayout:
    """A query answers the same for any layout of the same numbers."""

    @pytest.mark.parametrize("layout", ["strided", "fortran", "read_only", "two_dimensional"])
    def test_the_layout_of_the_inputs_does_not_change_the_answer(
        self, table: PVTTable, layout: str
    ) -> None:
        pressure, temperature, state, saturated = make_state(table)
        expected = query_all(table, pressure, temperature, state, saturated)

        if layout == "strided":

            def lay(array: np.ndarray) -> np.ndarray:
                return np.repeat(array, 2)[::2]

        elif layout == "fortran":

            def lay(array: np.ndarray) -> np.ndarray:
                return np.asfortranarray(array.reshape(6, -1))

        elif layout == "read_only":

            def lay(array: np.ndarray) -> np.ndarray:
                copy = array.copy()
                copy.flags.writeable = False
                return copy

        else:

            def lay(array: np.ndarray) -> np.ndarray:
                return array.reshape(6, -1)

        actual = query_all(table, lay(pressure), lay(temperature), lay(state), lay(saturated))
        for name, value in expected.items():
            np.testing.assert_array_equal(
                np.asarray(actual[name]).reshape(-1), np.asarray(value).reshape(-1), err_msg=name
            )

    def test_integer_inputs_answer_as_the_same_values_in_float(self, table: PVTTable) -> None:
        pressure, temperature, state, saturated = make_state(table)
        pressure = np.round(pressure)
        temperature = np.round(temperature)
        if table._phase.name == "OIL":
            state = np.round(state)
        expected = query_all(table, pressure, temperature, state, saturated)
        actual = query_all(
            table,
            pressure.astype(np.int64),
            temperature.astype(np.int64),
            state.astype(np.int64) if table._phase.name == "OIL" else state,
            saturated,
        )
        assert_same(actual, expected)

    def test_a_scalar_oil_state_with_integer_temperatures_is_not_truncated(self) -> None:
        table = make_oil()
        temperature = np.array([160, 200, 240])
        expected = table.bubble_point_pressure(
            temperature=temperature.astype(np.float64), solution_gor=500.7
        )
        actual = table.bubble_point_pressure(temperature=temperature, solution_gor=500.7)
        np.testing.assert_array_equal(actual, expected)


class TestCellsAreIndependent:
    """A query over many cells is the query of each cell alone."""

    @pytest.mark.parametrize("regime", ["mixed", "all_saturated", "all_undersaturated"])
    def test_the_batch_equals_the_cells_one_at_a_time(self, table: PVTTable, regime: str) -> None:
        pressure, temperature, state, saturated = make_state(table)
        if regime == "all_saturated":
            saturated = np.ones(COUNT, dtype=bool)
        elif regime == "all_undersaturated":
            saturated = np.zeros(COUNT, dtype=bool)
        batch = query_all(table, pressure, temperature, state, saturated)
        for cell in range(0, COUNT, 5):
            single = query_all(
                table,
                pressure[cell : cell + 1],
                temperature[cell : cell + 1],
                state[cell : cell + 1],
                saturated[cell : cell + 1],
            )
            for name, value in single.items():
                np.testing.assert_array_equal(
                    np.asarray(batch[name])[cell : cell + 1],
                    np.asarray(value),
                    err_msg=f"{name} cell {cell}",
                )

    def test_a_nan_in_one_cell_stays_in_that_cell(self, table: PVTTable) -> None:
        pressure, temperature, state, saturated = make_state(table)
        expected = query_all(table, pressure, temperature, state, saturated)
        poisoned = pressure.copy()
        poisoned[3] = np.nan
        actual = query_all(table, poisoned, temperature, state, saturated)
        for name in (*OIL_PROPERTIES, "bubble_point_pressure"):
            if name not in expected:
                continue
            clean = np.arange(COUNT) != 3
            np.testing.assert_array_equal(
                np.asarray(actual[name])[clean], np.asarray(expected[name])[clean], err_msg=name
            )


class TestNothingIsShared:
    """A query changes none of its inputs and returns an array of its own."""

    def test_the_inputs_are_unchanged_and_the_results_are_new_arrays(
        self, table: PVTTable
    ) -> None:
        pressure, temperature, state, saturated = make_state(table)
        kept = [array.copy() for array in (pressure, temperature, state, saturated)]
        results = query_all(table, pressure, temperature, state, saturated)
        for before, after in zip(kept, (pressure, temperature, state, saturated), strict=True):
            np.testing.assert_array_equal(before, after)
        for name, value in results.items():
            for array in (pressure, temperature, state):
                assert not np.shares_memory(np.asarray(value), array), name


class TestScalarsAndEmpty:
    """A scalar in is a scalar out, and no cells is no values."""

    def test_scalar_inputs_give_a_scalar_of_the_tables_dtype(self) -> None:
        table = make_oil()
        value = table.formation_volume_factor(
            2500.0, 200.0, solution_gor=300.0, bubble_point_pressure=3000.0, saturated=False
        )
        assert np.ndim(value) == 0
        assert np.asarray(value).dtype == table.dtype

    def test_no_cells_gives_no_values(self, table: PVTTable) -> None:
        empty = np.empty(0)
        results = query_all(table, empty, empty, empty, np.empty(0, dtype=bool))
        for name, value in results.items():
            assert np.asarray(value).size == 0, name


def test_the_water_table_density_ignores_the_layout_of_its_inputs() -> None:
    table = build_water_table(dtype=np.dtype(np.float64))
    pressure = np.linspace(1500.0, 4500.0, 12)
    temperature = np.full(12, 200.0)
    expected = table.density(pressure, temperature)
    strided = table.density(np.repeat(pressure, 2)[::2], np.repeat(temperature, 2)[::2])
    np.testing.assert_array_equal(strided, expected)


def test_a_dead_oil_table_answers_per_cell() -> None:
    table = build_dead_oil_table(np.dtype(np.float64))
    pressure = np.linspace(1500.0, 4500.0, 12)
    temperature = np.full(12, 200.0)
    batch = table.formation_volume_factor(pressure, temperature)
    cells = [
        table.formation_volume_factor(pressure[i : i + 1], temperature[i : i + 1])
        for i in range(12)
    ]
    np.testing.assert_array_equal(batch, np.concatenate([np.atleast_1d(cell) for cell in cells]))
