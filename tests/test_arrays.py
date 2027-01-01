"""Tests for `bores.arrays`."""

import numpy as np
import pytest

import bores
from bores.errors import ValidationError
from tests.factories import GRID_SHAPE, make_grid


class TestArray:
    """A flat array of finite numbers, from whatever list of numbers is given."""

    @pytest.mark.parametrize("values", [[1, 2, 3], (1, 2, 3), np.array([1, 2, 3])])
    def test_lists_tuples_and_arrays_give_the_same_array(self, values: object) -> None:
        result = bores.array(values)
        assert result.dtype == np.float64
        np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])

    def test_the_caller_keeps_their_own_array(self) -> None:
        values = np.array([1.0, 2.0])
        bores.array(values)[0] = 5.0
        assert values[0] == 1.0

    @pytest.mark.parametrize(
        "values,message",
        [
            ([1.0, float("nan")], "finite"),
            ([[1.0], [2.0]], "flat"),
            (["a"], "numbers or switches"),
            ([1.5], "whole"),
        ],
    )
    def test_anything_else_is_refused(self, values: object, message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            bores.array(values, dtype=np.int64 if message == "whole" else np.float64)


class TestGridValues:
    """Values laid out over the cells of a grid."""

    def test_one_number_fills_every_cell(self) -> None:
        grid = make_grid()
        np.testing.assert_array_equal(bores.cells(grid, 0.2), np.full(grid.n_cells, 0.2))

    def test_each_layer_gets_its_own_value(self) -> None:
        nx, ny, nz = GRID_SHAPE
        values = list(range(nz))
        result = bores.layers(make_grid(), values).reshape(nz, ny, nx)
        for k in range(nz):
            assert np.all(result[k] == k)

    def test_each_region_gets_its_own_value(self) -> None:
        grid = make_grid()
        region = [2 if cell % 2 else 1 for cell in range(grid.n_cells)]
        result = bores.regions(grid, region, {2: 20.0, 1: 10.0})
        np.testing.assert_array_equal(result, [10.0 * number for number in region])

    def test_a_region_without_a_value_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="3"):
            bores.regions(make_grid(), 3, {1: 1.0})

    @pytest.mark.parametrize("function", [bores.cells, bores.layers])
    def test_the_wrong_number_of_values_is_refused(self, function: object) -> None:
        with pytest.raises(ValidationError, match="values for"):
            function(make_grid(), [1.0] * 1000)  # type: ignore[operator]


class TestTypes:
    def test_switches_stay_switches(self) -> None:
        grid = bores.make_cartesian_grid(nx=2, ny=1, nz=2, dx=1.0, dy=1.0, dz=1.0)

        assert bores.array([True, False]).dtype == np.bool_
        assert bores.cells(grid, True).dtype == np.bool_
        np.testing.assert_array_equal(
            bores.layers(grid, [True, False]), [True, True, False, False]
        )
        assert bores.regions(grid, 1, {1: True}).dtype == np.bool_

    def test_numbers_are_float_unless_asked(self) -> None:
        assert bores.array([1, 2]).dtype == np.float64
        assert bores.array([1, 2], dtype=np.int32).dtype == np.int32
        assert bores.array([0, 1], dtype=bool).dtype == np.bool_

    def test_other_numbers_do_not_become_switches(self) -> None:
        with pytest.raises(ValidationError):
            bores.array([0, 2], dtype=bool)
