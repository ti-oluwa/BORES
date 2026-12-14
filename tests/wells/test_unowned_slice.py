"""An unowned slice reads and writes the array it was cut from."""

import numba
import numpy as np
import pytest
from numba.core.errors import TypingError

from bores.wells.resolution.unowned import as_unowned, unowned_slice


@numba.njit
def fill(array, start, stop, value):
    view = unowned_slice(array, start, stop)
    for index in range(len(view)):
        view[index] = value + index
    return len(view)


@numba.njit
def total(array, start, stop):
    view = unowned_slice(array, start, stop)
    result = 0.0
    for index in range(len(view)):
        result += view[index]
    return result


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_a_view_writes_through_to_the_array(dtype):
    array = np.zeros(10, dtype=dtype)
    assert fill(array, 3, 7, 5) == 4
    np.testing.assert_array_equal(array, np.array([0, 0, 0, 5, 6, 7, 8, 0, 0, 0], dtype=dtype))


def test_a_view_reads_the_elements_between_start_and_stop():
    array = np.arange(10, dtype=np.float64)
    assert total(array, 2, 5) == pytest.approx(9.0)


def test_an_empty_view_is_empty():
    assert total(np.arange(5, dtype=np.float64), 2, 2) == pytest.approx(0.0)


def test_a_view_of_a_read_only_array_can_be_read():
    array = np.arange(6, dtype=np.float64)
    array.flags.writeable = False
    assert total(array, 1, 4) == pytest.approx(6.0)


def test_a_view_can_be_passed_to_another_compiled_function():
    @numba.njit
    def double(values):
        for index in range(len(values)):
            values[index] *= 2.0

    @numba.njit
    def double_middle(array):
        double(unowned_slice(array, 1, 4))

    array = np.ones(5)
    double_middle(array)
    np.testing.assert_allclose(array, [1.0, 2.0, 2.0, 2.0, 1.0])


def test_a_view_of_a_two_dimensional_array_is_rejected():
    @numba.njit
    def take(array):
        return unowned_slice(array, 0, 1)

    with pytest.raises(TypingError):
        take(np.zeros((2, 2)))


def test_a_whole_array_view_reads_and_writes_the_array():
    @numba.njit
    def add_one(array):
        view = as_unowned(array)
        for index in range(len(view)):
            view[index] += 1.0
        return len(view)

    array = np.arange(4, dtype=np.float32)
    assert add_one(array) == 4
    np.testing.assert_allclose(array, [1.0, 2.0, 3.0, 4.0])


def test_a_slice_of_a_whole_array_view_is_also_a_view():
    @numba.njit
    def sum_of_slice(array):
        return as_unowned(array)[2:5].sum()

    assert sum_of_slice(np.arange(8, dtype=np.float64)) == pytest.approx(9.0)
