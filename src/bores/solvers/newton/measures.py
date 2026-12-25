"""Measures of how far a step moved the unknowns, in one pass and with no temporary arrays."""

import numba
import numpy as np

from bores.types import FloatArray, Number, OneDimension, TwoDimensions

__all__ = ["largest_pressure_change", "largest_saturation_change"]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def largest_pressure_change(
    *, x: FloatArray[TwoDimensions], start_x: FloatArray[TwoDimensions]
) -> Number:
    """
    The largest change of the pressure unknown (column 0) over a step, in any row.

    :param x: Shape `(n_rows, n_variables)` unknowns at the iterate to measure.
    :param start_x: The unknowns at the start of the step, the shape of `x`.
    :returns: The largest absolute change, `nan` if any change is not a number.
    """
    largest = 0.0
    for row in range(x.shape[0]):
        change = abs(x[row, 0] - start_x[row, 0])
        if change != change:
            return np.nan
        if change > largest:
            largest = change
    return largest


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def largest_saturation_change(
    *,
    water: FloatArray[OneDimension],
    gas: FloatArray[OneDimension],
    start_water: FloatArray[OneDimension],
    start_gas: FloatArray[OneDimension],
) -> Number:
    """
    The largest change of a phase saturation over a step, in any cell.

    Oil is what water and gas leave, so its change is their sum.

    :param water: Flat water saturation at the iterate to measure.
    :param gas: Flat gas saturation at the iterate to measure.
    :param start_water: Flat water saturation at the start of the step.
    :param start_gas: Flat gas saturation at the start of the step.
    :returns: The largest absolute water, gas or oil change, `nan` if any is not a number.
    """
    largest = 0.0
    for cell in range(water.shape[0]):
        water_change = water[cell] - start_water[cell]
        gas_change = gas[cell] - start_gas[cell]
        biggest = max(abs(water_change), abs(gas_change), abs(water_change + gas_change))
        if biggest != biggest:
            return np.nan
        if biggest > largest:
            largest = biggest
    return largest
