"""
Interpolation (cubic) of PVT property tables.

A property table is interpolated in stages. First along pressure at every node of the other
axes, then along the remaining axes, one at a time. Each stage uses a shape-preserving cubic
(PCHIP), so a property that rises or falls monotonically along an axis never overshoots between
nodes.

Every lookup returns the value and its exact derivative with respect to pressure from the same
evaluation. The derivative is that of the interpolated surface itself, so it agrees with the
values to rounding error everywhere, including between nodes and across the kinks that tables
with a different bubble point per row contain.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.types import NDimension, NumberArray, OneDimension

__all__ = [
    "build_pchip_2d_derivative_interpolator",
    "build_pchip_2d_interpolator",
    "build_pchip_3d_derivative_interpolator",
    "build_pchip_3d_interpolator",
]


@numba.njit(cache=True, inline="always", error_model="numpy")
def end_slope(
    near_spacing: float,
    next_spacing: float,
    near_secant: float,
    next_secant: float,
    near_secant_rate: float,
    next_secant_rate: float,
) -> tuple[float, float]:
    """
    Computes the slope at the first or last node, and how fast it changes with the data.

    The slope comes from a three-point formula, set to zero if it points the opposite way to the
    nearest secant, and capped at three times that secant if the secant direction changes.
    """
    slope = ((2.0 * near_spacing + next_spacing) * near_secant - near_spacing * next_secant) / (
        near_spacing + next_spacing
    )
    slope_rate = (
        (2.0 * near_spacing + next_spacing) * near_secant_rate - near_spacing * next_secant_rate
    ) / (near_spacing + next_spacing)
    if np.sign(slope) != np.sign(near_secant):
        return 0.0, 0.0
    if np.sign(near_secant) != np.sign(next_secant) and abs(slope) > 3.0 * abs(near_secant):
        return 3.0 * near_secant, 3.0 * near_secant_rate
    return slope, slope_rate


@numba.njit(cache=True, error_model="numpy")
def fit_slopes(
    knots: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    value_rates: npt.NDArray[np.float64],
    slopes: npt.NDArray[np.float64],
    slope_rates: npt.NDArray[np.float64],
) -> None:
    """
    Fits a PCHIP through `values` and stores its slope at each knot.

    `value_rates` is how fast each value changes with the quantity being differentiated, and
    `slope_rates` receives how fast each slope changes with it.
    """
    count = knots.shape[0]
    if count == 2:
        spacing = knots[1] - knots[0]
        slopes[0] = slopes[1] = (values[1] - values[0]) / spacing
        slope_rates[0] = slope_rates[1] = (value_rates[1] - value_rates[0]) / spacing
        return

    first_spacing = knots[1] - knots[0]
    previous_spacing = first_spacing
    previous_secant = (values[1] - values[0]) / first_spacing
    previous_rate = (value_rates[1] - value_rates[0]) / first_spacing
    first_secant, first_rate = previous_secant, previous_rate
    second_spacing, second_secant, second_rate = first_spacing, previous_secant, previous_rate

    for node in range(1, count - 1):
        spacing = knots[node + 1] - knots[node]
        secant = (values[node + 1] - values[node]) / spacing
        rate = (value_rates[node + 1] - value_rates[node]) / spacing
        same_direction = (previous_secant > 0.0 and secant > 0.0) or (
            previous_secant < 0.0 and secant < 0.0
        )
        if same_direction:
            weight_next = 2.0 * spacing + previous_spacing
            weight_previous = spacing + 2.0 * previous_spacing
            denominator = weight_next / previous_secant + weight_previous / secant
            slopes[node] = (weight_next + weight_previous) / denominator
            denominator_rate = -weight_next * previous_rate / (
                previous_secant * previous_secant
            ) - weight_previous * rate / (secant * secant)
            slope_rates[node] = (
                -(weight_next + weight_previous) * denominator_rate / (denominator * denominator)
            )
        else:
            slopes[node] = 0.0
            slope_rates[node] = 0.0
        if node == 1:
            second_spacing, second_secant, second_rate = spacing, secant, rate
        previous_spacing, previous_secant, previous_rate = spacing, secant, rate

    slopes[0], slope_rates[0] = end_slope(
        first_spacing, second_spacing, first_secant, second_secant, first_rate, second_rate
    )
    inner_spacing = knots[count - 2] - knots[count - 3]
    inner_secant = (values[count - 2] - values[count - 3]) / inner_spacing
    inner_rate = (value_rates[count - 2] - value_rates[count - 3]) / inner_spacing
    slopes[count - 1], slope_rates[count - 1] = end_slope(
        previous_spacing, inner_spacing, previous_secant, inner_secant, previous_rate, inner_rate
    )


@numba.njit(cache=True, error_model="numpy")
def evaluate_stage(
    knots: npt.NDArray[np.float64],
    values: npt.NDArray[np.float64],
    value_rates: npt.NDArray[np.float64],
    query: float,
    slopes: npt.NDArray[np.float64],
    slope_rates: npt.NDArray[np.float64],
) -> tuple[float, float]:
    """
    Evaluates the PCHIP through `values` at `query`, and how fast the result changes with
    the quantity `value_rates` describes.

    Outside the knots the end interval's cubic is continued.
    """
    count = knots.shape[0]
    fit_slopes(knots, values, value_rates, slopes, slope_rates)
    interval = np.searchsorted(knots, query, side="right") - 1
    if interval < 0:
        interval = 0
    elif interval > count - 2:
        interval = count - 2
    spacing = knots[interval + 1] - knots[interval]
    t = (query - knots[interval]) / spacing
    t2 = t * t
    t3 = t2 * t
    low = 2.0 * t3 - 3.0 * t2 + 1.0
    low_slope = t3 - 2.0 * t2 + t
    high = -2.0 * t3 + 3.0 * t2
    high_slope = t3 - t2
    value = (
        low * values[interval]
        + low_slope * spacing * slopes[interval]
        + high * values[interval + 1]
        + high_slope * spacing * slopes[interval + 1]
    )
    rate = (
        low * value_rates[interval]
        + low_slope * spacing * slope_rates[interval]
        + high * value_rates[interval + 1]
        + high_slope * spacing * slope_rates[interval + 1]
    )
    return value, rate


@numba.njit(cache=True, error_model="numpy")
def fit_pressure_slopes(
    pressures: npt.NDArray[np.float64], table: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Fits the PCHIP along pressure for every column of `table`, which has one row per pressure."""
    rows, columns = table.shape
    result = np.empty((rows, columns))
    no_rates = np.zeros(rows)
    slopes = np.empty(rows)
    slope_rates = np.empty(rows)
    for column in range(columns):
        fit_slopes(pressures, table[:, column], no_rates, slopes, slope_rates)
        result[:, column] = slopes
    return result


@numba.njit(cache=True, error_model="numpy")
def pressure_stage(
    pressures: npt.NDArray[np.float64],
    table: npt.NDArray[np.float64],
    slopes: npt.NDArray[np.float64],
    pressure: float,
    values: npt.NDArray[np.float64],
    value_rates: npt.NDArray[np.float64],
    first_column: int,
) -> None:
    """
    Evaluates the pressure PCHIP of the columns `first_column` onwards at `pressure`, filling
    `values` with the results and `value_rates` with their derivative with respect to pressure.
    """
    rows = pressures.shape[0]
    interval = np.searchsorted(pressures, pressure, side="right") - 1
    if interval < 0:
        interval = 0
    elif interval > rows - 2:
        interval = rows - 2
    spacing = pressures[interval + 1] - pressures[interval]
    t = (pressure - pressures[interval]) / spacing
    t2 = t * t
    t3 = t2 * t
    low = 2.0 * t3 - 3.0 * t2 + 1.0
    low_slope = t3 - 2.0 * t2 + t
    high = -2.0 * t3 + 3.0 * t2
    high_slope = t3 - t2
    d_low = (6.0 * t2 - 6.0 * t) / spacing
    d_low_slope = (3.0 * t2 - 4.0 * t + 1.0) / spacing
    d_high = (-6.0 * t2 + 6.0 * t) / spacing
    d_high_slope = (3.0 * t2 - 2.0 * t) / spacing
    for index in range(values.shape[0]):
        column = first_column + index
        lower, upper = table[interval, column], table[interval + 1, column]
        lower_slope, upper_slope = slopes[interval, column], slopes[interval + 1, column]
        values[index] = (
            low * lower
            + low_slope * spacing * lower_slope
            + high * upper
            + high_slope * spacing * upper_slope
        )
        value_rates[index] = (
            d_low * lower
            + d_low_slope * spacing * lower_slope
            + d_high * upper
            + d_high_slope * spacing * upper_slope
        )


@numba.njit(parallel=True, cache=True, error_model="numpy")
def evaluate_2d(
    pressures: npt.NDArray[np.float64],
    temperatures: npt.NDArray[np.float64],
    table: npt.NDArray[np.float64],
    slopes: npt.NDArray[np.float64],
    query_pressures: npt.NDArray[np.float64],
    query_temperatures: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Evaluates the pressure-then-temperature interpolation and its pressure derivative."""
    count = query_pressures.shape[0]
    n_temperatures = temperatures.shape[0]
    values = np.empty(count)
    rates = np.empty(count)
    for query in numba.prange(count):
        over_pressure = np.empty(n_temperatures)
        over_pressure_rate = np.empty(n_temperatures)
        pressure_stage(
            pressures, table, slopes, query_pressures[query], over_pressure, over_pressure_rate, 0
        )
        fit = np.empty(n_temperatures)
        fit_rate = np.empty(n_temperatures)
        values[query], rates[query] = evaluate_stage(
            temperatures,
            over_pressure,
            over_pressure_rate,
            query_temperatures[query],
            fit,
            fit_rate,
        )
    return values, rates


@numba.njit(parallel=True, cache=True, error_model="numpy")
def evaluate_3d(
    pressures: npt.NDArray[np.float64],
    temperatures: npt.NDArray[np.float64],
    third_axis: npt.NDArray[np.float64],
    table: npt.NDArray[np.float64],
    slopes: npt.NDArray[np.float64],
    points: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Evaluates the pressure, then third axis, then temperature interpolation and its pressure
    derivative. `table` has one row per pressure and one column per `(temperature, third axis)`
    node, temperature varying slowest.
    """
    count = points.shape[0]
    n_temperatures = temperatures.shape[0]
    n_third = third_axis.shape[0]
    values = np.empty(count)
    rates = np.empty(count)
    for query in numba.prange(count):
        over_pressure = np.empty(n_third)
        over_pressure_rate = np.empty(n_third)
        fit = np.empty(n_third)
        fit_rate = np.empty(n_third)
        over_third = np.empty(n_temperatures)
        over_third_rate = np.empty(n_temperatures)
        for temperature in range(n_temperatures):
            pressure_stage(
                pressures,
                table,
                slopes,
                points[query, 0],
                over_pressure,
                over_pressure_rate,
                temperature * n_third,
            )
            over_third[temperature], over_third_rate[temperature] = evaluate_stage(
                third_axis, over_pressure, over_pressure_rate, points[query, 2], fit, fit_rate
            )
        fit_temperature = np.empty(n_temperatures)
        fit_temperature_rate = np.empty(n_temperatures)
        values[query], rates[query] = evaluate_stage(
            temperatures,
            over_third,
            over_third_rate,
            points[query, 1],
            fit_temperature,
            fit_temperature_rate,
        )
    return values, rates


def check_knots(name: str, knots: npt.NDArray[np.float64]) -> None:
    """Checks that an axis has at least two knots and that they strictly increase."""
    if knots.ndim != 1 or knots.size < 2:
        raise ValidationError(f"`{name}` needs at least two values for interpolation.")
    if not (np.diff(knots) > 0.0).all():
        raise ValidationError(f"`{name}` must be strictly increasing.")


def prepare_2d(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    table: NumberArray[NDimension],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    pressure_knots = np.ascontiguousarray(pressures, dtype=np.float64)
    temperature_knots = np.ascontiguousarray(temperatures, dtype=np.float64)
    values = np.ascontiguousarray(table, dtype=np.float64)
    check_knots("pressures", pressure_knots)
    check_knots("temperatures", temperature_knots)
    if values.shape != (pressure_knots.size, temperature_knots.size):
        raise ValidationError(
            f"The table has shape {values.shape} but the axes give "
            f"({pressure_knots.size}, {temperature_knots.size})."
        )
    return pressure_knots, temperature_knots, values, fit_pressure_slopes(pressure_knots, values)


def build_pchip_2d_interpolator(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    table: NumberArray[NDimension],
    dtype: npt.DTypeLike,
) -> typing.Callable[[NumberArray[NDimension], NumberArray[NDimension]], NumberArray[NDimension]]:
    """
    Builds an interpolator of a property over pressure and temperature.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param table: The property, with shape `(n_pressures, n_temperatures)`.
    :param dtype: Data type of the returned values.
    :returns: A function `(pressure, temperature) -> values` that returns an array shaped like
        its broadcast inputs. Outside the table, the cubic of the nearest interval is continued.
    """
    pressure_knots, temperature_knots, values, slopes = prepare_2d(pressures, temperatures, table)

    def interpolator(
        pressure: NumberArray[NDimension], temperature: NumberArray[NDimension]
    ) -> NumberArray[NDimension]:
        pressure, temperature = np.broadcast_arrays(
            np.asarray(pressure, dtype=np.float64), np.asarray(temperature, dtype=np.float64)
        )
        result, _ = evaluate_2d(
            pressure_knots,
            temperature_knots,
            values,
            slopes,
            np.ascontiguousarray(pressure.ravel()),
            np.ascontiguousarray(temperature.ravel()),
        )
        return typing.cast("NumberArray[NDimension]", result.astype(dtype).reshape(pressure.shape))

    return interpolator


def build_pchip_2d_derivative_interpolator(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    table: NumberArray[NDimension],
    dtype: npt.DTypeLike,
) -> typing.Callable[[NumberArray[NDimension], NumberArray[NDimension]], NumberArray[NDimension]]:
    """
    Builds the derivative of `build_pchip_2d_interpolator`'s result with respect to its first
    axis. For a table indexed by pressure, this is the pressure derivative of the property.

    The derivative is exact for the interpolated surface, not an approximation by differences.

    :param pressures: Knots of the first axis, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param table: The property, with shape `(n_pressures, n_temperatures)`.
    :param dtype: Data type of the returned derivative.
    :returns: A function `(pressure, temperature) -> derivative`.
    """
    pressure_knots, temperature_knots, values, slopes = prepare_2d(pressures, temperatures, table)

    def derivative(
        pressure: NumberArray[NDimension], temperature: NumberArray[NDimension]
    ) -> NumberArray[NDimension]:
        pressure, temperature = np.broadcast_arrays(
            np.asarray(pressure, dtype=np.float64), np.asarray(temperature, dtype=np.float64)
        )
        _, rate = evaluate_2d(
            pressure_knots,
            temperature_knots,
            values,
            slopes,
            np.ascontiguousarray(pressure.ravel()),
            np.ascontiguousarray(temperature.ravel()),
        )
        return typing.cast("NumberArray[NDimension]", rate.astype(dtype).reshape(pressure.shape))

    return derivative


def prepare_3d(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    third_axis: NumberArray[NDimension],
    table: NumberArray[NDimension],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    pressure_knots = np.ascontiguousarray(pressures, dtype=np.float64)
    temperature_knots = np.ascontiguousarray(temperatures, dtype=np.float64)
    third_knots = np.ascontiguousarray(third_axis, dtype=np.float64)
    values = np.asarray(table, dtype=np.float64)
    check_knots("pressures", pressure_knots)
    check_knots("temperatures", temperature_knots)
    check_knots("third axis", third_knots)
    expected = (pressure_knots.size, temperature_knots.size, third_knots.size)
    if values.shape != expected:
        raise ValidationError(f"The table has shape {values.shape} but the axes give {expected}.")
    columns = np.ascontiguousarray(values.reshape(pressure_knots.size, -1))
    return (
        pressure_knots,
        temperature_knots,
        third_knots,
        columns,
        fit_pressure_slopes(pressure_knots, columns),
    )


def build_pchip_3d_interpolator(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    third_axis: NumberArray[NDimension],
    table: NumberArray[NDimension],
    dtype: npt.DTypeLike,
) -> typing.Callable[[NumberArray[NDimension]], NumberArray[OneDimension]]:
    """
    Builds an interpolator of a property over pressure, temperature and a third quantity such as
    salinity or the dissolved gas ratio.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param third_axis: Knots of the third quantity, strictly increasing.
    :param table: The property, with shape `(n_pressures, n_temperatures, n_third)`.
    :param dtype: Data type of the returned values.
    :returns: A function `(points) -> values`, where `points` has shape `(n, 3)` with columns
        pressure, temperature and the third quantity. Outside the table, the cubic of the
        nearest interval is continued.
    """
    pressure_knots, temperature_knots, third_knots, columns, slopes = prepare_3d(
        pressures, temperatures, third_axis, table
    )

    def interpolator(points: NumberArray[NDimension]) -> NumberArray[OneDimension]:
        points = np.ascontiguousarray(np.atleast_2d(np.asarray(points, dtype=np.float64)))
        result, _ = evaluate_3d(
            pressure_knots, temperature_knots, third_knots, columns, slopes, points
        )
        return typing.cast("NumberArray[OneDimension]", result.astype(dtype))

    return interpolator


def build_pchip_3d_derivative_interpolator(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    third_axis: NumberArray[NDimension],
    table: NumberArray[NDimension],
    dtype: npt.DTypeLike,
) -> typing.Callable[[NumberArray[NDimension]], NumberArray[OneDimension]]:
    """
    Builds the derivative of `build_pchip_3d_interpolator`'s result with respect to pressure.

    The derivative is exact for the interpolated surface, not an approximation by differences.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param third_axis: Knots of the third quantity, strictly increasing.
    :param table: The property, with shape `(n_pressures, n_temperatures, n_third)`.
    :param dtype: Data type of the returned derivative.
    :returns: A function `(points) -> derivative`, with `points` shaped as for
        `build_pchip_3d_interpolator`.
    """
    pressure_knots, temperature_knots, third_knots, columns, slopes = prepare_3d(
        pressures, temperatures, third_axis, table
    )

    def derivative(points: NumberArray[NDimension]) -> NumberArray[OneDimension]:
        points = np.ascontiguousarray(np.atleast_2d(np.asarray(points, dtype=np.float64)))
        _, rate = evaluate_3d(
            pressure_knots, temperature_knots, third_knots, columns, slopes, points
        )
        return typing.cast("NumberArray[OneDimension]", rate.astype(dtype))

    return derivative
