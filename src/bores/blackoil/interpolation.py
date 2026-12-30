"""
Interpolation of PVT property tables, multilinear and cubic.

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
from bores.types import (
    AnyDimension,
    Boolean,
    Integer,
    NDimension,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)

__all__ = [
    "ANCHORED_ALONG_PRESSURE",
    "ANCHORED_ALONG_THIRD",
    "NOT_ANCHORED",
    "CubicCurve",
    "LinearTable",
    "build_linear_2d_interpolator",
    "build_linear_3d_interpolator",
    "build_pchip_1d_inverse",
    "build_pchip_2d_derivative_interpolator",
    "build_pchip_2d_interpolator",
    "build_pchip_3d_derivative_interpolator",
    "build_pchip_3d_interpolator",
    "evaluate_anchored_point",
    "evaluate_linear_split",
]


PARALLEL_THRESHOLD = 4096
"""
Queries at or above which a lookup runs on all threads. Below it the serial loop wins, since
waking the thread pool costs more than a few thousand lookups.
"""

CHUNKS_PER_THREAD = 4
"""Runs of queries per thread in a parallel cubic lookup: enough to even out uneven runs, few
enough that the scratch arrays of a run are made rarely."""


@numba.njit(cache=True, inline="always", error_model="numpy")
def compute_cubic_end_slope(
    near_spacing: Number,
    next_spacing: Number,
    near_secant: Number,
    next_secant: Number,
    near_secant_rate: Number,
    next_secant_rate: Number,
) -> tuple[Number, Number]:
    """
    Computes the slope of the cubic at the first or last knot, and how fast that slope changes
    as the data changes.

    The slope comes from a three-point formula. It is set to zero if it points the opposite way
    to the nearest secant, and capped at three times that secant if the direction of the secants
    changes.

    :param near_spacing: Distance from the end knot to its neighbour.
    :param next_spacing: Distance from that neighbour to the one after it.
    :param near_secant: Slope of the straight line between the end knot and its neighbour.
    :param next_secant: Slope of the straight line between the neighbour and the knot after it.
    :param near_secant_rate: How fast `near_secant` changes with the quantity being
        differentiated.
    :param next_secant_rate: How fast `next_secant` changes with the quantity being
        differentiated.
    :returns: The slope at the end knot, and how fast it changes with the quantity being
        differentiated.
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
def fit_cubic_slopes(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    value_rates: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    slope_rates: NumberArray[OneDimension],
    rates: Boolean,
) -> None:
    """
    Fits a shape-preserving cubic through `values` and stores its slope at every knot.

    :param knots: Positions of the data along the axis, strictly increasing.
    :param values: The data at each knot.
    :param value_rates: How fast each value changes with the quantity being differentiated.
        Not read when `rates` is false.
    :param slopes: Output. Receives the slope of the cubic at each knot.
    :param slope_rates: Output. Receives how fast each slope changes with the quantity being
        differentiated. Zeros when `rates` is false.
    :param rates: Whether to carry the derivative along. The slopes are the same either way.
    """
    count = knots.shape[0]
    if count == 2:
        spacing = knots[1] - knots[0]
        slopes[0] = slopes[1] = (values[1] - values[0]) / spacing
        slope_rates[0] = slope_rates[1] = (
            (value_rates[1] - value_rates[0]) / spacing if rates else 0.0
        )
        return

    first_spacing = knots[1] - knots[0]
    previous_spacing = first_spacing
    previous_secant = (values[1] - values[0]) / first_spacing
    previous_rate = (value_rates[1] - value_rates[0]) / first_spacing if rates else 0.0
    first_secant, first_rate = previous_secant, previous_rate
    second_spacing, second_secant, second_rate = first_spacing, previous_secant, previous_rate

    for node in range(1, count - 1):
        spacing = knots[node + 1] - knots[node]
        secant = (values[node + 1] - values[node]) / spacing
        rate = (value_rates[node + 1] - value_rates[node]) / spacing if rates else 0.0
        same_direction = (previous_secant > 0.0 and secant > 0.0) or (
            previous_secant < 0.0 and secant < 0.0
        )
        if same_direction:
            weight_next = 2.0 * spacing + previous_spacing
            weight_previous = spacing + 2.0 * previous_spacing
            denominator = weight_next / previous_secant + weight_previous / secant
            slopes[node] = (weight_next + weight_previous) / denominator
            if rates:
                denominator_rate = -weight_next * previous_rate / (
                    previous_secant * previous_secant
                ) - weight_previous * rate / (secant * secant)
                slope_rates[node] = (
                    -(weight_next + weight_previous)
                    * denominator_rate
                    / (denominator * denominator)
                )
            else:
                slope_rates[node] = 0.0
        else:
            slopes[node] = 0.0
            slope_rates[node] = 0.0

        if node == 1:
            second_spacing, second_secant, second_rate = spacing, secant, rate
        previous_spacing, previous_secant, previous_rate = spacing, secant, rate

    slopes[0], slope_rates[0] = compute_cubic_end_slope(
        near_spacing=first_spacing,
        next_spacing=second_spacing,
        near_secant=first_secant,
        next_secant=second_secant,
        near_secant_rate=first_rate,
        next_secant_rate=second_rate,
    )
    inner_spacing = knots[count - 2] - knots[count - 3]
    inner_secant = (values[count - 2] - values[count - 3]) / inner_spacing
    inner_rate = (
        (value_rates[count - 2] - value_rates[count - 3]) / inner_spacing if rates else 0.0
    )
    slopes[count - 1], slope_rates[count - 1] = compute_cubic_end_slope(
        near_spacing=previous_spacing,
        next_spacing=inner_spacing,
        near_secant=previous_secant,
        next_secant=inner_secant,
        near_secant_rate=previous_rate,
        next_secant_rate=inner_rate,
    )


@numba.njit(cache=True, error_model="numpy")
def evaluate_cubic_with_sensitivity(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    value_rates: NumberArray[OneDimension],
    query: Number,
    slopes: NumberArray[OneDimension],
    slope_rates: NumberArray[OneDimension],
    rates: Boolean,
) -> tuple[Number, Number]:
    """
    Evaluates the shape-preserving cubic through `values` at `query`, and how fast the result
    changes as the data changes.

    Outside the knots, the cubic of the nearest interval is continued.

    :param knots: Positions of the data along the axis, strictly increasing.
    :param values: The data at each knot.
    :param value_rates: How fast each value changes with the quantity being differentiated.
    :param query: Position along the axis to evaluate at.
    :param slopes: Scratch space for the slopes, one per knot. Its contents on entry do not
        matter.
    :param slope_rates: Scratch space for how fast the slopes change, one per knot. Its
        contents on entry do not matter.
    :param rates: Whether to carry the derivative along. The value is the same either way.
    :returns: The interpolated value, and how fast it changes with the quantity being
        differentiated (zero when `rates` is false).
    """
    count = knots.shape[0]
    fit_cubic_slopes(
        knots=knots,
        values=values,
        value_rates=value_rates,
        slopes=slopes,
        slope_rates=slope_rates,
        rates=rates,
    )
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
    rate = 0.0
    if rates:
        rate = (
            low * value_rates[interval]
            + low_slope * spacing * slope_rates[interval]
            + high * value_rates[interval + 1]
            + high_slope * spacing * slope_rates[interval + 1]
        )
    return value, rate


@numba.njit(cache=True, error_model="numpy")
def fit_pressure_cubic_slopes(
    pressures: NumberArray[OneDimension], table: NumberArray[TwoDimensions]
) -> NumberArray[TwoDimensions]:
    """
    Fits the shape-preserving cubic along pressure for every column of a table.

    :param pressures: Pressure knots, strictly increasing.
    :param table: The property, with one row per pressure and one column per combination of
        the other axes.
    :returns: The slope of each column's cubic at every pressure knot, shaped like `table`.
    """
    rows, columns = table.shape
    result = np.empty((rows, columns))
    no_rates = np.zeros(rows)
    slopes = np.empty(rows)
    slope_rates = np.empty(rows)
    for column in range(columns):
        fit_cubic_slopes(
            knots=pressures,
            values=table[:, column],  # type: ignore[arg-type]
            value_rates=no_rates,
            slopes=slopes,
            slope_rates=slope_rates,
            rates=False,
        )
        result[:, column] = slopes
    return result


@numba.njit(cache=True, error_model="numpy")
def evaluate_pressure_cubics(
    pressures: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    pressure: Number,
    values: NumberArray[OneDimension],
    value_rates: NumberArray[OneDimension],
    first_column: Integer,
    rates: Boolean,
) -> None:
    """
    Evaluates the pressure cubic of a run of table columns at one pressure.

    :param pressures: Pressure knots, strictly increasing.
    :param table: The property, with one row per pressure and one column per combination of
        the other axes.
    :param slopes: The slope of each column's cubic at every pressure knot, from
        `fit_pressure_cubic_slopes`.
    :param pressure: The pressure to evaluate at.
    :param values: Output. Receives the property in each column of the run.
    :param value_rates: Output. Receives the derivative of each value with respect to pressure.
    :param first_column: Index of the first column of the run. The run is as long as `values`.
    :param rates: Whether to fill `value_rates`. The values are the same either way.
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
        if rates:
            value_rates[index] = (
                d_low * lower
                + d_low_slope * spacing * lower_slope
                + d_high * upper
                + d_high_slope * spacing * upper_slope
            )


@numba.njit(cache=True, error_model="numpy")
def evaluate_cubic_2d_chunk(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    query_pressures: NumberArray[OneDimension],
    query_temperatures: NumberArray[OneDimension],
    start: Integer,
    stop: Integer,
    rates: Boolean,
    out_values: NumberArray[OneDimension],
    out_rates: NumberArray[OneDimension],
) -> None:
    """
    Interpolates a property over pressure, then temperature, at the points `start` to `stop`.

    The scratch arrays are made once for the whole run of points, not once per point.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param table: The property, with shape `(n_pressures, n_temperatures)`.
    :param slopes: The slope of each temperature column's cubic at every pressure knot, from
        `fit_pressure_cubic_slopes`.
    :param query_pressures: Pressure of each point.
    :param query_temperatures: Temperature of each point, one per entry of `query_pressures`.
    :param start: Index of the first point of the run.
    :param stop: Index after the last point of the run.
    :param rates: Whether to also compute the derivative with respect to pressure.
    :param out_values: Output. Receives the property at each point of the run.
    :param out_rates: Output. Receives the derivative at each point of the run, if `rates`, and
        is not touched otherwise, so it may be empty.
    """
    n_temperatures = temperatures.shape[0]
    over_pressure = np.empty(n_temperatures)
    over_pressure_rate = np.empty(n_temperatures)
    fit = np.empty(n_temperatures)
    fit_rate = np.empty(n_temperatures)
    for query in range(start, stop):
        evaluate_pressure_cubics(
            pressures=pressures,
            table=table,
            slopes=slopes,
            pressure=query_pressures[query],
            values=over_pressure,
            value_rates=over_pressure_rate,
            first_column=0,
            rates=rates,
        )
        value, rate = evaluate_cubic_with_sensitivity(
            knots=temperatures,
            values=over_pressure,
            value_rates=over_pressure_rate,
            query=query_temperatures[query],
            slopes=fit,
            slope_rates=fit_rate,
            rates=rates,
        )
        out_values[query] = value
        if rates:
            out_rates[query] = rate


@numba.njit(cache=True, error_model="numpy")
def evaluate_cubic_2d_serial(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    query_pressures: NumberArray[OneDimension],
    query_temperatures: NumberArray[OneDimension],
    rates: Boolean,
    out_values: NumberArray[OneDimension],
    out_rates: NumberArray[OneDimension],
) -> None:
    """Interpolates at every point, on one thread. See `evaluate_cubic_2d_chunk`."""
    evaluate_cubic_2d_chunk(
        pressures=pressures,
        temperatures=temperatures,
        table=table,
        slopes=slopes,
        query_pressures=query_pressures,
        query_temperatures=query_temperatures,
        start=0,
        stop=query_pressures.shape[0],
        rates=rates,
        out_values=out_values,
        out_rates=out_rates,
    )


@numba.njit(parallel=True, cache=True, error_model="numpy")
def evaluate_cubic_2d_parallel(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    query_pressures: NumberArray[OneDimension],
    query_temperatures: NumberArray[OneDimension],
    rates: Boolean,
    chunk_count: Integer,
    out_values: NumberArray[OneDimension],
    out_rates: NumberArray[OneDimension],
) -> None:
    """Interpolates at every point, in `chunk_count` runs across the threads."""
    count = query_pressures.shape[0]
    chunk_size = (count + chunk_count - 1) // chunk_count
    for chunk in numba.prange(chunk_count):
        evaluate_cubic_2d_chunk(
            pressures=pressures,
            temperatures=temperatures,
            table=table,
            slopes=slopes,
            query_pressures=query_pressures,
            query_temperatures=query_temperatures,
            start=min(chunk * chunk_size, count),
            stop=min((chunk + 1) * chunk_size, count),
            rates=rates,
            out_values=out_values,
            out_rates=out_rates,
        )


@numba.njit(cache=True, error_model="numpy")
def evaluate_cubic_3d_chunk(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    third_axis: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    points: NumberArray[TwoDimensions],
    start: Integer,
    stop: Integer,
    rates: Boolean,
    out_values: NumberArray[OneDimension],
    out_rates: NumberArray[OneDimension],
) -> None:
    """
    Interpolates a property over pressure, then the third axis, then temperature, at the points
    `start` to `stop`.

    The scratch arrays are made once for the whole run of points, not once per point.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param third_axis: Knots of the third quantity, strictly increasing.
    :param table: The property, with one row per pressure and one column per
        `(temperature, third axis)` node, temperature varying slowest.
    :param slopes: The slope of each column's cubic at every pressure knot, from
        `fit_pressure_cubic_slopes`.
    :param points: The points to evaluate at, with shape `(n, 3)` and columns pressure,
        temperature and the third quantity.
    :param start: Index of the first point of the run.
    :param stop: Index after the last point of the run.
    :param rates: Whether to also compute the derivative with respect to pressure.
    :param out_values: Output. Receives the property at each point of the run.
    :param out_rates: Output. Receives the derivative at each point of the run, if `rates`, and
        is not touched otherwise, so it may be empty.
    """
    n_temperatures = temperatures.shape[0]
    n_third = third_axis.shape[0]
    over_pressure = np.empty(n_third)
    over_pressure_rate = np.empty(n_third)
    fit = np.empty(n_third)
    fit_rate = np.empty(n_third)
    over_third = np.empty(n_temperatures)
    over_third_rate = np.empty(n_temperatures)
    fit_temperature = np.empty(n_temperatures)
    fit_temperature_rate = np.empty(n_temperatures)
    for query in range(start, stop):
        for temperature in range(n_temperatures):
            evaluate_pressure_cubics(
                pressures=pressures,
                table=table,
                slopes=slopes,
                pressure=points[query, 0],
                values=over_pressure,
                value_rates=over_pressure_rate,
                first_column=temperature * n_third,
                rates=rates,
            )
            over_third[temperature], over_third_rate[temperature] = (
                evaluate_cubic_with_sensitivity(
                    knots=third_axis,
                    values=over_pressure,
                    value_rates=over_pressure_rate,
                    query=points[query, 2],
                    slopes=fit,
                    slope_rates=fit_rate,
                    rates=rates,
                )
            )

        value, rate = evaluate_cubic_with_sensitivity(
            knots=temperatures,
            values=over_third,
            value_rates=over_third_rate,
            query=points[query, 1],
            slopes=fit_temperature,
            slope_rates=fit_temperature_rate,
            rates=rates,
        )
        out_values[query] = value
        if rates:
            out_rates[query] = rate


@numba.njit(cache=True, error_model="numpy")
def evaluate_cubic_3d_serial(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    third_axis: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    points: NumberArray[TwoDimensions],
    rates: Boolean,
    out_values: NumberArray[OneDimension],
    out_rates: NumberArray[OneDimension],
) -> None:
    """Interpolates at every point, on one thread. See `evaluate_cubic_3d_chunk`."""
    evaluate_cubic_3d_chunk(
        pressures=pressures,
        temperatures=temperatures,
        third_axis=third_axis,
        table=table,
        slopes=slopes,
        points=points,
        start=0,
        stop=points.shape[0],
        rates=rates,
        out_values=out_values,
        out_rates=out_rates,
    )


@numba.njit(parallel=True, cache=True, error_model="numpy")
def evaluate_cubic_3d_parallel(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    third_axis: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    points: NumberArray[TwoDimensions],
    rates: Boolean,
    chunk_count: Integer,
    out_values: NumberArray[OneDimension],
    out_rates: NumberArray[OneDimension],
) -> None:
    """Interpolates at every point, in `chunk_count` runs across the threads."""
    count = points.shape[0]
    chunk_size = (count + chunk_count - 1) // chunk_count
    for chunk in numba.prange(chunk_count):
        evaluate_cubic_3d_chunk(
            pressures=pressures,
            temperatures=temperatures,
            third_axis=third_axis,
            table=table,
            slopes=slopes,
            points=points,
            start=min(chunk * chunk_size, count),
            stop=min((chunk + 1) * chunk_size, count),
            rates=rates,
            out_values=out_values,
            out_rates=out_rates,
        )


def dispatch_cubic_evaluation(
    *,
    serial: typing.Any,
    parallel: typing.Any,
    count: Integer,
    arrays: typing.Mapping[str, typing.Any],
    rates: Boolean,
) -> NumberArray[OneDimension]:
    """
    Runs a cubic interpolation kernel over `count` points, serial for few and across the threads
    for many, and returns the value or the derivative.

    :param serial: The serial kernel.
    :param parallel: The parallel kernel, which also takes `chunk_count`.
    :param count: Number of points.
    :param arrays: The knots, table, slopes and points, by the kernel's argument names.
    :param rates: Whether to return the derivative with respect to pressure.
    :returns: A new array of the `count` results.
    """
    out_values = np.empty(count)
    out_rates = np.empty(count if rates else 0)
    if count >= PARALLEL_THRESHOLD:
        parallel(
            **arrays,
            rates=rates,
            chunk_count=CHUNKS_PER_THREAD * numba.get_num_threads(),
            out_values=out_values,
            out_rates=out_rates,
        )
    else:
        serial(**arrays, rates=rates, out_values=out_values, out_rates=out_rates)
    return out_rates if rates else out_values


def validate_knots(*, name: str, knots: NumberArray[OneDimension]) -> None:
    """
    Checks that an axis has at least two knots and that they strictly increase.

    :param name: Name of the axis, used in the error message.
    :param knots: The knots of the axis.
    :raises ValidationError: If the axis has fewer than two knots or they do not strictly
        increase.
    """
    if knots.ndim != 1 or knots.size < 2:
        raise ValidationError(f"`{name}` needs at least two values for interpolation.")
    if not (np.diff(knots) > 0.0).all():
        raise ValidationError(f"`{name}` must be strictly increasing.")


@numba.njit(cache=True, inline="always", error_model="numpy")
def evaluate_hermite_point(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    query: Number,
    derivative: Boolean,
    bounded: Boolean,
) -> Number:
    """
    Evaluates a cubic Hermite curve, or its slope, at one position. Outside the knots the cubic
    of the nearest interval is continued, unless the curve is bounded.

    :param knots: Positions of the data, strictly increasing.
    :param values: The data at each knot.
    :param slopes: The slope of the curve at each knot.
    :param query: Position to evaluate at.
    :param derivative: Return the slope of the curve instead of its value.
    :param bounded: Hold the end values outside the knots, with a slope of zero there.
    :returns: The value or the slope at `query`.
    """
    if bounded:
        if query < knots[0]:
            return 0.0 if derivative else values[0]
        if query > knots[knots.shape[0] - 1]:
            return 0.0 if derivative else values[values.shape[0] - 1]

    interval = np.searchsorted(knots, query, side="right") - 1
    if interval < 0:
        interval = 0
    elif interval > knots.shape[0] - 2:
        interval = knots.shape[0] - 2

    spacing = knots[interval + 1] - knots[interval]
    t = (query - knots[interval]) / spacing
    t2 = t * t
    if derivative:
        return (
            (6.0 * t2 - 6.0 * t) * values[interval]
            + (3.0 * t2 - 4.0 * t + 1.0) * spacing * slopes[interval]
            + (-6.0 * t2 + 6.0 * t) * values[interval + 1]
            + (3.0 * t2 - 2.0 * t) * spacing * slopes[interval + 1]
        ) / spacing
    t3 = t2 * t
    return (
        (2.0 * t3 - 3.0 * t2 + 1.0) * values[interval]
        + (t3 - 2.0 * t2 + t) * spacing * slopes[interval]
        + (-2.0 * t3 + 3.0 * t2) * values[interval + 1]
        + (t3 - t2) * spacing * slopes[interval + 1]
    )


@numba.njit(cache=True, inline="always", error_model="numpy")
def evaluate_hermite_point_and_slope(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    query: Number,
    bounded: Boolean,
) -> tuple[Number, Number]:
    """
    Evaluates a cubic Hermite curve and its slope at one position, from one interval search.

    Each is exactly what `evaluate_hermite_point` returns for it.

    :param knots: Positions of the data, strictly increasing.
    :param values: The data at each knot.
    :param slopes: The slope of the curve at each knot.
    :param query: Position to evaluate at.
    :param bounded: Hold the end values outside the knots, with a slope of zero there.
    :returns: The value and the slope at `query`.
    """
    if bounded:
        if query < knots[0]:
            return values[0], 0.0
        if query > knots[knots.shape[0] - 1]:
            return values[values.shape[0] - 1], 0.0

    interval = np.searchsorted(knots, query, side="right") - 1
    if interval < 0:
        interval = 0
    elif interval > knots.shape[0] - 2:
        interval = knots.shape[0] - 2

    spacing = knots[interval + 1] - knots[interval]
    t = (query - knots[interval]) / spacing
    t2 = t * t
    t3 = t2 * t
    slope = (
        (6.0 * t2 - 6.0 * t) * values[interval]
        + (3.0 * t2 - 4.0 * t + 1.0) * spacing * slopes[interval]
        + (-6.0 * t2 + 6.0 * t) * values[interval + 1]
        + (3.0 * t2 - 2.0 * t) * spacing * slopes[interval + 1]
    ) / spacing
    value = (
        (2.0 * t3 - 3.0 * t2 + 1.0) * values[interval]
        + (t3 - 2.0 * t2 + t) * spacing * slopes[interval]
        + (-2.0 * t3 + 3.0 * t2) * values[interval + 1]
        + (t3 - t2) * spacing * slopes[interval + 1]
    )
    return value, slope


@numba.njit(cache=True, error_model="numpy")
def evaluate_cubic_1d_serial(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    queries: NumberArray[OneDimension],
    derivative: Boolean,
    bounded: Boolean,
    out: NumberArray[OneDimension],
) -> None:
    """Evaluates the curve or its slope at every query, on one thread."""
    for query in range(queries.shape[0]):
        out[query] = evaluate_hermite_point(
            knots=knots,
            values=values,
            slopes=slopes,
            query=queries[query],
            derivative=derivative,
            bounded=bounded,
        )


@numba.njit(parallel=True, cache=True, error_model="numpy")
def evaluate_cubic_1d_parallel(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    queries: NumberArray[OneDimension],
    derivative: Boolean,
    bounded: Boolean,
    out: NumberArray[OneDimension],
) -> None:
    """Evaluates the curve or its slope at every query, across the threads."""
    for query in numba.prange(queries.shape[0]):
        out[query] = evaluate_hermite_point(
            knots=knots,
            values=values,
            slopes=slopes,
            query=queries[query],
            derivative=derivative,
            bounded=bounded,
        )


@numba.njit(cache=True, inline="always", error_model="numpy")
def invert_hermite_point(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    target: Number,
) -> Number:
    """
    Finds the position where an increasing cubic Hermite curve reaches `target`.

    A target outside the range of the data gives the first or last knot. Inside, the interval is
    found from the data and the root is bracketed there and solved by Newton steps that fall
    back to bisection, so it is the exact inverse of the curve that `evaluate_hermite_point` evaluates.

    :param knots: Positions of the data, strictly increasing.
    :param values: The data at each knot, increasing.
    :param slopes: The slope of the curve at each knot, not negative.
    :param target: The value to invert.
    :returns: The position `x` with `curve(x) = target`.
    """
    last = knots.shape[0] - 1
    if not target > values[0]:
        return knots[0]
    if not target < values[last]:
        return knots[last]

    interval = np.searchsorted(values, target, side="right") - 1
    if interval > last - 1:
        interval = last - 1

    spacing = knots[interval + 1] - knots[interval]
    lower, upper = 0.0, 1.0
    t = (target - values[interval]) / (values[interval + 1] - values[interval])
    for _ in range(100):
        t2 = t * t
        t3 = t2 * t
        residual = (
            (2.0 * t3 - 3.0 * t2 + 1.0) * values[interval]
            + (t3 - 2.0 * t2 + t) * spacing * slopes[interval]
            + (-2.0 * t3 + 3.0 * t2) * values[interval + 1]
            + (t3 - t2) * spacing * slopes[interval + 1]
            - target
        )
        if residual > 0.0:
            upper = t
        else:
            lower = t

        slope = (
            (6.0 * t2 - 6.0 * t) * values[interval]
            + (3.0 * t2 - 4.0 * t + 1.0) * spacing * slopes[interval]
            + (-6.0 * t2 + 6.0 * t) * values[interval + 1]
            + (3.0 * t2 - 2.0 * t) * spacing * slopes[interval + 1]
        )
        step = t - residual / slope if slope > 0.0 else -1.0
        if not (lower < step < upper):
            step = 0.5 * (lower + upper)
        if abs(step - t) <= 1e-15 or upper - lower <= 1e-15:
            t = step
            break
        t = step
    return knots[interval] + t * spacing


@numba.njit(cache=True, error_model="numpy")
def invert_cubic_1d_serial(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    targets: NumberArray[OneDimension],
    out: NumberArray[OneDimension],
) -> None:
    """Inverts the curve at every target, on one thread."""
    for target in range(targets.shape[0]):
        out[target] = invert_hermite_point(
            knots=knots, values=values, slopes=slopes, target=targets[target]
        )


@numba.njit(parallel=True, cache=True, error_model="numpy")
def invert_cubic_1d_parallel(
    knots: NumberArray[OneDimension],
    values: NumberArray[OneDimension],
    slopes: NumberArray[OneDimension],
    targets: NumberArray[OneDimension],
    out: NumberArray[OneDimension],
) -> None:
    """Inverts the curve at every target, across the threads."""
    for target in numba.prange(targets.shape[0]):
        out[target] = invert_hermite_point(
            knots=knots, values=values, slopes=slopes, target=targets[target]
        )


def prepare_cubic_1d(
    *, knots: NumberArray[NDimension], values: NumberArray[NDimension]
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Checks the axis and data of a one-axis cubic and fits its slopes.

    :param knots: Positions of the data, strictly increasing.
    :param values: The data at each knot.
    :returns: The knots, the values and the slope at each knot, as contiguous float64 arrays.
    :raises ValidationError: If the axis is too short or does not strictly increase, or the data
        does not match it.
    """
    knot_array = np.ascontiguousarray(knots, dtype=np.float64)
    value_array = np.ascontiguousarray(values, dtype=np.float64)
    validate_knots(name="knots", knots=knot_array)  # type: ignore[arg-type]
    if value_array.shape != knot_array.shape:
        raise ValidationError(
            f"values have shape {value_array.shape} but the knots have shape {knot_array.shape}"
        )
    slopes = np.empty_like(knot_array)
    fit_cubic_slopes(
        knots=knot_array,  # type: ignore[arg-type]
        values=value_array,  # type: ignore[arg-type]
        value_rates=np.zeros_like(knot_array),  # type: ignore[arg-type]
        slopes=slopes,  # type: ignore[arg-type]
        slope_rates=np.empty_like(knot_array),  # type: ignore[arg-type]
        rates=False,
    )
    return knot_array, value_array, slopes  # type: ignore[return-value]


class CubicCurve:
    """
    A shape-preserving cubic through one-axis data, or its exact slope, evaluated by a compiled
    kernel. Outside the knots the cubic of the nearest interval is continued, unless it is bounded.
    """

    def __init__(
        self,
        knots: NumberArray[NDimension],
        values: NumberArray[NDimension],
        *,
        derivative: Boolean = False,
        bounded: Boolean = False,
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        """
        :param knots: Positions of the data, strictly increasing.
        :param values: The data at each knot.
        :param derivative: Evaluate the slope of the cubic instead of its value.
        :param bounded: Hold the end values outside the knots, with a slope of zero there,
            instead of continuing the cubic.
        :param dtype: Data type of the returned values.
        :raises ValidationError: If the axis is too short or does not strictly increase, or the
            data does not match it.
        """
        self.x, self.values, self.slopes = prepare_cubic_1d(knots=knots, values=values)
        """Knots, data and slope of the cubic at each knot."""
        self.derivative = derivative
        """Whether the curve is the slope of the cubic."""
        self.bounded = bounded
        """Whether the end values are held outside the knots."""
        self.dtype = np.dtype(dtype)
        """Data type of the returned values."""

    def __call__(self, x: NumberArray[NDimension]) -> NumberArray[NDimension]:
        """
        Evaluates the curve.

        :param x: Positions to evaluate at.
        :returns: The value or slope at each position, shaped like `x`.
        """
        queries = np.asarray(x, dtype=np.float64)
        flat = np.ascontiguousarray(queries.ravel())
        out = np.empty(flat.shape[0])
        kernel = (
            evaluate_cubic_1d_parallel
            if flat.shape[0] >= PARALLEL_THRESHOLD
            else evaluate_cubic_1d_serial
        )
        kernel(
            knots=self.x,
            values=self.values,
            slopes=self.slopes,
            queries=flat,  # type: ignore[arg-type]
            derivative=self.derivative,
            bounded=self.bounded,
            out=out,
        )
        return typing.cast(
            "NumberArray[NDimension]", out.astype(self.dtype, copy=False).reshape(queries.shape)
        )


def build_pchip_1d_inverse(
    knots: NumberArray[NDimension],
    values: NumberArray[NDimension],
    *,
    dtype: npt.DTypeLike = np.float64,
) -> typing.Callable[[NumberArray[NDimension]], NumberArray[NDimension]]:
    """
    Builds the inverse of a `CubicCurve` for increasing data.

    :param knots: Positions of the data, strictly increasing.
    :param values: The data at each knot, not decreasing. A flat stretch gives its last position.
    :param dtype: Data type of the returned positions.
    :returns: A function `(y) -> x` that returns an array shaped like `y`. A `y` outside the data
        gives the first or last knot.
    :raises ValidationError: If the axis is too short or does not strictly increase, the data
        does not match it, or the data decreases.
    """
    knot_array, value_array, slopes = prepare_cubic_1d(knots=knots, values=values)
    if not np.all(np.diff(value_array) >= 0.0):
        raise ValidationError("values must not decrease to be inverted")

    def inverse(y: NumberArray[NDimension]) -> NumberArray[NDimension]:
        """
        Finds the positions where the curve reaches `y`.

        :param y: Values to invert.
        :returns: The position of each value, shaped like `y`.
        """
        targets = np.asarray(y, dtype=np.float64)
        flat = np.ascontiguousarray(targets.ravel())
        out = np.empty(flat.shape[0])
        kernel = (
            invert_cubic_1d_parallel
            if flat.shape[0] >= PARALLEL_THRESHOLD
            else invert_cubic_1d_serial
        )
        kernel(knots=knot_array, values=value_array, slopes=slopes, targets=flat, out=out)  # type: ignore[arg-type]
        return typing.cast(
            "NumberArray[NDimension]", out.astype(dtype, copy=False).reshape(targets.shape)
        )

    return inverse


def prepare_cubic_2d(
    *,
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    table: NumberArray[NDimension],
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[TwoDimensions],
    NumberArray[TwoDimensions],
]:
    """
    Checks the axes and table of a two-axis interpolation and fits the pressure cubics.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param table: The property, with shape `(n_pressures, n_temperatures)`.
    :returns: The pressure knots, the temperature knots and the table as double-precision
        arrays, and the slope of every column's pressure cubic at each pressure knot.
    :raises ValidationError: If an axis is too short or does not strictly increase, or the
        table does not fit the axes.
    """
    pressure_knots = np.ascontiguousarray(pressures, dtype=np.float64)
    temperature_knots = np.ascontiguousarray(temperatures, dtype=np.float64)
    values = np.ascontiguousarray(table, dtype=np.float64)
    validate_knots(name="pressures", knots=pressure_knots)  # type: ignore[arg-type]
    validate_knots(name="temperatures", knots=temperature_knots)  # type: ignore[arg-type]
    if values.shape != (pressure_knots.size, temperature_knots.size):
        raise ValidationError(
            f"The table has shape {values.shape} but the axes give "
            f"({pressure_knots.size}, {temperature_knots.size})."
        )
    slopes = fit_pressure_cubic_slopes(pressures=pressure_knots, table=values)  # type: ignore[arg-type]
    return pressure_knots, temperature_knots, values, slopes  # type: ignore[return-value]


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
    :raises ValidationError: If an axis is too short or does not strictly increase, or the
        table does not fit the axes.
    """
    pressure_knots, temperature_knots, values, slopes = prepare_cubic_2d(
        pressures=pressures, temperatures=temperatures, table=table
    )

    def interpolator(
        pressure: NumberArray[NDimension], temperature: NumberArray[NDimension]
    ) -> NumberArray[NDimension]:
        """
        Interpolates the property.

        :param pressure: Pressure of each point.
        :param temperature: Temperature of each point, broadcast against `pressure`.
        :returns: The property at each point, shaped like the broadcast inputs.
        """
        pressure, temperature = np.broadcast_arrays(
            np.asarray(pressure, dtype=np.float64),  # type: ignore[arg-type]
            np.asarray(temperature, dtype=np.float64),  # type: ignore[arg-type]
        )
        result = dispatch_cubic_evaluation(
            serial=evaluate_cubic_2d_serial,
            parallel=evaluate_cubic_2d_parallel,
            count=pressure.size,
            arrays=dict(
                pressures=pressure_knots,
                temperatures=temperature_knots,
                table=values,
                slopes=slopes,
                query_pressures=np.ascontiguousarray(pressure.ravel()),
                query_temperatures=np.ascontiguousarray(temperature.ravel()),
            ),
            rates=False,
        )
        return typing.cast(
            "NumberArray[NDimension]", result.astype(dtype, copy=False).reshape(pressure.shape)
        )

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
    :returns: A function `(pressure, temperature) -> derivative` that returns an array shaped
        like its broadcast inputs.
    :raises ValidationError: If an axis is too short or does not strictly increase, or the
        table does not fit the axes.
    """
    pressure_knots, temperature_knots, values, slopes = prepare_cubic_2d(
        pressures=pressures, temperatures=temperatures, table=table
    )

    def derivative(
        pressure: NumberArray[NDimension], temperature: NumberArray[NDimension]
    ) -> NumberArray[NDimension]:
        """
        Differentiates the property with respect to the first axis.

        :param pressure: Position along the first axis of each point.
        :param temperature: Temperature of each point, broadcast against `pressure`.
        :returns: The derivative at each point, shaped like the broadcast inputs.
        """
        pressure, temperature = np.broadcast_arrays(
            np.asarray(pressure, dtype=np.float64),  # type: ignore[arg-type]
            np.asarray(temperature, dtype=np.float64),  # type: ignore[arg-type]
        )
        rate = dispatch_cubic_evaluation(
            serial=evaluate_cubic_2d_serial,
            parallel=evaluate_cubic_2d_parallel,
            count=pressure.size,
            arrays=dict(
                pressures=pressure_knots,
                temperatures=temperature_knots,
                table=values,
                slopes=slopes,
                query_pressures=np.ascontiguousarray(pressure.ravel()),
                query_temperatures=np.ascontiguousarray(temperature.ravel()),
            ),
            rates=True,
        )
        return typing.cast(
            "NumberArray[NDimension]", rate.astype(dtype, copy=False).reshape(pressure.shape)
        )

    return derivative


def prepare_cubic_3d(
    *,
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    third_axis: NumberArray[NDimension],
    table: NumberArray[NDimension],
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[TwoDimensions],
    NumberArray[TwoDimensions],
]:
    """
    Checks the axes and table of a three-axis interpolation and fits the pressure cubics.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param third_axis: Knots of the third quantity, strictly increasing.
    :param table: The property, with shape `(n_pressures, n_temperatures, n_third)`.
    :returns: The three sets of knots as double-precision arrays, the table flattened to one
        row per pressure and one column per `(temperature, third axis)` node, and the slope of
        every column's pressure cubic at each pressure knot.
    :raises ValidationError: If an axis is too short or does not strictly increase, or the
        table does not fit the axes.
    """
    pressure_knots = np.ascontiguousarray(pressures, dtype=np.float64)
    temperature_knots = np.ascontiguousarray(temperatures, dtype=np.float64)
    third_knots = np.ascontiguousarray(third_axis, dtype=np.float64)
    values = np.asarray(table, dtype=np.float64)
    validate_knots(name="pressures", knots=pressure_knots)  # type: ignore[arg-type]
    validate_knots(name="temperatures", knots=temperature_knots)  # type: ignore[arg-type]
    validate_knots(name="third axis", knots=third_knots)  # type: ignore[arg-type]
    expected = (pressure_knots.size, temperature_knots.size, third_knots.size)
    if values.shape != expected:
        raise ValidationError(f"The table has shape {values.shape} but the axes give {expected}.")
    columns = np.ascontiguousarray(values.reshape(pressure_knots.size, -1))
    slopes = fit_pressure_cubic_slopes(pressures=pressure_knots, table=columns)  # type: ignore[arg-type]
    return pressure_knots, temperature_knots, third_knots, columns, slopes  # type: ignore[return-value]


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
    :raises ValidationError: If an axis is too short or does not strictly increase, or the
        table does not fit the axes.
    """
    pressure_knots, temperature_knots, third_knots, columns, slopes = prepare_cubic_3d(
        pressures=pressures, temperatures=temperatures, third_axis=third_axis, table=table
    )

    def interpolator(points: NumberArray[NDimension]) -> NumberArray[OneDimension]:
        """
        Interpolates the property.

        :param points: The points to evaluate at, with shape `(n, 3)` and columns pressure,
            temperature and the third quantity.
        :returns: The property at each point.
        """
        queries = np.ascontiguousarray(np.atleast_2d(points), dtype=np.float64)
        result = dispatch_cubic_evaluation(
            serial=evaluate_cubic_3d_serial,
            parallel=evaluate_cubic_3d_parallel,
            count=queries.shape[0],
            arrays=dict(
                pressures=pressure_knots,
                temperatures=temperature_knots,
                third_axis=third_knots,
                table=columns,
                slopes=slopes,
                points=queries,
            ),
            rates=False,
        )
        return typing.cast("NumberArray[OneDimension]", result.astype(dtype, copy=False))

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
    :raises ValidationError: If an axis is too short or does not strictly increase, or the
        table does not fit the axes.
    """
    pressure_knots, temperature_knots, third_knots, columns, slopes = prepare_cubic_3d(
        pressures=pressures, temperatures=temperatures, third_axis=third_axis, table=table
    )

    def derivative(points: NumberArray[NDimension]) -> NumberArray[OneDimension]:
        """
        Differentiates the property with respect to pressure.

        :param points: The points to evaluate at, with shape `(n, 3)` and columns pressure,
            temperature and the third quantity.
        :returns: The pressure derivative at each point.
        """
        points = np.ascontiguousarray(np.atleast_2d(np.asarray(points, dtype=np.float64)))  # type: ignore[arg-type]
        queries = np.ascontiguousarray(np.atleast_2d(points), dtype=np.float64)
        rate = dispatch_cubic_evaluation(
            serial=evaluate_cubic_3d_serial,
            parallel=evaluate_cubic_3d_parallel,
            count=queries.shape[0],
            arrays=dict(
                pressures=pressure_knots,
                temperatures=temperature_knots,
                third_axis=third_knots,
                table=columns,
                slopes=slopes,
                points=queries,
            ),
            rates=True,
        )
        return typing.cast("NumberArray[OneDimension]", rate.astype(dtype, copy=False))

    return derivative


@numba.njit(cache=True, inline="always", error_model="numpy")
def find_knot_interval(knots: NumberArray[OneDimension], x: Number) -> Integer:
    """
    Finds the knot interval holding `x`: the largest `i` in `[0, n - 2]` with `knots[i] <= x`.

    A value below the first knot gives the first interval and one at or above the last gives the
    last, so the cell a lookup extrapolates from is always a real one. A binary search, `O(log n)`.

    :param knots: Strictly increasing knots, at least two.
    :param x: The coordinate.
    :returns: The index of the interval's lower knot.
    """
    low = 0
    high = knots.shape[0] - 1
    while high - low > 1:
        middle = (low + high) >> 1
        if knots[middle] <= x:
            low = middle
        else:
            high = middle
    return low


NOT_ANCHORED = 0
"""A linear table that is not one of undersaturated branches."""

ANCHORED_ALONG_PRESSURE = 1
"""A table of branches that run along pressure from their bubble point, one per `Rs` knot."""

ANCHORED_ALONG_THIRD = 2
"""A table of branches that run along `Rv` from the saturated `Rv`, one per pressure knot."""


class LinearTable(typing.NamedTuple):
    """
    What a kernel needs to read a linear table, kept on the interpolator built from it as `table`.
    """

    pressures: NumberArray[OneDimension]
    """Pressure knots."""

    temperatures: NumberArray[OneDimension]
    """Temperature knots."""

    thirds: NumberArray[OneDimension]
    """Knots of the third axis, empty for a 2-D table."""

    values: NumberArray[AnyDimension]
    """The tabulated function, `1 / B` for a reciprocal table."""

    slopes: NumberArray[AnyDimension]
    """`∂g/∂P` of every pressure interval."""

    reciprocal: Boolean
    """Whether `values` holds `g = 1 / B`."""

    quotient: Boolean = False
    """
    Whether `values` holds `1 / (B·μ)` of a viscosity, which is then read as `(1 / B) / values`,
    with the formation volume factor table of the same property.
    """

    anchors: NumberArray[TwoDimensions] = np.zeros((0, 0))  # type: ignore[assignment]
    """The saturated end of each branch of an undersaturated table (`evaluate_anchored_point`)."""

    anchored_along: Integer = NOT_ANCHORED
    """Which axis the branches of an undersaturated table run along, `NOT_ANCHORED` for no branches."""


@numba.njit(cache=True, inline="always", error_model="numpy")
def evaluate_bilinear_point(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    pressure: Number,
    temperature: Number,
    reciprocal: Boolean,
    derivative: Boolean,
) -> float:
    """
    Evaluates a bilinear table at one point, or its slope along pressure.

    The value is held at its end value outside the knots, on both axes. Its slope along pressure
    is the blend over temperature of the slopes of the pressure interval holding the point (held
    at the end temperature outside the knots), and zero outside the pressure knots.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param table: The tabulated function `g`, shape `(n_pressures, n_temperatures)`.
    :param slopes: `∂g/∂P` of every pressure interval at every temperature knot, shape
        `(n_pressures - 1, n_temperatures)`.
    :param pressure: Pressure of the point.
    :param temperature: Temperature of the point.
    :param reciprocal: Whether the table holds `g = 1 / B` and `B`, or `∂B/∂P = -g' / g²`, is
        wanted.
    :param derivative: Whether the slope along pressure is wanted instead of the value.
    :returns: The value or the slope, `NaN` for a `NaN` coordinate.
    """
    if pressure != pressure or temperature != temperature:
        return np.nan
    i = find_knot_interval(knots=pressures, x=pressure)
    j = find_knot_interval(knots=temperatures, x=temperature)
    clamped_temperature = min(max(temperature, temperatures[0]), temperatures[-1])
    toward_next_temperature = (clamped_temperature - temperatures[j]) / (
        temperatures[j + 1] - temperatures[j]
    )
    toward_this_temperature = 1.0 - toward_next_temperature
    slope = 0.0
    if derivative and pressure >= pressures[0] and pressure <= pressures[-1]:
        slope = slopes[i, j] * toward_this_temperature + slopes[i, j + 1] * toward_next_temperature
    if derivative and not reciprocal:
        return slope
    clamped_pressure = min(max(pressure, pressures[0]), pressures[-1])
    toward_next_pressure = (clamped_pressure - pressures[i]) / (pressures[i + 1] - pressures[i])
    at_this_pressure = (
        table[i, j] * toward_this_temperature + table[i, j + 1] * toward_next_temperature
    )
    at_next_pressure = (
        table[i + 1, j] * toward_this_temperature + table[i + 1, j + 1] * toward_next_temperature
    )
    value = (
        at_this_pressure * (1.0 - toward_next_pressure) + at_next_pressure * toward_next_pressure
    )
    if not reciprocal:
        return value
    if derivative:
        return -slope / (value * value)
    return 1.0 / value


@numba.njit(cache=True, error_model="numpy")
def evaluate_linear_2d_serial(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    query_pressures: NumberArray[OneDimension],
    query_temperatures: NumberArray[OneDimension],
    reciprocal: Boolean,
    derivative: Boolean,
    out: NumberArray[OneDimension],
) -> None:
    """Fills `out` with `evaluate_bilinear_point` at every query, on one thread."""
    for query in range(query_pressures.shape[0]):
        out[query] = evaluate_bilinear_point(
            pressures=pressures,
            temperatures=temperatures,
            table=table,
            slopes=slopes,
            pressure=query_pressures[query],
            temperature=query_temperatures[query],
            reciprocal=reciprocal,
            derivative=derivative,
        )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def evaluate_linear_2d_parallel(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    table: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    query_pressures: NumberArray[OneDimension],
    query_temperatures: NumberArray[OneDimension],
    reciprocal: Boolean,
    derivative: Boolean,
    out: NumberArray[OneDimension],
) -> None:
    """Fills `out` with `evaluate_bilinear_point` at every query, across the threads."""
    for query in numba.prange(query_pressures.shape[0]):
        out[query] = evaluate_bilinear_point(
            pressures=pressures,
            temperatures=temperatures,
            table=table,
            slopes=slopes,
            pressure=query_pressures[query],
            temperature=query_temperatures[query],
            reciprocal=reciprocal,
            derivative=derivative,
        )


@numba.njit(cache=True, inline="always", error_model="numpy")
def compute_third_axis_slope(
    table: NumberArray[NDimension],
    thirds: NumberArray[OneDimension],
    i: Integer,
    j: Integer,
    k: Integer,
    p1: Number,
    t1: Number,
) -> Number:
    """
    Returns the slope along the third axis of interval `k`, blended over the cell `(i, j)`.

    :param table: The tabulated function, shape `(n_pressures, n_temperatures, n_thirds)`.
    :param thirds: Knots of the third axis.
    :param i: Pressure cell.
    :param j: Temperature cell.
    :param k: Third-axis interval.
    :param p1: Weight of the upper pressure knot.
    :param t1: Weight of the upper temperature knot.
    :returns: `∂g/∂s` of the trilinear function there.
    """
    p0 = 1.0 - p1
    t0 = 1.0 - t1
    return (
        (
            (table[i, j, k + 1] - table[i, j, k]) * t0
            + (table[i, j + 1, k + 1] - table[i, j + 1, k]) * t1
        )
        * p0
        + (
            (table[i + 1, j, k + 1] - table[i + 1, j, k]) * t0
            + (table[i + 1, j + 1, k + 1] - table[i + 1, j + 1, k]) * t1
        )
        * p1
    ) / (thirds[k + 1] - thirds[k])


@numba.njit(cache=True, error_model="numpy")
def read_branch_along_pressure(
    pressures: NumberArray[OneDimension],
    table: NumberArray[ThreeDimensions],
    slopes: NumberArray[ThreeDimensions],
    pressure: Number,
    j: Integer,
    k: Integer,
    t1: Number,
) -> tuple[Number, Number]:
    """
    Reads the column of one third-axis knot at a pressure, the end interval continuing outside the
    knots.

    :param pressures: Pressure knots.
    :param table: The tabulated function, shape `(n_pressures, n_temperatures, n_thirds)`.
    :param slopes: Its slope along pressure in every pressure interval.
    :param pressure: The pressure to read at.
    :param j: Temperature cell.
    :param k: Third-axis knot.
    :param t1: Weight of the upper temperature knot.
    :returns: The value, and its slope along pressure.
    """
    i = find_knot_interval(knots=pressures, x=pressure)
    t0 = 1.0 - t1
    slope = slopes[i, j, k] * t0 + slopes[i, j + 1, k] * t1
    p1 = (pressure - pressures[i]) / (pressures[i + 1] - pressures[i])
    value = (table[i, j, k] * t0 + table[i, j + 1, k] * t1) * (1.0 - p1) + (
        table[i + 1, j, k] * t0 + table[i + 1, j + 1, k] * t1
    ) * p1
    return value, slope


@numba.njit(cache=True, error_model="numpy")
def read_branch_along_third(
    thirds: NumberArray[OneDimension],
    table: NumberArray[ThreeDimensions],
    third: Number,
    i: Integer,
    j: Integer,
    t1: Number,
) -> tuple[Number, Number]:
    """
    Reads the row of one pressure knot at a third-axis coordinate, the end interval continuing
    outside the knots.

    :param thirds: Knots of the third axis.
    :param table: The tabulated function, shape `(n_pressures, n_temperatures, n_thirds)`.
    :param third: The coordinate to read at.
    :param i: Pressure knot.
    :param j: Temperature cell.
    :param t1: Weight of the upper temperature knot.
    :returns: The value, and its slope along the third axis, the mean of both sides on a knot.
    """
    k = find_knot_interval(knots=thirds, x=third)
    t0 = 1.0 - t1
    lower = table[i, j, k] * t0 + table[i, j + 1, k] * t1
    upper = table[i, j, k + 1] * t0 + table[i, j + 1, k + 1] * t1
    slope = (upper - lower) / (thirds[k + 1] - thirds[k])
    value = lower + slope * (third - thirds[k])
    if k > 0 and third == thirds[k]:
        below = table[i, j, k - 1] * t0 + table[i, j + 1, k - 1] * t1
        slope = 0.5 * (slope + (lower - below) / (thirds[k] - thirds[k - 1]))
    return value, slope


@numba.njit(cache=True, error_model="numpy")
def evaluate_anchored_point(
    pressures: NumberArray[OneDimension],
    thirds: NumberArray[OneDimension],
    table: NumberArray[ThreeDimensions],
    slopes: NumberArray[ThreeDimensions],
    anchors: NumberArray[TwoDimensions],
    anchored_along: Integer,
    pressure: Number,
    third: Number,
    j: Integer,
    t1: Number,
) -> tuple[Number, Number, Number]:
    """
    Reads a table of undersaturated branches between two of them, at the same place on each with
    respect to its saturated end.

    Each branch starts on the saturation curve, at its anchor: the bubble point of its `Rs`, or
    the saturated `Rv` of its pressure. Two branches blended at the same pressure (or `Rv`) are
    read at different places with respect to their anchors, so the blend does not meet the
    saturation curve where the point is just saturated, and the property jumps when a cell changes
    regime. Oil is therefore read as far above the bubble point of each branch as it is above its
    own, and gas at the same fraction of the saturated `Rv` of each, which leaves dry gas
    (`Rv = 0`) dry on both. The blend then meets the curve exactly, as the anchor and the
    saturated property are both linear between the two branches.

    :param pressures: Pressure knots.
    :param thirds: `Rs` or `Rv` knots.
    :param table: The tabulated function `g`, shape `(n_pressures, n_temperatures, n_thirds)`.
    :param slopes: `∂g/∂P` of every pressure interval.
    :param anchors: The saturated end of each branch, shape `(n_thirds, n_temperatures)` of
        pressures for `ANCHORED_ALONG_PRESSURE`, `(n_pressures, n_temperatures)` of third-axis
        coordinates for `ANCHORED_ALONG_THIRD`.
    :param anchored_along: `ANCHORED_ALONG_PRESSURE` for branches that run along pressure, one per
        third-axis knot (oil), or `ANCHORED_ALONG_THIRD` for branches that run along the third
        axis, one per pressure knot (gas).
    :param pressure: Pressure of the point.
    :param third: `Rs` or `Rv` of the point.
    :param j: Temperature cell of the point.
    :param t1: Weight of the cell's upper temperature knot.
    :returns: `g`, `∂g/∂P` and `∂g/∂s`, all `NaN` for a `NaN` coordinate.
    """
    if pressure != pressure or third != third or t1 != t1:
        return np.nan, np.nan, np.nan

    t0 = 1.0 - t1
    if anchored_along == ANCHORED_ALONG_PRESSURE:
        k = find_knot_interval(knots=thirds, x=third)
        width = thirds[k + 1] - thirds[k]
        s1 = (third - thirds[k]) / width
        anchor = anchors[k, j] * t0 + anchors[k, j + 1] * t1
        rise = anchors[k + 1, j] * t0 + anchors[k + 1, j + 1] * t1 - anchor
        lower, lower_slope = read_branch_along_pressure(
            pressures=pressures,
            table=table,
            slopes=slopes,
            pressure=pressure - s1 * rise,
            j=j,
            k=k,
            t1=t1,
        )
        upper, upper_slope = read_branch_along_pressure(
            pressures=pressures,
            table=table,
            slopes=slopes,
            pressure=pressure + (1.0 - s1) * rise,
            j=j,
            k=k + 1,
            t1=t1,
        )
        value = lower * (1.0 - s1) + upper * s1
        pressure_slope = lower_slope * (1.0 - s1) + upper_slope * s1
        third_slope = (upper - lower - rise * pressure_slope) / width
        if k > 0 and third == thirds[k]:
            # On a knot the two intervals disagree; take their mean, as a central difference does
            rise = anchor - (anchors[k - 1, j] * t0 + anchors[k - 1, j + 1] * t1)
            below, _ = read_branch_along_pressure(
                pressures=pressures,
                table=table,
                slopes=slopes,
                pressure=pressure - rise,
                j=j,
                k=k - 1,
                t1=t1,
            )
            third_slope = 0.5 * (
                third_slope + (lower - below - rise * pressure_slope) / (thirds[k] - thirds[k - 1])
            )
        return value, pressure_slope, third_slope

    i = find_knot_interval(knots=pressures, x=pressure)
    width = pressures[i + 1] - pressures[i]
    p1 = (pressure - pressures[i]) / width
    lower_anchor = anchors[i, j] * t0 + anchors[i, j + 1] * t1
    upper_anchor = anchors[i + 1, j] * t0 + anchors[i + 1, j + 1] * t1
    rise = upper_anchor - lower_anchor
    anchor = lower_anchor + p1 * rise
    # Where the curve holds nothing there is no fraction of it, so both rows are read at the ratio
    lower_scale, upper_scale, stretch = 1.0, 1.0, 0.0
    if lower_anchor > 0.0 and upper_anchor > 0.0 and anchor > 0.0:
        lower_scale = lower_anchor / anchor
        upper_scale = upper_anchor / anchor
        stretch = -third * rise / (anchor * width)
    lower, lower_slope = read_branch_along_third(
        thirds=thirds, table=table, third=third * lower_scale, i=i, j=j, t1=t1
    )
    upper, upper_slope = read_branch_along_third(
        thirds=thirds, table=table, third=third * upper_scale, i=i + 1, j=j, t1=t1
    )
    value = lower * (1.0 - p1) + upper * p1
    third_slope = lower_slope * lower_scale * (1.0 - p1) + upper_slope * upper_scale * p1
    return value, (upper - lower) / width + stretch * third_slope, third_slope


@numba.njit(cache=True, inline="always", error_model="numpy")
def evaluate_trilinear_point(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    thirds: NumberArray[OneDimension],
    table: NumberArray[NDimension],
    slopes: NumberArray[NDimension],
    pressure: Number,
    temperature: Number,
    third: Number,
    reciprocal: Boolean,
    derivative: Boolean,
    along_third: Boolean,
    anchors: NumberArray[TwoDimensions],
    anchored_along: Integer,
) -> Number:
    """
    Evaluates a trilinear table at one point, or its slope along pressure or the third axis.

    Outside the knots the end cell's linear function continues, on every axis. The slope along
    pressure is the blend over the other two axes of the slopes of the pressure interval holding
    the point, with the same continuation.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param thirds: Knots of the third axis (salinity, or `Rs` or `Rv`), strictly increasing.
    :param table: The tabulated function `g`, shape `(n_pressures, n_temperatures, n_thirds)`.
    :param slopes: `∂g/∂P` of every pressure interval, shape
        `(n_pressures - 1, n_temperatures, n_thirds)`.
    :param pressure: Pressure of the point.
    :param temperature: Temperature of the point.
    :param third: Coordinate of the point on the third axis.
    :param reciprocal: Whether the table holds `g = 1 / B` and `B`, or `∂B/∂P = -g' / g²`, is
        wanted.
    :param derivative: Whether a slope is wanted instead of the value.
    :param along_third: With `derivative`, whether the slope is along the third axis instead of
        pressure. It is the blend over pressure and temperature of the slope of the third-axis
        interval holding the point, with the same continuation.
    :param anchors: The saturated end of each branch, read unless `anchored_along` is
        `NOT_ANCHORED`. See `evaluate_anchored_point`.
    :param anchored_along: `NOT_ANCHORED` for a plain trilinear table, else the axis the branches
        of an undersaturated table run along.
    :returns: The value or the slope, `NaN` for a `NaN` coordinate.
    """
    if pressure != pressure or temperature != temperature or third != third:
        return np.nan

    if anchored_along != NOT_ANCHORED:
        j = find_knot_interval(knots=temperatures, x=temperature)
        value, pressure_slope, third_slope = evaluate_anchored_point(
            pressures=pressures,
            thirds=thirds,
            table=table,  # type: ignore[arg-type]
            slopes=slopes,  # type: ignore[arg-type]
            anchors=anchors,
            anchored_along=anchored_along,
            pressure=pressure,
            third=third,
            j=j,
            t1=(temperature - temperatures[j]) / (temperatures[j + 1] - temperatures[j]),
        )
        if not derivative:
            return 1.0 / value if reciprocal else value
        slope = third_slope if along_third else pressure_slope
        return -slope / (value * value) if reciprocal else slope

    i = find_knot_interval(knots=pressures, x=pressure)
    j = find_knot_interval(knots=temperatures, x=temperature)
    k = find_knot_interval(knots=thirds, x=third)
    t1 = (temperature - temperatures[j]) / (temperatures[j + 1] - temperatures[j])
    t0 = 1.0 - t1
    s1 = (third - thirds[k]) / (thirds[k + 1] - thirds[k])
    s0 = 1.0 - s1
    slope = 0.0
    if derivative and not along_third:
        slope = (slopes[i, j, k] * s0 + slopes[i, j, k + 1] * s1) * t0 + (
            slopes[i, j + 1, k] * s0 + slopes[i, j + 1, k + 1] * s1
        ) * t1
        if not reciprocal:
            return slope

    p1 = (pressure - pressures[i]) / (pressures[i + 1] - pressures[i])
    p0 = 1.0 - p1
    value = (
        (table[i, j, k] * s0 + table[i, j, k + 1] * s1) * t0
        + (table[i, j + 1, k] * s0 + table[i, j + 1, k + 1] * s1) * t1
    ) * p0 + (
        (table[i + 1, j, k] * s0 + table[i + 1, j, k + 1] * s1) * t0
        + (table[i + 1, j + 1, k] * s0 + table[i + 1, j + 1, k + 1] * s1) * t1
    ) * p1

    if derivative and along_third:
        slope = compute_third_axis_slope(table=table, thirds=thirds, i=i, j=j, k=k, p1=p1, t1=t1)
        if k > 0 and third == thirds[k]:
            # On a knot the two intervals disagree; take their mean, as a central difference does
            slope = 0.5 * (
                slope
                + compute_third_axis_slope(
                    table=table, thirds=thirds, i=i, j=j, k=k - 1, p1=p1, t1=t1
                )
            )
        return -slope / (value * value) if reciprocal else slope

    if not reciprocal:
        return value
    if derivative:
        return -slope / (value * value)
    return 1.0 / value


@numba.njit(cache=True, error_model="numpy")
def evaluate_linear_3d_serial(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    thirds: NumberArray[OneDimension],
    table: NumberArray[NDimension],
    slopes: NumberArray[NDimension],
    points: NumberArray[TwoDimensions],
    reciprocal: Boolean,
    derivative: Boolean,
    along_third: Boolean,
    anchors: NumberArray[TwoDimensions],
    anchored_along: Integer,
    out: NumberArray[OneDimension],
) -> None:
    """Fills `out` with `evaluate_trilinear_point` at every row of `points`, on one thread."""
    for query in range(points.shape[0]):
        out[query] = evaluate_trilinear_point(
            pressures=pressures,
            temperatures=temperatures,
            thirds=thirds,
            table=table,
            slopes=slopes,
            pressure=points[query, 0],
            temperature=points[query, 1],
            third=points[query, 2],
            reciprocal=reciprocal,
            derivative=derivative,
            along_third=along_third,
            anchors=anchors,
            anchored_along=anchored_along,
        )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def evaluate_linear_3d_parallel(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    thirds: NumberArray[OneDimension],
    table: NumberArray[NDimension],
    slopes: NumberArray[NDimension],
    points: NumberArray[TwoDimensions],
    reciprocal: Boolean,
    derivative: Boolean,
    along_third: Boolean,
    anchors: NumberArray[TwoDimensions],
    anchored_along: Integer,
    out: NumberArray[OneDimension],
) -> None:
    """Fills `out` with `evaluate_trilinear_point` at every row of `points`, across the threads."""
    for query in numba.prange(points.shape[0]):
        out[query] = evaluate_trilinear_point(
            pressures=pressures,
            temperatures=temperatures,
            thirds=thirds,
            table=table,
            slopes=slopes,
            pressure=points[query, 0],
            temperature=points[query, 1],
            third=points[query, 2],
            reciprocal=reciprocal,
            derivative=derivative,
            along_third=along_third,
            anchors=anchors,
            anchored_along=anchored_along,
        )


@numba.njit(cache=True, error_model="numpy")
def evaluate_linear_split_serial(
    saturated_pressures: NumberArray[OneDimension],
    saturated_temperatures: NumberArray[OneDimension],
    saturated_table: NumberArray[TwoDimensions],
    saturated_slopes: NumberArray[TwoDimensions],
    saturated_reciprocal: Boolean,
    branch_pressures: NumberArray[OneDimension],
    branch_temperatures: NumberArray[OneDimension],
    branch_thirds: NumberArray[OneDimension],
    branch_table: NumberArray[NDimension],
    branch_slopes: NumberArray[NDimension],
    branch_reciprocal: Boolean,
    branch_anchors: NumberArray[TwoDimensions],
    branch_anchored_along: Integer,
    pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    state: NumberArray[OneDimension],
    saturation_pressure: NumberArray[OneDimension],
    regime: NumberArray[OneDimension],
    use_regime: Boolean,
    derivative: Boolean,
    out: NumberArray[OneDimension],
) -> None:
    """
    Fills `out` with a live phase's property or its slope along pressure at each point, reading
    the 2-D table of the saturation curve where the point is saturated and the 3-D table of the
    undersaturated branch, at the point's own `Rs` or `Rv`, where it is not. A point is
    saturated where `regime` says, or where its pressure is at or below its saturation pressure.
    """
    for i in range(pressure.shape[0]):
        saturated = regime[i] != 0 if use_regime else pressure[i] <= saturation_pressure[i]
        if saturated:
            out[i] = evaluate_bilinear_point(
                pressures=saturated_pressures,
                temperatures=saturated_temperatures,
                table=saturated_table,
                slopes=saturated_slopes,
                pressure=pressure[i],
                temperature=temperature[i],
                reciprocal=saturated_reciprocal,
                derivative=derivative,
            )
        else:
            out[i] = evaluate_trilinear_point(
                pressures=branch_pressures,
                temperatures=branch_temperatures,
                thirds=branch_thirds,
                table=branch_table,
                slopes=branch_slopes,
                pressure=pressure[i],
                temperature=temperature[i],
                third=state[i],
                reciprocal=branch_reciprocal,
                derivative=derivative,
                along_third=False,
                anchors=branch_anchors,
                anchored_along=branch_anchored_along,
            )


@numba.njit(cache=True, parallel=True, error_model="numpy")
def evaluate_linear_split_parallel(
    saturated_pressures: NumberArray[OneDimension],
    saturated_temperatures: NumberArray[OneDimension],
    saturated_table: NumberArray[TwoDimensions],
    saturated_slopes: NumberArray[TwoDimensions],
    saturated_reciprocal: Boolean,
    branch_pressures: NumberArray[OneDimension],
    branch_temperatures: NumberArray[OneDimension],
    branch_thirds: NumberArray[OneDimension],
    branch_table: NumberArray[NDimension],
    branch_slopes: NumberArray[NDimension],
    branch_reciprocal: Boolean,
    branch_anchors: NumberArray[TwoDimensions],
    branch_anchored_along: Integer,
    pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    state: NumberArray[OneDimension],
    saturation_pressure: NumberArray[OneDimension],
    regime: NumberArray[OneDimension],
    use_regime: Boolean,
    derivative: Boolean,
    out: NumberArray[OneDimension],
) -> None:
    """As `evaluate_linear_split_serial`, across the threads."""
    for i in numba.prange(pressure.shape[0]):
        saturated = regime[i] != 0 if use_regime else pressure[i] <= saturation_pressure[i]
        if saturated:
            out[i] = evaluate_bilinear_point(
                pressures=saturated_pressures,
                temperatures=saturated_temperatures,
                table=saturated_table,
                slopes=saturated_slopes,
                pressure=pressure[i],
                temperature=temperature[i],
                reciprocal=saturated_reciprocal,
                derivative=derivative,
            )
        else:
            out[i] = evaluate_trilinear_point(
                pressures=branch_pressures,
                temperatures=branch_temperatures,
                thirds=branch_thirds,
                table=branch_table,
                slopes=branch_slopes,
                pressure=pressure[i],
                temperature=temperature[i],
                third=state[i],
                reciprocal=branch_reciprocal,
                derivative=derivative,
                along_third=False,
                anchors=branch_anchors,
                anchored_along=branch_anchored_along,
            )


def evaluate_linear_split(
    saturated: LinearTable,
    branch: LinearTable,
    *,
    pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    state: NumberArray[OneDimension],
    saturation_pressure: NumberArray[OneDimension],
    regime: NumberArray[OneDimension] | None,
    derivative: Boolean,
) -> NumberArray[OneDimension]:
    """
    Reads a live phase's property, or its slope along pressure, at each point in one pass, from
    its saturation-curve table or its undersaturated-branch table (see
    `evaluate_linear_split_serial`).

    :param saturated: The 2-D table of the saturation curve.
    :param branch: The 3-D table of the undersaturated branch.
    :param pressure: Pressure of each point, float64.
    :param temperature: Temperature of each point, float64.
    :param state: `Rs` or `Rv` of each point, float64.
    :param saturation_pressure: Bubble or dew point of each point, float64.
    :param regime: Whether each point is saturated, or `None` to decide from the pressures.
    :param derivative: Whether the slope along pressure is wanted.
    :returns: A new float64 array.
    """
    out = np.empty(pressure.shape[0], dtype=np.float64)
    kernel = (
        evaluate_linear_split_parallel
        if out.shape[0] >= PARALLEL_THRESHOLD
        else evaluate_linear_split_serial
    )
    kernel(
        saturated_pressures=saturated.pressures,
        saturated_temperatures=saturated.temperatures,
        saturated_table=saturated.values,  # type: ignore[arg-type]
        saturated_slopes=saturated.slopes,  # type: ignore[arg-type]
        saturated_reciprocal=saturated.reciprocal,
        branch_pressures=branch.pressures,
        branch_temperatures=branch.temperatures,
        branch_thirds=branch.thirds,
        branch_table=branch.values,
        branch_slopes=branch.slopes,
        branch_reciprocal=branch.reciprocal,
        branch_anchors=branch.anchors,
        branch_anchored_along=branch.anchored_along,
        pressure=pressure,
        temperature=temperature,
        state=state,
        saturation_pressure=saturation_pressure,
        regime=np.empty(0) if regime is None else regime,
        use_regime=regime is not None,
        derivative=derivative,
        out=out,
    )
    return out


def build_linear_2d_interpolator(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    table: NumberArray[NDimension],
    *,
    reciprocal: Boolean = False,
    derivative: Boolean = False,
    dtype: npt.DTypeLike = np.float64,
) -> typing.Callable[[NumberArray[NDimension], NumberArray[NDimension]], NumberArray[NDimension]]:
    """
    Builds a bilinear interpolator of a table over `(pressure, temperature)`, or of its slope
    along pressure, compiled and parallel for large queries.

    The slopes of every pressure interval are computed once here, so a lookup divides nothing but
    the position in its two intervals. Memory is the table and its slopes, as contiguous doubles.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param table: The tabulated function `g`, shape `(n_pressures, n_temperatures)`.
    :param reciprocal: Whether `table` holds `g = 1 / B`, for the interpolator to return `B` (or
        `∂B/∂P`).
    :param derivative: Whether to return `∂/∂P` of the function instead of the function.
    :param dtype: The dtype of what the interpolator returns.
    :returns: A function of query pressures and temperatures (broadcast against each other) that
        returns an array of their shape.
    :raises ValidationError: If an axis is too short or does not strictly increase, or the table
        does not fit the axes.
    """
    pressure_knots = np.ascontiguousarray(pressures, dtype=np.float64)
    temperature_knots = np.ascontiguousarray(temperatures, dtype=np.float64)
    values = np.ascontiguousarray(table, dtype=np.float64)
    validate_knots(name="pressures", knots=pressure_knots)  # type: ignore[arg-type]
    validate_knots(name="temperatures", knots=temperature_knots)  # type: ignore[arg-type]
    if values.shape != (pressure_knots.size, temperature_knots.size):
        raise ValidationError(
            f"The table has shape {values.shape} but the axes give "
            f"({pressure_knots.size}, {temperature_knots.size})."
        )
    slopes = np.ascontiguousarray(np.diff(values, axis=0) / np.diff(pressure_knots)[:, np.newaxis])

    def interpolate(
        pressure: NumberArray[NDimension], temperature: NumberArray[NDimension]
    ) -> NumberArray[NDimension]:
        broadcast_pressure, broadcast_temperature = np.broadcast_arrays(pressure, temperature)
        shape = broadcast_pressure.shape
        flat_pressure = np.ascontiguousarray(broadcast_pressure, dtype=np.float64).reshape(-1)
        flat_temperature = np.ascontiguousarray(broadcast_temperature, dtype=np.float64).reshape(
            -1
        )
        out = np.empty(flat_pressure.shape[0], dtype=np.float64)
        kernel = (
            evaluate_linear_2d_parallel
            if out.shape[0] >= PARALLEL_THRESHOLD
            else evaluate_linear_2d_serial
        )
        kernel(
            pressures=pressure_knots,  # type: ignore[arg-type]
            temperatures=temperature_knots,  # type: ignore[arg-type]
            table=values,  # type: ignore[arg-type]
            slopes=slopes,  # type: ignore[arg-type]
            query_pressures=flat_pressure,  # type: ignore[arg-type]
            query_temperatures=flat_temperature,  # type: ignore[arg-type]
            reciprocal=reciprocal,
            derivative=derivative,
            out=out,  # type: ignore[arg-type]
        )
        return out.reshape(shape).astype(dtype, copy=False)  # type: ignore[return-value]

    interpolate.table = LinearTable(  # type: ignore[attr-defined]
        pressures=pressure_knots,  # type: ignore[arg-type]
        temperatures=temperature_knots,  # type: ignore[arg-type]
        thirds=np.empty(0),
        values=values,  # type: ignore[arg-type]
        slopes=slopes,  # type: ignore[arg-type]
        reciprocal=reciprocal,
    )
    return interpolate


def build_linear_3d_interpolator(
    pressures: NumberArray[NDimension],
    temperatures: NumberArray[NDimension],
    thirds: NumberArray[NDimension],
    table: NumberArray[NDimension],
    *,
    reciprocal: Boolean = False,
    derivative: Boolean = False,
    along_third: Boolean = False,
    anchors: NumberArray[NDimension] | None = None,
    anchored_along: Integer = NOT_ANCHORED,
    dtype: npt.DTypeLike = np.float64,
) -> typing.Callable[[NumberArray[NDimension]], NumberArray[OneDimension]]:
    """
    Builds a trilinear interpolator of a table over `(pressure, temperature, third axis)`, or of
    its slope along pressure, compiled and parallel for large queries.

    Outside the knots the end cell's linear function continues on every axis.

    :param pressures: Pressure knots, strictly increasing.
    :param temperatures: Temperature knots, strictly increasing.
    :param thirds: Knots of the third axis, strictly increasing.
    :param table: The tabulated function `g`, shape `(n_pressures, n_temperatures, n_thirds)`.
    :param reciprocal: Whether `table` holds `g = 1 / B`, for the interpolator to return `B` (or
        `∂B/∂P`).
    :param derivative: Whether to return a slope of the function instead of the function.
    :param along_third: With `derivative`, whether the slope is along the third axis (`∂/∂Rs`
        or `∂/∂Rv` of an undersaturated table) instead of pressure.
    :param anchors: The saturated end of each branch of an undersaturated table, with
        `anchored_along`. The branches are then blended with respect to it, which joins them to
        the saturation curve (`evaluate_anchored_point`).
    :param anchored_along: `ANCHORED_ALONG_PRESSURE`, with `anchors` of shape
        `(n_thirds, n_temperatures)`, `ANCHORED_ALONG_THIRD`, with `(n_pressures, n_temperatures)`,
        or `NOT_ANCHORED` for a plain trilinear table.
    :param dtype: The dtype of what the interpolator returns.
    :returns: A function of an `(n, 3)` array of `(pressure, temperature, third)` points that
        returns the `n` values.
    :raises ValidationError: If an axis is too short or does not strictly increase, or the table
        does not fit the axes.
    """
    pressure_knots = np.ascontiguousarray(pressures, dtype=np.float64)
    temperature_knots = np.ascontiguousarray(temperatures, dtype=np.float64)
    third_knots = np.ascontiguousarray(thirds, dtype=np.float64)
    values = np.ascontiguousarray(table, dtype=np.float64)
    validate_knots(name="pressures", knots=pressure_knots)  # type: ignore[arg-type]
    validate_knots(name="temperatures", knots=temperature_knots)  # type: ignore[arg-type]
    validate_knots(name="third axis", knots=third_knots)  # type: ignore[arg-type]
    expected = (pressure_knots.size, temperature_knots.size, third_knots.size)
    if values.shape != expected:
        raise ValidationError(f"The table has shape {values.shape} but the axes give {expected}.")
    slopes = np.ascontiguousarray(
        np.diff(values, axis=0) / np.diff(pressure_knots)[:, np.newaxis, np.newaxis]
    )
    anchor_values = np.zeros((0, 0))
    if anchored_along != NOT_ANCHORED:
        branches = third_knots if anchored_along == ANCHORED_ALONG_PRESSURE else pressure_knots
        anchor_values = np.ascontiguousarray(anchors, dtype=np.float64)
        if anchor_values.shape != (branches.size, temperature_knots.size):
            raise ValidationError(
                f"The anchors have shape {anchor_values.shape} but the axes give "
                f"({branches.size}, {temperature_knots.size})."
            )

    def interpolate(points: NumberArray[NDimension]) -> NumberArray[OneDimension]:
        queries = np.ascontiguousarray(np.atleast_2d(points), dtype=np.float64)
        out = np.empty(queries.shape[0], dtype=np.float64)
        kernel = (
            evaluate_linear_3d_parallel
            if out.shape[0] >= PARALLEL_THRESHOLD
            else evaluate_linear_3d_serial
        )
        kernel(
            pressures=pressure_knots,  # type: ignore[arg-type]
            temperatures=temperature_knots,  # type: ignore[arg-type]
            thirds=third_knots,  # type: ignore[arg-type]
            table=values,  # type: ignore[arg-type]
            slopes=slopes,  # type: ignore[arg-type]
            points=queries,  # type: ignore[arg-type]
            reciprocal=reciprocal,
            derivative=derivative,
            along_third=along_third,
            anchors=anchor_values,  # type: ignore[arg-type]
            anchored_along=anchored_along,
            out=out,  # type: ignore[arg-type]
        )
        return out.astype(dtype, copy=False)  # type: ignore[return-value]

    interpolate.table = LinearTable(  # type: ignore[attr-defined]
        pressures=pressure_knots,  # type: ignore[arg-type]
        temperatures=temperature_knots,  # type: ignore[arg-type]
        thirds=third_knots,  # type: ignore[arg-type]
        values=values,  # type: ignore[arg-type]
        slopes=slopes,  # type: ignore[arg-type]
        reciprocal=reciprocal,
        anchors=anchor_values,  # type: ignore[arg-type]
        anchored_along=anchored_along,
    )
    return interpolate
