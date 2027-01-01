"""
Reservoir equilibrium state initialization from EQUIL, explicit deck arrays, or user-supplied arrays.

Precedence per field is:

```
explicit array/keyword -> EQUIL
```

A run that starts from a restart file gives every array from the file: see `load_case(restart=)`.

References:
    The classical fourth-order Runge-Kutta method for ordinary differential equations (any
        numerical analysis text).
    Ertekin, T., Abou-Kassem, J. H. and King, G. R. (2001). Basic Applied Reservoir Simulation. SPE
        Textbook Series, Vol. 7. Society of Petroleum Engineers, Richardson.

Method: the pressure of each phase is found by integrating the hydrostatic gradient `dp/dz = rho(p,
z) g` from the datum, with the classical fourth-order Runge-Kutta scheme. The saturations follow
from capillary-gravity equilibrium: at each depth the capillary pressure that the fluid contacts
ask for is inverted on the cell's capillary pressure curve, limited to the range the curve reaches.
The `Ertekin et al.` text is the general reference for this initialization; it is not cited for an
equation (to verify the chapter).
"""

import functools
import logging
import typing
import warnings

import attrs
import numba
import numpy as np
import numpy.typing as npt

from bores.blackoil.pressure import compute_phase_pressures
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.pvt.tables import PVTTable
from bores.blackoil.satfunc.capillary_pressure.tables import (
    CapillaryPressureTable,
    ThreePhaseCapillaryPressureTable,
    TwoPhaseCapillaryPressureTable,
)
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.scaling.endpoints import (
    CellEndpoints,
    gather_by_region,
    get_capillary_overrides,
    get_table_saturations,
    make_table_axis_buffers,
)
from bores.blackoil.satfunc.scaling.factories import (
    EndpointScaling,
    build_endpoint_scaling,
    capillary_pressure_uses_rock,
    get_leverett_rock_arguments,
    get_maximum_water_capillary_pressure,
    get_table_endpoints,
)
from bores.constants import c
from bores.deck.file import DeckFile
from bores.deck.phases import DeckPhases, declares_phases, read_deck_phases
from bores.errors import ValidationError
from bores.grids.base import CellStatus, Grid
from bores.precision import COMPUTE_DTYPE
from bores.reservoir.equilibrium.regions import (
    DepthTable,
    Equilibrium,
    EquilibriumRegion,
)
from bores.reservoir.mass import compute_masses
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import iterate_regions
from bores.reservoir.rock import Rock
from bores.reservoir.rock.scaling.drainage import DrainageEndpoints
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.reservoir.temperature import Temperature, TemperatureGradient, TemperatureTable
from bores.types import (
    Boolean,
    BooleanArray,
    BooleanCellArray,
    CellArray,
    FluidPhase,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    Phases,
    TwoDimensions,
    UnitSystem,
)
from bores.units import get_hydrostatic_gradient_factor

logger = logging.getLogger(__name__)

__all__ = [
    "EquilibriumArrays",
    "InitialCapillaryPressures",
    "check_absent_oil_field",
    "compute_initial_capillary_pressures",
    "compute_water_phase_pressure",
    "describe_phases",
    "get_active_cells",
    "initial_state_needs_equilibration",
    "initialize_equilibrium_arrays",
    "initialize_reservoir_state",
    "initialize_state_and_rock",
    "initialize_water_gas_state",
    "invert_capillary_pressure_curves",
    "missing_initial_state_arrays",
    "warn_on_inconsistent_phase_state",
    "warn_on_unused_dissolution_data",
]


class EquilibriumArrays(typing.NamedTuple):
    """Per-cell arrays produced by an equilibration algorithm for one region."""

    pressure: CellArray
    water_saturation: CellArray
    gas_saturation: CellArray
    solution_gor: CellArray
    oil_bubble_point_pressure: CellArray
    vaporized_oil_gas_ratio: CellArray
    gas_dew_point_pressure: CellArray
    oil_water_capillary_target: CellArray
    """
    The capillary pressure the cell is in equilibrium at, `Po - Pw` (`Pg - Pw` with no oil), at
    its depth. `NaN` where the algorithm has no water profile, such as a sharp contact.
    """


ColumnValues: typing.TypeAlias = Number | NumberArray[OneDimension]
"""A single value, or the values at a series of depths down a column."""

DensityFunction: typing.TypeAlias = typing.Callable[[ColumnValues, ColumnValues], ColumnValues]
"""
Fluid density at a pressure and a depth, given in that order. Scalars or arrays of the same shape
are accepted, and the density has the shape of its inputs.
"""

PressureDensityFunction: typing.TypeAlias = typing.Callable[[ColumnValues], ColumnValues]
"""Fluid density at a pressure, for depths that were fixed beforehand. See `DepthBinder`."""

DepthBinder: typing.TypeAlias = typing.Callable[[ColumnValues], PressureDensityFunction]
"""
Fixes the depths of a column and returns the density as a function of pressure alone.

Whatever depends on depth only, such as temperature, is worked out once when the depths are
given, instead of on every call of the returned function. It must give the same densities as the
`DensityFunction` it stands in for.
"""


MAXIMUM_HYDROSTATIC_STEPS: Integer = 10_000_000
"""Most integration steps one hydrostatic column may take. A depth that is far too large (a
corrupt cell, or a contact of `1e10`) would otherwise allocate arrays of that many steps."""

CONTACT_PRESSURE_TOLERANCE = 1e-7
"""How far the capillary pressure at a depth may be from an end of its curve and still count as at
that end, which takes up the rounding of the hydrostatic pressures at a contact."""


def count_hydrostatic_steps(
    reference_depth: Number, endpoint_depth: Number, step: Number
) -> Integer:
    """
    Counts the integration steps of a hydrostatic column.

    :param reference_depth: Depth the column starts at.
    :param endpoint_depth: Depth the column ends at.
    :param step: Length of one step.
    :returns: The number of steps, at least 1.
    :raises ValidationError: If a depth is not finite, or the column takes more than
        `MAXIMUM_HYDROSTATIC_STEPS` steps.
    """
    span = abs(endpoint_depth - reference_depth)
    if not np.isfinite(span):
        raise ValidationError(
            f"A hydrostatic column from depth {reference_depth} to {endpoint_depth} has no "
            "finite length. Check the grid and the `EQUIL` contact and datum depths."
        )
    if span / step > MAXIMUM_HYDROSTATIC_STEPS:
        raise ValidationError(
            f"A hydrostatic column from depth {reference_depth:g} to {endpoint_depth:g} needs "
            f"more than MAXIMUM_HYDROSTATIC_STEPS ({MAXIMUM_HYDROSTATIC_STEPS:,}) steps of "
            f"{step:g}. Check the grid and the `EQUIL` contact and datum depths."
        )
    return max(1, int(np.ceil(span / step)))


def _rk4_march(
    density_fn: DensityFunction,
    reference_depth: Number,
    reference_pressure: Number,
    endpoint_depth: Number,
    gradient_factor: Number,
    step: Number = 1.0,
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Integrates `dP/dz = gradient_factor * density_fn(pressure, depth)` from `reference_depth` to
    `endpoint_depth` via fixed-step RK4.

    :returns: `(depths, pressures)`, both ascending in depth and spanning
        `[min(reference_depth, endpoint_depth), max(reference_depth, endpoint_depth)]`.
    :raises ValidationError: If a depth is not finite or the column takes more than
        `MAXIMUM_HYDROSTATIC_STEPS` steps.
    """
    if np.isclose(reference_depth, endpoint_depth):
        return np.array([reference_depth], dtype=COMPUTE_DTYPE), np.array(
            [reference_pressure], dtype=COMPUTE_DTYPE
        )

    direction = 1.0 if endpoint_depth > reference_depth else -1.0
    n_steps = count_hydrostatic_steps(reference_depth, endpoint_depth, step)
    h = direction * abs(endpoint_depth - reference_depth) / n_steps

    depths = np.empty(n_steps + 1, dtype=COMPUTE_DTYPE)
    pressures = np.empty(n_steps + 1, dtype=COMPUTE_DTYPE)
    depths[0], pressures[0] = reference_depth, reference_pressure
    z, p = reference_depth, reference_pressure
    for i in range(n_steps):
        k1 = gradient_factor * density_fn(p, z)  # type: ignore[arg-type]
        k2 = gradient_factor * density_fn(p + 0.5 * h * k1, z + 0.5 * h)  # type: ignore[arg-type]
        k3 = gradient_factor * density_fn(p + 0.5 * h * k2, z + 0.5 * h)  # type: ignore[arg-type]
        k4 = gradient_factor * density_fn(p + h * k3, z + h)  # type: ignore[arg-type]
        p = p + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        z = z + h
        depths[i + 1], pressures[i + 1] = z, p

    if direction < 0:
        depths = depths[::-1]
        pressures = pressures[::-1]
    return depths, pressures


def integrate_hydrostatic_pressure(
    density_fn: DensityFunction,
    reference_depth: Number,
    reference_pressure: Number,
    endpoint_depth: Number,
    gradient_factor: Number,
    step: Number = 1.0,
    bind_depths: DepthBinder | None = None,
    maximum_iterations: Integer | None = None,
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Integrates `dP/dz = gradient_factor * density_fn(pressure, depth)` from `reference_depth`
    to `endpoint_depth`, at the same depths a fixed-step RK4 march with `step` would visit.

    The pressure at every depth is solved for together, so `density_fn` is called a handful of
    times on whole columns instead of four times per step on single values, which is what
    makes the cost of the PVT table lookups bearable on tall columns. Each pass evaluates the
    density along the current pressure profile and integrates it with Simpson's rule, and
    the passes stop once the profile no longer changes. The result has the same fourth-order
    accuracy as RK4. If the passes do not settle (an extreme column), the march falls back to
    `_rk4_march`.

    :param density_fn: Fluid density at the given pressure and depth. It must accept arrays.
    :param bind_depths: Optional. Takes the depths of a column and returns a function that gives
        the density at a pressure for those depths. Everything that depends on depth alone
        (temperature, `RSVD`/`RVVD` values, the bubble point that follows from them) is then
        worked out once per column instead of on every pass. It must agree with `density_fn`.
    :param maximum_iterations: Most passes to settle the profile before the march falls back to
        `_rk4_march`. Defaults to `c.HYDROSTATIC_COLLOCATION_MAX_ITERATIONS`.
    :returns: `(depths, pressures)`, both ascending in depth and spanning
        `[min(reference_depth, endpoint_depth), max(reference_depth, endpoint_depth)]`.
    :raises ValidationError: If a depth is not finite or the column takes more than
        `MAXIMUM_HYDROSTATIC_STEPS` steps.
    """
    if maximum_iterations is None:
        maximum_iterations = c.HYDROSTATIC_COLLOCATION_MAX_ITERATIONS
    fallback = functools.partial(
        _rk4_march,
        density_fn=density_fn,
        reference_depth=reference_depth,
        reference_pressure=reference_pressure,
        endpoint_depth=endpoint_depth,
        gradient_factor=gradient_factor,
        step=step,
    )
    if np.isclose(reference_depth, endpoint_depth):
        return fallback()

    direction = 1.0 if endpoint_depth > reference_depth else -1.0
    n_steps = count_hydrostatic_steps(reference_depth, endpoint_depth, step)
    h = direction * abs(endpoint_depth - reference_depth) / n_steps
    span = abs(endpoint_depth - reference_depth)
    if span > c.MAX_PLAUSIBLE_COLUMN_SPAN:
        warnings.warn(
            f"A hydrostatic column spans {span:g} depth units ({n_steps + 1} integration "
            "depths), which is far taller than any reservoir. A cell with a corrupt depth, such "
            "as one with degenerate geometry, can cause this, and it makes initialization slow. "
            "Check the grid and the `EQUIL` contact and datum depths.",
            UserWarning,
            stacklevel=2,
        )

    node_depths = reference_depth + h * np.arange(n_steps + 1, dtype=np.float64)
    midpoint_depths = node_depths[:-1] + 0.5 * h
    if bind_depths is not None:
        node_density = bind_depths(node_depths)  # type: ignore[arg-type]
        midpoint_density = bind_depths(midpoint_depths)  # type: ignore[arg-type]
    else:
        node_density = functools.partial(density_fn, depth=node_depths)  # type: ignore[call-arg]
        midpoint_density = functools.partial(density_fn, depth=midpoint_depths)  # type: ignore[call-arg]

    pressures = np.full(n_steps + 1, reference_pressure, dtype=np.float64)
    reference_gradient = (
        gradient_factor
        * np.ravel(density_fn(np.array([reference_pressure]), np.array([reference_depth])))[0]  # type: ignore[arg-type]
    )
    pressures += reference_gradient * (node_depths - reference_depth)

    converged = False
    with np.errstate(all="ignore"):
        for _ in range(maximum_iterations):  # type: ignore[arg-type]
            node_gradient = gradient_factor * np.asarray(node_density(pressures), dtype=np.float64)  # type: ignore[arg-type]
            # Cubic Hermite estimate of the pressure at the middle of every step
            midpoint_pressures = 0.5 * (pressures[:-1] + pressures[1:]) + (h / 8.0) * (
                node_gradient[:-1] - node_gradient[1:]
            )
            midpoint_gradient = gradient_factor * np.asarray(
                midpoint_density(midpoint_pressures),  # type: ignore[arg-type]
                dtype=np.float64,
            )
            increments = (h / 6.0) * (
                node_gradient[:-1] + 4.0 * midpoint_gradient + node_gradient[1:]
            )
            updated = np.empty_like(pressures)
            updated[0] = reference_pressure
            np.cumsum(increments, out=updated[1:])
            updated[1:] += reference_pressure
            if not np.all(np.isfinite(updated)):
                break
            # The tolerance sits above the rounding noise of the density in the working dtype
            tolerance = (
                16.0
                * np.finfo(COMPUTE_DTYPE).eps  # type: ignore
                * max(  # type: ignore
                    np.ptp(updated), 1e-3 * abs(reference_pressure)
                )
            )
            change = np.max(np.abs(updated - pressures))
            pressures = updated
            if change <= tolerance:
                converged = True
                break

    if not converged:
        return fallback()

    depths_out = node_depths.astype(COMPUTE_DTYPE)
    pressures_out = pressures.astype(COMPUTE_DTYPE)
    if direction < 0:
        depths_out = depths_out[::-1]
        pressures_out = pressures_out[::-1]
    return depths_out, pressures_out


def _march_full_range(
    density_fn: DensityFunction,
    reference_depth: Number,
    reference_pressure: Number,
    min_depth: Number,
    max_depth: Number,
    gradient_factor: Number,
    step: Number,
    bind_depths: DepthBinder | None = None,
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Returns march `density_fn` outward from `reference_depth` in both directions, covering
    `[min_depth, max_depth]` in one sorted, concatenated profile.
    """
    depths_up, pressures_up = integrate_hydrostatic_pressure(
        density_fn=density_fn,
        reference_depth=reference_depth,
        reference_pressure=reference_pressure,
        endpoint_depth=min_depth,
        gradient_factor=gradient_factor,
        step=step,
        bind_depths=bind_depths,
    )
    depths_down, pressures_down = integrate_hydrostatic_pressure(
        density_fn=density_fn,
        reference_depth=reference_depth,
        reference_pressure=reference_pressure,
        endpoint_depth=max_depth,
        gradient_factor=gradient_factor,
        step=step,
        bind_depths=bind_depths,
    )
    depths = np.concatenate([depths_up[:-1], depths_down], dtype=COMPUTE_DTYPE)
    pressures = np.concatenate([pressures_up[:-1], pressures_down], dtype=COMPUTE_DTYPE)
    return typing.cast("NumberArray[OneDimension]", depths), typing.cast(
        "NumberArray[OneDimension]", pressures
    )


class CapillarySaturations(typing.NamedTuple):
    """Saturations of a cell set recovered from capillary-gravity equilibrium."""

    water_saturation: CellArray
    """Water saturation of each cell."""

    gas_saturation: CellArray
    """Gas saturation of each cell."""

    oil_water_capillary_pressure: CellArray
    """
    Oil-water capillary pressure each cell actually sits at, which is the equilibrium value
    limited to the range the cell's capillary pressure curve can reach.
    """

    oil_water_capillary_target: CellArray
    """
    Oil-water capillary pressure `Po - Pw` that equilibrium asks of each cell, unlimited by its
    curve. `NaN` where there is no water profile.
    """

    gas_oil_capillary_pressure: CellArray
    """
    Gas-oil capillary pressure each cell actually sits at, which is the equilibrium value
    limited to the range the cell's capillary pressure curve can reach.
    """


@numba.njit(cache=True)
def invert_curves(
    saturation_grid: NumberArray[TwoDimensions],
    capillary_pressure_grid: NumberArray[TwoDimensions],
    curve_index: IntArray[OneDimension],
    target_capillary_pressure: NumberArray[OneDimension],
    pressure_falls_when_flat: Boolean,
    prefer_highest_pressure_end: Boolean,
    saturation_out: NumberArray[OneDimension],
    capillary_pressure_out: NumberArray[OneDimension],
) -> None:
    """
    Finds, for every target, the saturation at which its curve reaches that target.

    Curve `curve_index[cell]` of the two grids is the curve of `cell`. The rows are read in
    place, in the direction in which their pressure rises, so no oriented copy of a row is made.
    The results are written to `saturation_out` and `capillary_pressure_out`.
    """
    sample_count = capillary_pressure_grid.shape[1]
    last = sample_count - 1
    for cell in range(target_capillary_pressure.shape[0]):
        row = curve_index[cell]
        target = target_capillary_pressure[cell]

        pressure_change = capillary_pressure_grid[row, last] - capillary_pressure_grid[row, 0]
        if pressure_change == 0:
            descending = pressure_falls_when_flat
        else:
            descending = pressure_change < 0

        # Sample positions of the lowest- and highest-pressure end of the curve
        if descending:
            lowest_position = last
            highest_position = 0
        else:
            lowest_position = 0
            highest_position = last

        lowest_pressure = capillary_pressure_grid[row, lowest_position]
        highest_pressure = capillary_pressure_grid[row, highest_position]
        samples_below_target = 0
        for sample in range(sample_count):
            if capillary_pressure_grid[row, sample] < target:
                samples_below_target += 1

        upper = min(max(samples_below_target, 1), last)
        lower = upper - 1
        if descending:
            lower_position = last - lower
            upper_position = last - upper
        else:
            lower_position = lower
            upper_position = upper

        pressure_lower = capillary_pressure_grid[row, lower_position]
        pressure_span = capillary_pressure_grid[row, upper_position] - pressure_lower
        if pressure_span > 0.0:
            fraction = min(max((target - pressure_lower) / pressure_span, 0.0), 1.0)
        else:
            fraction = 1.0
        saturation_lower = saturation_grid[row, lower_position]
        saturation = saturation_lower + fraction * (
            saturation_grid[row, upper_position] - saturation_lower
        )

        # A cell at a contact sits at the end of a curve with no rise to within rounding, and
        # the side it takes must not depend on the rounding
        at_lowest_end = target <= lowest_pressure + CONTACT_PRESSURE_TOLERANCE
        at_highest_end = target >= highest_pressure - CONTACT_PRESSURE_TOLERANCE
        lowest_end_saturation = saturation_grid[row, lowest_position]
        highest_end_saturation = saturation_grid[row, highest_position]
        if prefer_highest_pressure_end:
            if at_lowest_end:
                saturation = lowest_end_saturation
            if at_highest_end:
                saturation = highest_end_saturation
        else:
            if at_highest_end:
                saturation = highest_end_saturation
            if at_lowest_end:
                saturation = lowest_end_saturation

        saturation_out[cell] = saturation
        capillary_pressure_out[cell] = min(max(target, lowest_pressure), highest_pressure)


def invert_capillary_pressure_curves(
    *,
    saturation_grid: NumberArray[typing.Any],
    capillary_pressure_grid: NumberArray[typing.Any],
    target_capillary_pressure: NumberArray[OneDimension],
    pressure_falls_with_saturation: Boolean,
    prefer_highest_pressure_end: Boolean,
    curve_index: IntArray[OneDimension] | None = None,
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Finds the saturation at which each capillary pressure curve reaches its target pressure.

    Every row of the two grids is one monotonic `Pc(saturation)` curve, sampled at the same
    points. A target above the curve's highest pressure gives the saturation at the
    highest-pressure end, and a target below its lowest pressure gives the saturation at the
    lowest-pressure end, so a curve that cannot reach the target is clamped, never extrapolated.
    A flat curve (for example a table of zeros) has the same pressure at both ends, so which
    end is the highest-pressure one comes from `pressure_falls_with_saturation`, and a target
    exactly equal to its pressure is resolved by `prefer_highest_pressure_end`.

    :param saturation_grid: Saturations the curves are sampled at, shape `(n_curves, n_samples)`.
    :param capillary_pressure_grid: Capillary pressure at each sample, same shape.
    :param target_capillary_pressure: Pressure to invert at, one per target, shape `(n_targets,)`.
    :param pressure_falls_with_saturation: Direction a curve is taken to run in when it is flat,
        which for the oil-water curve is `True` (`Pcow` falls as `Sw` rises) and for the
        gas-oil curve is `False` (`Pcgo` rises with `Sg`). A curve that is not flat runs in
        whichever direction its own values do.
    :param prefer_highest_pressure_end: Which end a target that equals both the lowest and the
        highest pressure of a flat curve resolves to. `True` picks the saturation at the
        highest-pressure end.
    :param curve_index: Row of the grids each target is inverted on, shape `(n_targets,)`, which
        lets targets that share a curve share its row. Target `i` is inverted on row `i` when
        not given, which needs one row per target.
    :returns: `(saturation, capillary_pressure)`, each of shape `(n_targets,)`. The second is the
        target limited to the range of its curve.
    :raises ValidationError: If the grids differ in shape, or `curve_index` does not have one
        entry per target or names a row the grids do not have.
    """
    target = np.asarray(target_capillary_pressure)
    if curve_index is None:
        curve_index = np.arange(target.shape[0])
    if saturation_grid.shape != capillary_pressure_grid.shape or saturation_grid.ndim != 2:
        raise ValidationError(
            "The saturation and capillary pressure grids must be 2-D and have the same shape, got "
            f"{saturation_grid.shape} and {capillary_pressure_grid.shape}."
        )
    if curve_index.shape != target.shape:
        raise ValidationError(
            f"`curve_index` has shape {curve_index.shape} but there are {target.shape} targets."
        )
    if target.size and (curve_index.min() < 0 or curve_index.max() >= saturation_grid.shape[0]):
        raise ValidationError(
            f"`curve_index` must lie in [0, {saturation_grid.shape[0] - 1}], the rows of the grids."
        )

    result_dtype = np.result_type(saturation_grid, capillary_pressure_grid, target)
    saturation = np.empty(target.shape[0], dtype=result_dtype)
    capillary_pressure = np.empty(target.shape[0], dtype=result_dtype)
    invert_curves(
        saturation_grid=saturation_grid,
        capillary_pressure_grid=capillary_pressure_grid,
        curve_index=curve_index,
        target_capillary_pressure=typing.cast("NumberArray[OneDimension]", target),
        pressure_falls_when_flat=bool(pressure_falls_with_saturation),
        prefer_highest_pressure_end=bool(prefer_highest_pressure_end),
        saturation_out=saturation,
        capillary_pressure_out=capillary_pressure,
    )
    return typing.cast(
        "tuple[NumberArray[OneDimension], NumberArray[OneDimension]]",
        (saturation, capillary_pressure),
    )


CAPILLARY_SCALING_FIELDS = (
    "capillary_connate_water",
    "maximum_water",
    "capillary_connate_gas",
    "maximum_gas",
    "maximum_oil_water_capillary_pressure",
    "maximum_gas_oil_capillary_pressure",
)
"""The end-points that move or scale a capillary pressure curve."""


def index_unique_endpoints(
    *endpoints: NumberArray[OneDimension],
) -> tuple[IntArray[OneDimension], tuple[NumberArray[OneDimension], ...]]:
    """
    Groups cells whose endpoint saturations are all the same, since such cells share one
    capillary pressure curve.

    :param endpoints: One array per endpoint saturation, each of shape `(n_cells,)`.
    :returns: `(curve_ids, unique_endpoints)`. `curve_ids[cell]` is the position of the cell's
        endpoints in each of the `unique_endpoints` arrays.
    """
    n_cells = endpoints[0].shape[0]
    # A column that holds one value orders nothing and tells no two cells apart
    varying = [values for values in endpoints if n_cells and not np.all(values == values[0])]
    if not varying:
        return (
            typing.cast("IntArray[OneDimension]", np.zeros(n_cells, dtype=np.intp)),
            typing.cast(
                "tuple[NumberArray[OneDimension], ...]", tuple(values[:1] for values in endpoints)
            ),
        )

    # The first column is the primary key, and `lexsort` takes that one last
    order = np.lexsort(varying[::-1])
    starts = np.zeros(n_cells, dtype=bool)
    starts[0] = True
    for values in varying:
        ordered = values[order]
        starts[1:] |= ordered[1:] != ordered[:-1]

    curve_ids = np.empty(n_cells, dtype=np.intp)
    curve_ids[order] = np.cumsum(starts) - 1
    first_cells = order[starts]
    dtype = np.result_type(*endpoints)
    return (
        typing.cast("IntArray[OneDimension]", curve_ids),
        typing.cast(
            "tuple[NumberArray[OneDimension], ...]",
            tuple(values[first_cells].astype(dtype, copy=False) for values in endpoints),
        ),
    )


def invert_curves_per_cell(
    *,
    curve_ids: IntArray[OneDimension],
    unique_endpoints: tuple[NumberArray[OneDimension], ...],
    target_capillary_pressure: NumberArray[OneDimension],
    build_curves: typing.Callable[
        [tuple[NumberArray[OneDimension], ...]],
        tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]],
    ],
    pressure_falls_with_saturation: Boolean,
    prefer_highest_pressure_end: Boolean,
    saturation_samples: Integer,
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Inverts a capillary pressure curve for every cell, evaluating each distinct curve once.

    :param curve_ids: Distinct curve of each cell, see `index_unique_endpoints`.
    :param unique_endpoints: Endpoint saturations of every distinct curve.
    :param target_capillary_pressure: Pressure to invert at for each cell.
    :param build_curves: Takes the endpoints of some distinct curves and returns their
        saturation and capillary pressure grids, each of shape `(n_curves, saturation_samples)`.
    :param saturation_samples: Number of samples on each curve.
    :returns: `(saturation, capillary_pressure)` of every cell, see `invert_capillary_pressure_curves`.
    """
    n_cells = target_capillary_pressure.shape[0]
    n_curves = unique_endpoints[0].shape[0]
    saturation = np.empty(n_cells, dtype=COMPUTE_DTYPE)
    capillary_pressure = np.empty(n_cells, dtype=COMPUTE_DTYPE)
    # The grids of all the distinct curves are built in one go when they fit the batch size
    inversion_batch_size = c.CAPILLARY_INVERSION_BATCH_SIZE
    chunk_size = (
        n_cells
        if n_curves * saturation_samples <= inversion_batch_size
        else max(1, inversion_batch_size // saturation_samples)
    )
    for start in range(0, n_cells, max(chunk_size, 1)):
        cells = slice(start, min(start + chunk_size, n_cells))
        if chunk_size >= n_cells:
            chunk_endpoints = unique_endpoints
            local_curve_ids = curve_ids
        else:
            used_curves, local_curve_ids = np.unique(curve_ids[cells], return_inverse=True)
            chunk_endpoints = tuple(values[used_curves] for values in unique_endpoints)

        saturation_grid, capillary_pressure_grid = build_curves(chunk_endpoints)  # type: ignore[arg-type]
        saturation[cells], capillary_pressure[cells] = invert_capillary_pressure_curves(
            saturation_grid=saturation_grid,
            capillary_pressure_grid=capillary_pressure_grid,
            target_capillary_pressure=target_capillary_pressure[cells],  # type: ignore[arg-type]
            pressure_falls_with_saturation=pressure_falls_with_saturation,
            prefer_highest_pressure_end=prefer_highest_pressure_end,
            curve_index=local_curve_ids.reshape(-1),
        )
    return (
        typing.cast("NumberArray[OneDimension]", saturation),
        typing.cast("NumberArray[OneDimension]", capillary_pressure),
    )


def get_capillary_endpoint_arrays(
    *,
    rock: Rock,
    scaling: EndpointScaling | None,
    cells: "BooleanArray[OneDimension] | slice",
) -> dict[str, CellArray]:
    """
    Returns the saturation end-points a capillary pressure curve of some cells is evaluated
    with, as the equilibrium functions take them. They are the ones the simulator evaluates
    the curve with: the connate ones (`SWLPC`, `SGLPC`) when end-points scale it, and the rock's
    own arrays when scaling is off.

    :param rock: The rock.
    :param scaling: The resolved end-points of the grid, or `None` if scaling is off.
    :param cells: The cells, as a mask or a slice.
    :returns: `connate_water_saturation`, `residual_oil_saturation_water`,
        `residual_oil_saturation_gas` and `residual_gas_saturation`, one value per cell.
    """
    if scaling is None:
        return typing.cast(
            "dict[str, CellArray]",
            {
                "connate_water_saturation": rock.connate_water_saturation[cells],
                "residual_oil_saturation_water": rock.residual_oil_saturation_water[cells],
                "residual_oil_saturation_gas": rock.residual_oil_saturation_gas[cells],
                "residual_gas_saturation": rock.residual_gas_saturation[cells],
            },
        )
    overrides = get_capillary_overrides(
        endpoints=scaling.select(cells), size=rock.connate_water_saturation[cells].shape[0]
    )
    return {
        "connate_water_saturation": overrides["irreducible_water_saturation"],  # type: ignore[dict-item]
        "residual_oil_saturation_water": overrides["residual_oil_saturation_water"],  # type: ignore[dict-item]
        "residual_oil_saturation_gas": overrides["residual_oil_saturation_gas"],  # type: ignore[dict-item]
        "residual_gas_saturation": overrides["residual_gas_saturation"],  # type: ignore[dict-item]
    }


def get_maximum_water_saturation(
    *,
    rock: Rock,
    scaling: EndpointScaling | None,
    satfunc: SatFunc | None,
    saturation_region: IntCellArray | None,
    n_cells: Integer,
) -> CellArray:
    """
    Returns the largest water saturation each cell's tables reach, which is the water saturation
    of a cell far enough below the water-oil contact.

    It is the resolved end-point (`SWU`) where end-points scale the curves, otherwise the rock's
    `SWU`, otherwise the end of the cell's own relative permeability table, and 1 where there
    is no table.

    :param rock: The rock.
    :param scaling: The resolved end-points of the grid, or `None` if scaling is off.
    :param satfunc: The saturation functions, or `None` without any.
    :param saturation_region: `SATNUM` of every cell, needed to read the tables.
    :param n_cells: Number of cells.
    :returns: The largest water saturation of each cell, shape `(n_cells,)`.
    """
    largest: NumberArray[OneDimension]
    if scaling is not None:
        largest = scaling.drainage.maximum_water
    elif rock.maximum_water_saturation is not None:
        largest = rock.maximum_water_saturation  # type: ignore[assignment]
    elif satfunc is not None and saturation_region is not None:
        largest = gather_by_region(
            regions=saturation_region,
            values={
                int(region): get_table_saturations(satfunc.region(region).relative_permeability)[
                    "maximum_water"
                ]
                for region in np.unique(saturation_region)
            },
        )
    else:
        largest = np.ones(1)
    return typing.cast(
        "CellArray", np.array(np.broadcast_to(largest, (int(n_cells),)), dtype=np.float64)
    )


def get_capillary_overrides_of_cells(
    *,
    rock: Rock,
    scaling: EndpointScaling | None,
    cells: "BooleanArray[OneDimension] | slice",
) -> dict[str, CellArray]:
    """
    Returns the end-points of some cells under the keywords a capillary pressure model is
    evaluated with. See `get_capillary_endpoint_arrays`.
    """
    arrays = get_capillary_endpoint_arrays(rock=rock, scaling=scaling, cells=cells)
    arrays["irreducible_water_saturation"] = arrays.pop("connate_water_saturation")
    return arrays


def get_table_saturation_points(
    *,
    capillary_pressure: CapillaryPressureTable,
    curve: typing.Literal["water", "gas", "gas_water"],
    connate_water_saturation: Number,
) -> NumberArray[OneDimension]:
    """
    Returns the saturations a capillary pressure table is tabulated at, in the saturation its
    curve is inverted over.

    :param capillary_pressure: The capillary pressure table. Anything but a tabulated one has no
        points.
    :param curve: `"water"` for the oil-water curve over water saturation, `"gas"` for the gas-oil
        curve over gas saturation and `"gas_water"` for a two-phase gas-water curve over water
        saturation.
    :param connate_water_saturation: Connate water saturation, which a table indexed by oil
        saturation needs to give gas saturation.
    :returns: The saturations in increasing order, empty if the table has none for this curve.
    """
    table: TwoPhaseCapillaryPressureTable | None
    if isinstance(capillary_pressure, ThreePhaseCapillaryPressureTable):
        if curve == "water":
            table = capillary_pressure.oil_water_table
        elif curve == "gas":
            table = capillary_pressure.gas_oil_table
        else:
            table = None
    elif isinstance(capillary_pressure, TwoPhaseCapillaryPressureTable) and curve == "gas_water":
        table = capillary_pressure
    else:
        table = None

    if table is None:
        return np.empty(0)

    axis = np.asarray(table.reference_saturation, dtype=np.float64)
    phase = table.get_reference_axis_phase()
    if curve == "gas":
        if phase == FluidPhase.GAS:
            points = axis
        elif phase == FluidPhase.OIL:
            points = 1.0 - connate_water_saturation - axis
        else:
            return np.empty(0)
    elif phase == FluidPhase.WATER:
        points = axis
    elif phase in (FluidPhase.OIL, FluidPhase.GAS):
        points = 1.0 - axis
    else:
        return np.empty(0)
    return typing.cast("NumberArray[OneDimension]", np.sort(points))


def get_table_saturation_fractions(
    *,
    capillary_pressure: CapillaryPressureTable,
    curve: typing.Literal["water", "gas", "gas_water"],
    connate_water_saturation: Number,
    fractions: NumberArray[OneDimension],
) -> NumberArray[OneDimension]:
    """
    Returns the fractions of a cell's saturation range that its capillary pressure curve is
    sampled at: the evenly spaced ones, and the ones the table's own saturations fall at.

    A curve that is linear between its table points is then inverted exactly. The water range
    is connate to the largest water saturation and the gas range is zero to `1 - Swc`, so end-point
    scaling moves the table's points to the same fractions.

    :param capillary_pressure: The capillary pressure table.
    :param curve: Which curve, see `get_table_saturation_points`.
    :param connate_water_saturation: Connate water saturation of the cells, which the gas range
        and a table indexed by oil saturation need.
    :param fractions: The evenly spaced fractions, in increasing order.
    :returns: The fractions in increasing order, without repeats.
    """
    points = get_table_saturation_points(
        capillary_pressure=capillary_pressure,
        curve=curve,
        connate_water_saturation=connate_water_saturation,
    )
    if points.size < 2:
        return fractions
    if curve == "gas":
        span = 1.0 - connate_water_saturation
        own = points / span if span > 0.0 else np.empty(0)
    else:
        span = points[-1] - points[0]
        own = (points - points[0]) / span if span > 0.0 else np.empty(0)
    own = own[(own > 0.0) & (own < 1.0)].astype(fractions.dtype, copy=False)
    merged = np.sort(np.concatenate((fractions, own)))
    return typing.cast(
        "NumberArray[OneDimension]", merged[np.concatenate(([True], np.diff(merged) > 1e-9))]
    )


def get_saturations_from_capillary_pressure(
    *,
    depths: CellArray,
    oil_pressure: CellArray,
    connate_water_saturation: CellArray,
    residual_oil_saturation_water: CellArray,
    residual_oil_saturation_gas: CellArray,
    residual_gas_saturation: CellArray,
    capillary_pressure: CapillaryPressureTable,
    water_profile: tuple[npt.NDArray, npt.NDArray] | None,
    gas_profile: tuple[npt.NDArray, npt.NDArray] | None,
    saturation_samples: Integer | None = None,
    scaling: CellEndpoints | None = None,
    rock_overrides: dict[str, CellArray] | None = None,
    maximum_water_saturation: CellArray | None = None,
) -> CapillarySaturations:
    """
    Recovers `Sw(z)` and `Sg(z)` from the capillary pressure the fluids sit at, which gives a
    smooth transition zone instead of a sharp step at each contact.

    The oil-water capillary pressure of a cell is `Po(z) - Pw(z)` and the gas-oil capillary
    pressure is `Pg(z) - Po(z)`, where `Po(z)` is the oil-phase pressure of a continuous oil
    column through the whole reservoir, including the part of it that lies in the gas cap
    and in the aquifer. Each region's `Pcow`/`Pcgo` curves are then inverted at those values.
    Water saturation ranges from connate to the largest water saturation of the cell's tables
    (1 unless they end lower), and gas saturation from 0 to `1 - Swc`, so a cell far enough below
    the water-oil contact holds that largest water saturation, and the oil that is left, and a
    cell far enough above the gas-oil contact holds only gas and connate water.

    The two inversions are independent, so a cell can end up with `Sw + Sg > 1`, which has
    no oil to hold the excess. This happens in a gas cap whose `Pcow` curve still reaches a
    water saturation above connate, and in a thin oil column between two close contacts.
    Such a cell holds no oil, and its water saturation is taken from the gas-water capillary
    pressure `Pg - Pw = Pcow(Sw) + Pcgo(1 - Sw)` instead, with `Sg = 1 - Sw`.

    :param depths: Depth of each cell.
    :param oil_pressure: Oil-phase pressure of each cell along a continuous oil column.
    :param water_profile: Full-column `(depth, pressure)` water pressure profile, or `None`
        when the region has no water-oil contact.
    :param gas_profile: Full-column `(depth, pressure)` gas pressure profile, or `None` when
        the region has no gas-oil contact.
    :param saturation_samples: Number of evenly spaced samples on each cell's capillary pressure
        curve, to which the table's own saturation points are added. Higher values give a more
        accurate inversion at a proportionally higher cost.
        Defaults to the `CAPILLARY_INVERSION_SATURATION_SAMPLES` constant.
    :param scaling: The end-points of these cells, which scale a tabulated curve to each of
        them as the simulator does. Cells with the same ones share a curve.
    :param rock_overrides: The porosity and permeability of these cells, for a capillary pressure
        that depends on them (a Leverett J-function). Cells with the same ones share a curve.
    :param maximum_water_saturation: The largest water saturation of each cell, which the water
        curve ends at. Every cell has 1 when `None`.
    :returns: The saturations, and the capillary pressures the cells sit at.
    """
    if saturation_samples is None:
        saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES
    n = len(depths)
    swc = np.asarray(connate_water_saturation, dtype=COMPUTE_DTYPE)
    largest_water = np.broadcast_to(
        np.asarray(
            1.0 if maximum_water_saturation is None else maximum_water_saturation,
            dtype=COMPUTE_DTYPE,
        ),
        (n,),
    )
    largest_water = np.clip(largest_water, swc, 1.0)
    sorw = np.asarray(residual_oil_saturation_water, dtype=COMPUTE_DTYPE)
    sorg = np.asarray(residual_oil_saturation_gas, dtype=COMPUTE_DTYPE)
    sgr = np.asarray(residual_gas_saturation, dtype=COMPUTE_DTYPE)

    water_saturation = swc.copy()
    gas_saturation = np.zeros(n, dtype=COMPUTE_DTYPE)
    oil_water_capillary_pressure = np.zeros(n, dtype=COMPUTE_DTYPE)
    gas_oil_capillary_pressure = np.zeros(n, dtype=COMPUTE_DTYPE)

    fractions = np.linspace(0.0, 1.0, saturation_samples, dtype=COMPUTE_DTYPE)  # type: ignore[arg-type]
    water_fractions = get_table_saturation_fractions(
        capillary_pressure=capillary_pressure,
        curve="water",
        connate_water_saturation=float(swc.min()) if n else 0.0,
        fractions=fractions,
    )
    gas_fractions = get_table_saturation_fractions(
        capillary_pressure=capillary_pressure,
        curve="gas",
        connate_water_saturation=float(swc.min()) if n else 0.0,
        fractions=fractions,
    )
    # Cells with the same endpoint saturations sit on the same curves, so each distinct curve
    # is evaluated once however many cells share it
    scales_table = scaling is not None and isinstance(
        capillary_pressure, (ThreePhaseCapillaryPressureTable, TwoPhaseCapillaryPressureTable)
    )
    # What scales a curve is part of what tells two curves apart. A cell that has no value for
    # one is keyed by a number no value can be.
    scaling_keys = (
        tuple(
            np.broadcast_to(np.nan_to_num(getattr(scaling, name), nan=-1e300), (n,))
            for name in CAPILLARY_SCALING_FIELDS
        )
        if scaling is not None and scales_table
        else ()
    )
    rock_keys = (
        (rock_overrides["porosity"], rock_overrides["permeability"])
        if rock_overrides is not None and capillary_pressure_uses_rock(capillary_pressure)
        else ()
    )
    curve_ids, unique_endpoints = index_unique_endpoints(
        swc,  # type: ignore[arg-type]
        sorw,  # type: ignore[arg-type]
        sorg,  # type: ignore[arg-type]
        sgr,  # type: ignore[arg-type]
        *rock_keys,  # type: ignore[arg-type]
        *scaling_keys,  # type: ignore[arg-type]
        largest_water,  # type: ignore[arg-type]
    )
    # One cell of each curve says which end-points scale it
    representative_cells = np.zeros(unique_endpoints[0].shape[0], dtype=np.float64)
    representative_cells[curve_ids] = np.arange(n)
    unique_endpoints = (*unique_endpoints, representative_cells)
    target_pcow: NumberArray[OneDimension] | None = None
    target_pcgo: NumberArray[OneDimension] | None = None

    def scaling_arguments(
        endpoints: tuple[NumberArray[OneDimension], ...], count: Integer
    ) -> dict[str, typing.Any]:
        if scaling is None or not scales_table:
            return {}
        cells = endpoints[-1].astype(np.intp)
        return dict(
            endpoints=scaling.select(cells).repeat(count),
            axis_buffers=make_table_axis_buffers(size=len(cells) * count),
        )

    def endpoint_arguments(
        endpoints: tuple[NumberArray[OneDimension], ...], count: Integer
    ) -> dict[str, NumberArray[OneDimension]]:
        return typing.cast(
            "dict[str, NumberArray[OneDimension]]",
            dict(
                irreducible_water_saturation=np.repeat(endpoints[0], count),  # type: ignore[arg-type]
                residual_oil_saturation_water=np.repeat(endpoints[1], count),  # type: ignore[arg-type]
                residual_oil_saturation_gas=np.repeat(endpoints[2], count),  # type: ignore[arg-type]
                residual_gas_saturation=np.repeat(endpoints[3], count),  # type: ignore[arg-type]
                **(
                    dict(
                        porosity=np.repeat(endpoints[4], count),
                        permeability=np.repeat(endpoints[5], count),
                    )
                    if rock_keys
                    else {}
                ),
            ),
        )

    def build_water_curves(
        endpoints: tuple[NumberArray[OneDimension], ...],
    ) -> tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]:
        connate = endpoints[0]
        saturation_grid = (
            connate[:, None] + water_fractions[None, :] * (endpoints[-2] - connate)[:, None]
        )
        flat_saturation = saturation_grid.ravel()
        pcow_grid = capillary_pressure.evaluate(
            flat_saturation,
            1.0 - flat_saturation,
            np.zeros_like(flat_saturation),
            **endpoint_arguments(endpoints, water_fractions.size),
            **scaling_arguments(endpoints, water_fractions.size),
        )["oil_water"]
        return typing.cast(
            "tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]",
            (saturation_grid, np.reshape(pcow_grid, saturation_grid.shape)),
        )

    def build_gas_curves(
        endpoints: tuple[NumberArray[OneDimension], ...],
    ) -> tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]:
        connate = endpoints[0]
        saturation_grid = gas_fractions[None, :] * (1.0 - connate)[:, None]
        flat_saturation = saturation_grid.ravel()
        flat_connate = np.repeat(connate, gas_fractions.size)  # type: ignore[arg-type]
        pcgo_grid = capillary_pressure.evaluate(
            flat_connate,  # type: ignore[arg-type]
            np.clip(1.0 - flat_connate - flat_saturation, 0.0, 1.0),
            flat_saturation,
            **endpoint_arguments(endpoints, gas_fractions.size),
            **scaling_arguments(endpoints, gas_fractions.size),
        )["gas_oil"]
        return typing.cast(
            "tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]",
            (saturation_grid, np.reshape(pcgo_grid, saturation_grid.shape)),
        )

    def build_gas_water_curves(
        endpoints: tuple[NumberArray[OneDimension], ...],
    ) -> tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]:
        connate = endpoints[0]
        saturation_grid = (
            connate[:, None] + water_fractions[None, :] * (endpoints[-2] - connate)[:, None]
        )
        flat_water = saturation_grid.ravel()
        flat_zero = np.zeros_like(flat_water)
        arguments = {
            **endpoint_arguments(endpoints, water_fractions.size),
            **scaling_arguments(endpoints, water_fractions.size),
        }
        pcow_grid = capillary_pressure.evaluate(
            flat_water, 1.0 - flat_water, flat_zero, **arguments
        )["oil_water"]
        pcgo_grid = capillary_pressure.evaluate(
            flat_water, flat_zero, np.clip(1.0 - flat_water, 0.0, 1.0), **arguments
        )["gas_oil"]
        return typing.cast(
            "tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]",
            (saturation_grid, np.reshape(pcow_grid + pcgo_grid, saturation_grid.shape)),
        )

    capillary_target = np.full(n, np.nan, dtype=COMPUTE_DTYPE)
    if water_profile is not None:
        water_pressure_at_depth = np.interp(depths, water_profile[0], water_profile[1])
        target_pcow = typing.cast(
            "NumberArray[OneDimension]", oil_pressure - water_pressure_at_depth
        )  # Pcow = Po - Pw
        capillary_target[:] = target_pcow
        water_saturation, oil_water_capillary_pressure = invert_curves_per_cell(
            curve_ids=curve_ids,
            unique_endpoints=unique_endpoints,
            target_capillary_pressure=target_pcow,
            build_curves=build_water_curves,
            pressure_falls_with_saturation=True,
            prefer_highest_pressure_end=False,  # A cell exactly on the contact is water-bearing
            saturation_samples=water_fractions.size,
        )

    if gas_profile is not None:
        gas_pressure_at_depth = np.interp(depths, gas_profile[0], gas_profile[1])
        target_pcgo = typing.cast(
            "NumberArray[OneDimension]", gas_pressure_at_depth - oil_pressure
        )  # Pcgo = Pg - Po
        gas_saturation, gas_oil_capillary_pressure = invert_curves_per_cell(
            curve_ids=curve_ids,
            unique_endpoints=unique_endpoints,
            target_capillary_pressure=target_pcgo,
            build_curves=build_gas_curves,
            pressure_falls_with_saturation=False,
            prefer_highest_pressure_end=True,  # A cell exactly on the contact is gas-bearing
            saturation_samples=gas_fractions.size,
        )

    if target_pcow is not None and target_pcgo is not None:
        # Where the two curves each claim the same pore space there is no oil: the cell holds
        # only water and gas, whose split is set by the gas-water capillary pressure, which is
        # `Pcow(Sw) + Pcgo(1 - Sw)` and equals `Pg - Pw = Pcow + Pcgo` at the cell's depth.
        # This is what a gas cap above a contact with a high-reaching `Pcow` curve, or a thin
        # oil column between two contacts, needs.
        overlapping = np.flatnonzero(water_saturation + gas_saturation > 1.0 + 1e-6)
        if overlapping.size > 0:
            overlapping_curve_ids = curve_ids[overlapping]
            water_in_gas, _ = invert_curves_per_cell(
                curve_ids=typing.cast("IntArray[OneDimension]", overlapping_curve_ids),
                unique_endpoints=unique_endpoints,
                target_capillary_pressure=typing.cast(
                    "NumberArray[OneDimension]",
                    target_pcow[overlapping] + target_pcgo[overlapping],
                ),
                build_curves=build_gas_water_curves,
                pressure_falls_with_saturation=True,
                prefer_highest_pressure_end=True,
                saturation_samples=water_fractions.size,
            )
            water_saturation[overlapping] = water_in_gas
            gas_saturation[overlapping] = 1.0 - water_in_gas

            # The pressures the cell sits at are those of its final saturations
            final_water = water_saturation[overlapping]
            final = capillary_pressure.evaluate(
                final_water,
                np.zeros_like(final_water),
                gas_saturation[overlapping],
                irreducible_water_saturation=swc[overlapping],
                residual_oil_saturation_water=sorw[overlapping],
                residual_oil_saturation_gas=sorg[overlapping],
                residual_gas_saturation=sgr[overlapping],
                **(  # type: ignore[arg-type]
                    dict(
                        endpoints=scaling.select(overlapping),  # type: ignore[arg-type]
                        axis_buffers=make_table_axis_buffers(
                            size=len(overlapping),
                        ),
                    )
                    if scaling is not None and scales_table
                    else {}
                ),
            )
            oil_water_capillary_pressure[overlapping] = final["oil_water"]
            gas_oil_capillary_pressure[overlapping] = final["gas_oil"]

    return CapillarySaturations(
        water_saturation=typing.cast("CellArray", water_saturation),
        gas_saturation=typing.cast("CellArray", gas_saturation),
        oil_water_capillary_pressure=typing.cast("CellArray", oil_water_capillary_pressure),
        gas_oil_capillary_pressure=typing.cast("CellArray", gas_oil_capillary_pressure),
        oil_water_capillary_target=typing.cast("CellArray", capillary_target),
    )


def initialize_center_point_equilibrium(
    *,
    region: EquilibriumRegion,
    depths: CellArray,
    connate_water_saturation: CellArray,
    oil_table: PVTTable,
    gas_table: PVTTable | None,
    water_table: PVTTable | None,
    rsvd_table: DepthTable | None,
    rvvd_table: DepthTable | None,
    temperature: CellArray,
    unit_system: UnitSystem,
    pbvd_table: DepthTable | None = None,
    pdvd_table: DepthTable | None = None,
    capillary_pressure: CapillaryPressureTable | None = None,
    residual_oil_saturation_water: CellArray | None = None,
    residual_oil_saturation_gas: CellArray | None = None,
    residual_gas_saturation: CellArray | None = None,
    depth_step: Number = 1.0,
    saturation_samples: Integer | None = None,
    scaling: CellEndpoints | None = None,
    rock_overrides: dict[str, CellArray] | None = None,
    active: npt.NDArray[np.bool_] | None = None,
    maximum_water_saturation: CellArray | None = None,
    **kwargs: typing.Any,
) -> EquilibriumArrays:
    """
    Performs center-point `EQUIL` initialization. Evaluates pressure and saturation once
    at each cell's centroid depth (`region.accuracy_flag == 0`).

    :param maximum_water_saturation: The largest water saturation of each cell, which a cell far
        below the water-oil contact holds. The oil left in it is given the solution gas-oil ratio
        of its depth. Every cell has 1 when `None`.

    :param active: Which of the cells take part in the flow simulation. The depth range that is
        integrated is taken from these cells, so inactive cells, whose depths do not matter
        and can be unreliable, cannot stretch it. Cells outside that range still get a finite
        value, from the nearest end of the integrated profile. When `None`, or when no cell is
        active, every cell sets the range.
    :param pbvd_table: Bubble-point pressure against depth. Gives the oil's dissolved gas at each
        depth, `Rs_sat(Pb(depth), T)`, where `rsvd_table` is `None`.
    :param pdvd_table: Dew-point pressure against depth. Gives the gas's vaporized oil at each
        depth, `Rv_sat(Pdew(depth), T)`, where `rvvd_table` is `None`.
    :param saturation_samples: Forwarded to `get_saturations_from_capillary_pressure`
        when `capillary_pressure` is supplied; ignored for sharp-contact initialization.
        Defaults to the `CAPILLARY_INVERSION_SATURATION_SAMPLES` constant.
    :raises ValidationError: If a contact, or a datum in the gas cap or the aquifer, is present
        without its corresponding PVT table.

    The datum pressure is the pressure of the phase at the datum depth: oil in the oil zone, gas
    in the gas cap, and water in the aquifer.

    For a wet-gas (`PVTG`-based) gas table the gas cap's `Rv(depth)` comes from `rvvd_table` or
    `pdvd_table` when one is supplied. Otherwise the gas holds what it vaporizes at the gas-oil
    contact, capped at saturation where the pressure is lower, as Eclipse does for an `EQUIL`
    item 8 of zero or less. Without a gas-oil contact the gas is assumed saturated (`Rv = Rv_sat(P, T)`,
    `Pdew = P`).
    """
    if saturation_samples is None:
        saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES
    is_wet_gas = gas_table is not None and gas_table.has("vaporized_oil_gas_ratio")

    gradient_factor = get_hydrostatic_gradient_factor(unit_system)

    goc_depth = region.goc_depth
    woc_depth = region.woc_depth
    ranged_depths = depths[active] if active is not None and active.any() else depths
    shallowest_depth = ranged_depths.min()
    deepest_depth = ranged_depths.max()
    oil_zone_low = (
        goc_depth if goc_depth is not None else min(shallowest_depth, region.datum_depth)
    )
    oil_zone_high = woc_depth if woc_depth is not None else max(deepest_depth, region.datum_depth)

    order = np.argsort(depths)
    sorted_depths = depths[order]
    sorted_temperature = temperature[order]

    def get_temperature_at(depth: ColumnValues) -> ColumnValues:
        return typing.cast("ColumnValues", np.interp(depth, sorted_depths, sorted_temperature))

    # Without an `RSVD` table the oil holds the gas it dissolves at the gas-oil contact, which is
    # the same everywhere below the contact. It is found below, once the pressure there is known.
    contact_solution_gor: list[Number] = []
    has_solution_gor_table = rsvd_table is not None or pbvd_table is not None
    has_vaporized_ratio_table = rvvd_table is not None or pdvd_table is not None

    # Without an `RVVD` or `PDVD` table the gas holds the oil it vaporizes at the gas-oil contact,
    # found once the pressure there is known.
    contact_vaporized_ratio: list[Number] = []

    def get_vaporized_oil_ratio_at(depth: ColumnValues) -> ColumnValues | None:
        """`Rv` at the given depths from `RVVD`, `PDVD` or the contact, or `None` without any."""
        if rvvd_table is not None:
            return rvvd_table.at_depth(depth)  # type: ignore[arg-type, return-value]
        if pdvd_table is not None and gas_table is not None:
            dew_point = pdvd_table.at_depth(depth)
            return gas_table.vaporized_oil_gas_ratio(  # type: ignore[return-value, union-attr]
                pressure=dew_point,  # type: ignore[arg-type]
                temperature=get_temperature_at(depth),
            )
        if contact_vaporized_ratio:
            return typing.cast(
                "ColumnValues", np.full(np.shape(depth), contact_vaporized_ratio[0])
            )
        return None

    def get_solution_gor_at(depth: ColumnValues) -> ColumnValues | None:
        """`Rs` at the given depths, or `None` if the oil is saturated wherever it sits."""
        if rsvd_table is not None:
            return rsvd_table.at_depth(depth)  # type: ignore[arg-type, return-value]

        if pbvd_table is not None:
            bubble_point = pbvd_table.at_depth(depth)
            return oil_table.solution_gas_to_oil_ratio(  # type: ignore[return-value]
                pressure=bubble_point,  # type: ignore[arg-type]
                temperature=get_temperature_at(depth),
                bubble_point_pressure=bubble_point,  # type: ignore[arg-type]
            )
        if contact_solution_gor:
            return typing.cast("ColumnValues", np.full(np.shape(depth), contact_solution_gor[0]))
        return None

    def bind_oil_density(depth: ColumnValues) -> PressureDensityFunction:
        temperature_at_depth = get_temperature_at(depth)
        solution_gor_at_depth = get_solution_gor_at(depth)
        if solution_gor_at_depth is not None:
            # `Rs(depth)` from `RSVD`, or from the contact: oil is undersaturated wherever `P`
            # exceeds the bubble point of that Rs. Neither the Rs nor its bubble point depends on
            # pressure.
            bubble_point_at_depth = oil_table.bubble_point_pressure(
                temperature=temperature_at_depth,
                solution_gor=solution_gor_at_depth,  # type: ignore[arg-type]
            )

            def oil_density_at(pressure: ColumnValues) -> ColumnValues:
                density = oil_table.density(
                    pressure=pressure,
                    temperature=temperature_at_depth,
                    solution_gor=solution_gor_at_depth,  # type: ignore[arg-type]
                    bubble_point_pressure=bubble_point_at_depth,
                )
                return density.astype(COMPUTE_DTYPE, copy=False)  # type: ignore[union-attr, return-value]

            return oil_density_at

        def saturated_oil_density_at(pressure: ColumnValues) -> ColumnValues:
            # Before the contact is known the oil is taken to be saturated (`Pb = P`).
            # `bubble_point_pressure=pressure` selects the saturated branch, which reads the
            # density straight off the table at `P`.
            density = oil_table.density(  # type: ignore[union-attr]
                pressure=pressure, temperature=temperature_at_depth, bubble_point_pressure=pressure
            )
            return density.astype(COMPUTE_DTYPE, copy=False)  # type: ignore[union-attr, return-value]

        return saturated_oil_density_at

    def bind_gas_density(depth: ColumnValues) -> PressureDensityFunction:
        assert gas_table is not None
        temperature_at_depth = get_temperature_at(depth)
        # Wet gas: the gas's own `Rv(depth)` when `RVVD` is given, otherwise saturated gas
        vaporized_oil_ratio_at_depth = get_vaporized_oil_ratio_at(depth)

        vapor_tables = gas_table.get_water_vapor_tables()

        def gas_density_at(pressure: ColumnValues) -> ColumnValues:
            density = gas_table.density(  # type: ignore[union-attr]
                pressure=pressure,
                temperature=temperature_at_depth,
                vaporized_oil_ratio=vaporized_oil_ratio_at_depth,
            )
            if vapor_tables is not None:
                # The gas of a model with oil carries the water vapor on top of its own tables,
                # saturated with it where it sits above liquid water (`E = 0`)
                bg = gas_table.formation_volume_factor(  # type: ignore[union-attr]
                    pressure=pressure,
                    temperature=temperature_at_depth,
                    vaporized_oil_ratio=vaporized_oil_ratio_at_depth,
                )
                saturated_ratio = gas_table.vaporized_water_gas_ratio(  # type: ignore[union-attr]
                    pressure=pressure, temperature=temperature_at_depth
                )
                density = density + vapor_tables.water_mass * saturated_ratio / bg  # type: ignore[operator]
            return density.astype(COMPUTE_DTYPE, copy=False)  # type: ignore[union-attr, return-value]

        return gas_density_at

    def bind_water_density(depth: ColumnValues) -> PressureDensityFunction:
        assert water_table is not None
        temperature_at_depth = get_temperature_at(depth)

        def water_density_at(pressure: ColumnValues) -> ColumnValues:
            return water_table.density(pressure=pressure, temperature=temperature_at_depth).astype(  # type: ignore[union-attr, return-value]
                COMPUTE_DTYPE, copy=False
            )

        return water_density_at

    def compute_oil_density(pressure: ColumnValues, depth: ColumnValues) -> ColumnValues:
        return bind_oil_density(depth)(pressure)

    def compute_gas_density(pressure: ColumnValues, depth: ColumnValues) -> ColumnValues:
        return bind_gas_density(depth)(pressure)

    def compute_water_density(pressure: ColumnValues, depth: ColumnValues) -> ColumnValues:
        return bind_water_density(depth)(pressure)

    min_depth = min(shallowest_depth, region.datum_depth, oil_zone_low)
    max_depth = max(deepest_depth, region.datum_depth, oil_zone_high)

    # The datum pressure is the pressure of the phase at the datum: gas in the gas cap, water in
    # the aquifer, and oil in the oil zone. The oil column is anchored where that phase meets oil.
    oil_reference_depth = region.datum_depth
    oil_reference_pressure = region.datum_pressure
    if region.datum_depth < oil_zone_low:
        if gas_table is None:
            raise ValidationError("The datum is in the gas cap but no gas PVT table was supplied.")
        _, datum_to_goc_pressures = integrate_hydrostatic_pressure(
            density_fn=compute_gas_density,
            bind_depths=bind_gas_density,
            reference_depth=region.datum_depth,
            reference_pressure=region.datum_pressure,
            endpoint_depth=oil_zone_low,
            gradient_factor=gradient_factor,
            step=depth_step,
        )
        oil_reference_depth = oil_zone_low
        oil_reference_pressure = datum_to_goc_pressures[-1] - region.pcgo_at_goc
    elif region.datum_depth > oil_zone_high:
        if water_table is None:
            raise ValidationError(
                "The datum is in the aquifer but no water PVT table was supplied."
            )
        _, datum_to_woc_pressures = integrate_hydrostatic_pressure(
            density_fn=compute_water_density,
            bind_depths=bind_water_density,
            reference_depth=region.datum_depth,
            reference_pressure=region.datum_pressure,
            endpoint_depth=oil_zone_high,
            gradient_factor=gradient_factor,
            step=depth_step,
        )
        oil_reference_depth = oil_zone_high
        oil_reference_pressure = datum_to_woc_pressures[0] + region.pcow_at_woc

    if not has_solution_gor_table:
        # The pressure at the contact sets the gas the oil holds, which sets its density and so
        # the pressure at the contact. Start from saturated oil and iterate to the fixed point.
        contact_depth = goc_depth if goc_depth is not None else oil_reference_depth
        contact_temperature = get_temperature_at(np.array([contact_depth], dtype=np.float64))  # type: ignore[arg-type]
        contact_pressure = oil_reference_pressure
        for _ in range(int(c.CONTACT_SATURATION_ITERATIONS)):
            if contact_depth != oil_reference_depth:
                _, contact_pressures = integrate_hydrostatic_pressure(
                    density_fn=compute_oil_density,
                    bind_depths=bind_oil_density,
                    reference_depth=oil_reference_depth,
                    reference_pressure=oil_reference_pressure,
                    endpoint_depth=contact_depth,
                    gradient_factor=gradient_factor,
                    step=depth_step,
                )
                # The contact is the shallow end of the column above the reference, and the deep
                # end of the column below it
                updated_pressure = (
                    contact_pressures[0]
                    if contact_depth < oil_reference_depth
                    else contact_pressures[-1]
                )
            else:
                updated_pressure = oil_reference_pressure

            saturated_gor = oil_table.solution_gas_to_oil_ratio(  # type: ignore[union-attr]
                pressure=np.array([updated_pressure]),
                temperature=contact_temperature,
                bubble_point_pressure=np.array([updated_pressure]),
            )
            contact_solution_gor[:] = [np.ravel(saturated_gor)[0]]  # type: ignore[assignment]
            converged = abs(updated_pressure - contact_pressure) <= (
                c.PRESSURE_CONSISTENCY_TOLERANCE * 1.0e-3 * abs(updated_pressure)
            )
            contact_pressure = updated_pressure
            if converged:
                break

    # Oil zone: integrate from the oil reference outward to the zone edges.
    oil_depths_up, oil_pressures_up = integrate_hydrostatic_pressure(
        density_fn=compute_oil_density,
        bind_depths=bind_oil_density,
        reference_depth=oil_reference_depth,
        reference_pressure=oil_reference_pressure,
        endpoint_depth=oil_zone_low,
        gradient_factor=gradient_factor,
        step=depth_step,
    )
    oil_depths_down, oil_pressures_down = integrate_hydrostatic_pressure(
        density_fn=compute_oil_density,
        bind_depths=bind_oil_density,
        reference_depth=oil_reference_depth,
        reference_pressure=oil_reference_pressure,
        endpoint_depth=oil_zone_high,
        gradient_factor=gradient_factor,
        step=depth_step,
    )
    all_depths = [oil_depths_up[:-1], oil_depths_down]
    all_pressures = [oil_pressures_up[:-1], oil_pressures_down]

    # Capillary pressures are measured against the oil-phase pressure of a continuous oil
    # column, so the oil column is also carried through the gas cap and the aquifer.
    oil_column_depths: list[npt.NDArray] = [oil_depths_up[:-1], oil_depths_down]
    oil_column_pressures: list[npt.NDArray] = [oil_pressures_up[:-1], oil_pressures_down]
    if capillary_pressure is not None:
        if goc_depth is not None and min_depth < oil_zone_low:
            cap_depths, cap_pressures = integrate_hydrostatic_pressure(
                density_fn=compute_oil_density,
                bind_depths=bind_oil_density,
                reference_depth=oil_zone_low,
                reference_pressure=oil_pressures_up[0],
                endpoint_depth=min_depth,
                gradient_factor=gradient_factor,
                step=depth_step,
            )
            oil_column_depths.insert(0, cap_depths[:-1])
            oil_column_pressures.insert(0, cap_pressures[:-1])

        if woc_depth is not None and max_depth > oil_zone_high:
            base_depths, base_pressures = integrate_hydrostatic_pressure(
                density_fn=compute_oil_density,
                bind_depths=bind_oil_density,
                reference_depth=oil_zone_high,
                reference_pressure=oil_pressures_down[-1],
                endpoint_depth=max_depth,
                gradient_factor=gradient_factor,
                step=depth_step,
            )
            oil_column_depths.append(base_depths[1:])
            oil_column_pressures.append(base_pressures[1:])

    # Gas cap: full-range Pg(z) march from GOC, re-referenced to Po via pcgo_at_goc.
    # Full range (not just the gas-cap zone) so Pcgo(z) is defined everywhere,
    # which the capillary-pressure saturation path needs.
    gas_profile: tuple[npt.NDArray, npt.NDArray] | None = None
    if goc_depth is not None:
        if gas_table is None:
            raise ValidationError(
                "Region has a gas-oil contact but no gas PVT table was supplied."
            )
        gas_pressure_at_goc = (
            np.interp(goc_depth, oil_depths_up, oil_pressures_up) + region.pcgo_at_goc
        )
        if is_wet_gas and not has_vaporized_ratio_table:
            # The gas holds what it vaporizes at the contact, wherever it sits above it
            saturated_contact_ratio = gas_table.vaporized_oil_gas_ratio(
                pressure=np.array([gas_pressure_at_goc]),
                temperature=get_temperature_at(np.array([goc_depth], dtype=np.float64)),  # type: ignore[arg-type]
            )
            if saturated_contact_ratio is not None:
                contact_vaporized_ratio[:] = [np.ravel(saturated_contact_ratio)[0]]  # type: ignore[assignment]

        gas_depths_full, gas_pressures_full = _march_full_range(
            density_fn=compute_gas_density,
            bind_depths=bind_gas_density,
            reference_depth=goc_depth,
            reference_pressure=gas_pressure_at_goc,
            min_depth=min_depth,
            max_depth=max_depth,
            gradient_factor=gradient_factor,
            step=depth_step,
        )
        gas_profile = (gas_depths_full, gas_pressures_full)
        in_gas_zone = gas_depths_full < goc_depth
        if min_depth < goc_depth:
            all_depths.append(gas_depths_full[in_gas_zone])
            all_pressures.append(gas_pressures_full[in_gas_zone] - region.pcgo_at_goc)

    # Aquifer: full-range Pw(z) march from WOC, re-referenced to Po via pcow_at_woc.
    water_profile: tuple[npt.NDArray, npt.NDArray] | None = None
    if woc_depth is not None:
        if water_table is None:
            raise ValidationError(
                "Region has a water-oil contact but no water PVT table was supplied."
            )
        water_pressure_at_woc = (
            np.interp(woc_depth, oil_depths_down, oil_pressures_down) - region.pcow_at_woc
        )
        water_depths_full, water_pressures_full = _march_full_range(
            density_fn=compute_water_density,
            bind_depths=bind_water_density,
            reference_depth=woc_depth,
            reference_pressure=water_pressure_at_woc,
            min_depth=min_depth,
            max_depth=max_depth,
            gradient_factor=gradient_factor,
            step=depth_step,
        )
        water_profile = (water_depths_full, water_pressures_full)
        in_aquifer = water_depths_full > woc_depth
        if max_depth > woc_depth:
            all_depths.append(water_depths_full[in_aquifer])
            all_pressures.append(water_pressures_full[in_aquifer] + region.pcow_at_woc)

    grid_depths = np.concatenate(all_depths, dtype=COMPUTE_DTYPE)
    grid_pressures = np.concatenate(all_pressures, dtype=COMPUTE_DTYPE)
    grid_order = np.argsort(grid_depths)
    grid_depths = grid_depths[grid_order]
    grid_pressures = grid_pressures[grid_order]

    pressure = typing.cast(
        "CellArray",
        np.interp(depths, grid_depths, grid_pressures).astype(COMPUTE_DTYPE, copy=False),
    )

    n = len(depths)
    capillary_target = np.full(n, np.nan, dtype=COMPUTE_DTYPE)
    if capillary_pressure is not None:
        oil_pressure = np.interp(
            depths,
            np.concatenate(oil_column_depths, dtype=COMPUTE_DTYPE),
            np.concatenate(oil_column_pressures, dtype=COMPUTE_DTYPE),
        ).astype(COMPUTE_DTYPE, copy=False)
        capillary_saturations = get_saturations_from_capillary_pressure(
            depths=depths,
            oil_pressure=typing.cast(CellArray, oil_pressure),
            connate_water_saturation=connate_water_saturation,
            residual_oil_saturation_water=(
                residual_oil_saturation_water
                if residual_oil_saturation_water is not None
                else np.zeros(n, dtype=COMPUTE_DTYPE)
            ),
            residual_oil_saturation_gas=(
                residual_oil_saturation_gas
                if residual_oil_saturation_gas is not None
                else np.zeros(n, dtype=COMPUTE_DTYPE)
            ),
            residual_gas_saturation=(
                residual_gas_saturation
                if residual_gas_saturation is not None
                else np.zeros(n, dtype=COMPUTE_DTYPE)
            ),
            capillary_pressure=capillary_pressure,
            water_profile=water_profile,
            gas_profile=gas_profile,
            saturation_samples=saturation_samples,
            scaling=scaling,
            rock_overrides=rock_overrides,
            maximum_water_saturation=maximum_water_saturation,
        )
        water_saturation = capillary_saturations.water_saturation
        gas_saturation = capillary_saturations.gas_saturation
        capillary_target = capillary_saturations.oil_water_capillary_target

        # Outside the oil zone the oil phase is not continuous, so the pressure reported for a
        # cell is the pressure of the phase that fills it, less the capillary pressure it sits at.
        if gas_profile is not None and goc_depth is not None:
            in_gas_cap = depths < goc_depth
            pressure[in_gas_cap] = (
                np.interp(depths[in_gas_cap], gas_profile[0], gas_profile[1])
                - capillary_saturations.gas_oil_capillary_pressure[in_gas_cap]
            )
        if water_profile is not None and woc_depth is not None:
            in_aquifer = depths > woc_depth
            pressure[in_aquifer] = (
                np.interp(depths[in_aquifer], water_profile[0], water_profile[1])
                + capillary_saturations.oil_water_capillary_pressure[in_aquifer]
            )
    else:
        # Sharp contact: the largest water saturation below WOC, `Sw = swc` in the oil zone,
        # `Sg = 1 - swc` above GOC. No smooth transition zone.
        water_saturation = connate_water_saturation.astype(COMPUTE_DTYPE, copy=False).copy()
        gas_saturation = np.zeros(n, dtype=COMPUTE_DTYPE)
        if goc_depth is not None:
            in_gas_cap = depths < goc_depth
            gas_saturation[in_gas_cap] = 1.0 - connate_water_saturation[in_gas_cap]
            water_saturation[in_gas_cap] = connate_water_saturation[in_gas_cap]
        if woc_depth is not None:
            in_aquifer = depths > woc_depth
            water_saturation[in_aquifer] = (
                1.0
                if maximum_water_saturation is None
                else np.maximum(
                    maximum_water_saturation[in_aquifer], connate_water_saturation[in_aquifer]
                )
            )
            gas_saturation[in_aquifer] = 0.0

    # Solution GOR / bubble-point pressure. Every cell is given the oil properties of its depth
    # and pressure, including gas cap and aquifer cells that hold no oil yet, so that oil
    # arriving in one of them later starts from a defined, saturated state.
    solution_gor_by_depth = get_solution_gor_at(depths)
    assert solution_gor_by_depth is not None  # `Rs` comes from `RSVD`, or the contact above
    solution_gor = solution_gor_by_depth.astype(COMPUTE_DTYPE)  # type: ignore[attr-defined]
    oil_bubble_point = oil_table.bubble_point_pressure(
        temperature=temperature, solution_gor=solution_gor
    )
    # Dead oil (`PVDO`, `PVCDO`) dissolves no gas, so it has no bubble point: it is
    # undersaturated at every pressure, which a zero bubble point says.
    oil_bubble_point_pressure = (
        np.zeros(n, dtype=COMPUTE_DTYPE)
        if oil_bubble_point is None
        else oil_bubble_point.astype(COMPUTE_DTYPE)  # type: ignore[union-attr]
    )

    # Oil cannot hold more gas than it dissolves at its own pressure. Where the `Rs` of the table
    # or the contact is more, such as a cell above the depth the oil saturates at, it is saturated.
    supersaturated = oil_bubble_point_pressure > pressure
    if supersaturated.any():
        saturated_gor = oil_table.solution_gas_to_oil_ratio(  # type: ignore[union-attr]
            pressure=pressure[supersaturated],
            temperature=temperature[supersaturated],
            bubble_point_pressure=pressure[supersaturated],
        )
        solution_gor[supersaturated] = np.minimum(solution_gor[supersaturated], saturated_gor)  # type: ignore[arg-type]
        oil_bubble_point_pressure[supersaturated] = pressure[supersaturated]  # type: ignore[index]

    # Oil that stands with free gas is saturated with it, whatever `Rs` its depth has: above the
    # gas-oil contact, where capillary pressure leaves some oil, the contact's `Rs` is too low
    with_free_gas = (
        (gas_saturation > 0.0)
        & (water_saturation + gas_saturation < 1.0)
        & (oil_bubble_point_pressure > 0.0)
        & (oil_bubble_point_pressure < pressure)
    )
    if with_free_gas.any():
        solution_gor[with_free_gas] = oil_table.solution_gas_to_oil_ratio(  # type: ignore[union-attr]
            pressure=pressure[with_free_gas],
            temperature=temperature[with_free_gas],
            bubble_point_pressure=pressure[with_free_gas],
        )
        oil_bubble_point_pressure[with_free_gas] = pressure[with_free_gas]  # type: ignore[index]

    # Vaporized oil ratio / dew-point pressure (dry gas: Rv = 0 unless RVVD). As for the oil,
    # every cell is given the gas properties of its depth and pressure.
    vaporized_oil_gas_ratio = np.zeros(n, dtype=COMPUTE_DTYPE)
    gas_dew_point_pressure = np.zeros(n, dtype=COMPUTE_DTYPE)
    if has_vaporized_ratio_table or contact_vaporized_ratio:
        vaporized_oil_gas_ratio = get_vaporized_oil_ratio_at(depths).astype(  # type: ignore[union-attr]
            COMPUTE_DTYPE
        )
        if gas_table is not None:
            # A 2-D `Pdew(Rv, T)` table needs the gas's Rv
            dew_point = gas_table.dew_point_pressure(
                temperature=temperature,
                vaporized_oil_ratio=vaporized_oil_gas_ratio,
            )
            if dew_point is not None:
                gas_dew_point_pressure = dew_point.astype(COMPUTE_DTYPE)  # type: ignore[union-attr]
                # Gas cannot hold more vaporized oil than it does at its own pressure, so where
                # the table gives more, the gas is saturated.
                supersaturated = gas_dew_point_pressure > pressure
                if supersaturated.any():
                    saturated_rv = gas_table.vaporized_oil_gas_ratio(
                        pressure=pressure[supersaturated], temperature=temperature[supersaturated]
                    )
                    if saturated_rv is not None:
                        vaporized_oil_gas_ratio[supersaturated] = np.minimum(  # type: ignore[index]
                            vaporized_oil_gas_ratio[supersaturated],  # type: ignore[index]
                            saturated_rv,  # type: ignore[arg-type]
                        )
                        gas_dew_point_pressure[supersaturated] = pressure[supersaturated]  # type: ignore[index]
    elif is_wet_gas and gas_table is not None:
        # No `RVVD`: assume saturated gas (`Pdew = P`), so `Rv = Rv_sat(P, T)`
        saturated_rv = gas_table.vaporized_oil_gas_ratio(
            pressure=pressure, temperature=temperature
        )
        if saturated_rv is not None:
            vaporized_oil_gas_ratio = saturated_rv.astype(COMPUTE_DTYPE, copy=False)  # type: ignore[union-attr]
            gas_dew_point_pressure = pressure.copy()

    return EquilibriumArrays(
        pressure=typing.cast("CellArray", pressure),
        water_saturation=typing.cast("CellArray", water_saturation),
        gas_saturation=typing.cast("CellArray", gas_saturation),
        solution_gor=typing.cast("CellArray", solution_gor),
        oil_bubble_point_pressure=typing.cast("CellArray", oil_bubble_point_pressure),
        vaporized_oil_gas_ratio=typing.cast("CellArray", vaporized_oil_gas_ratio),
        gas_dew_point_pressure=typing.cast("CellArray", gas_dew_point_pressure),
        oil_water_capillary_target=typing.cast("CellArray", capillary_target),
    )


def initialize_gas_water_center_point_equilibrium(
    *,
    region: EquilibriumRegion,
    depths: CellArray,
    connate_water_saturation: CellArray,
    gas_table: PVTTable | None,
    water_table: PVTTable | None,
    temperature: CellArray,
    unit_system: UnitSystem,
    aqueous_slot: typing.Literal["oil", "water"] = "water",
    capillary_pressure: CapillaryPressureTable | None = None,
    residual_gas_saturation: CellArray | None = None,
    depth_step: Number = 1.0,
    # type: ignore[assignment]
    saturation_samples: Integer | None = None,
    active: npt.NDArray[np.bool_] | None = None,
    scaling: CellEndpoints | None = None,
    maximum_water_saturation: CellArray | None = None,
    **kwargs: typing.Any,
) -> EquilibriumArrays:
    """
    Performs center-point `EQUIL` initialization of a model with gas and water and no oil.

    Water is the reference phase. The pressure of every cell is its water pressure, found by
    integrating the water density from the datum, and the gas pressure is found by integrating the
    gas density from the gas-water contact, where it exceeds the water pressure by the contact's
    capillary pressure. The gas-water capillary pressure at a depth is the difference of the two,
    and the water saturation is the one at which the cell's capillary pressure curve reaches
    it, with `Sg = 1 - Sw`. Without a capillary pressure table the contact is sharp: a cell
    at or above it holds gas and connate water, and a cell below it holds only water.

    Where the deck gives the contact depends on how it declares its phases. A deck with `GAS` and
    `WATER` gives it in the water-oil contact items of `EQUIL` (items 3 and 4), and a CO2 storage
    deck with `OIL GAS CO2STOR`, whose oil slot holds brine, gives it in the gas-oil contact items
    (items 5 and 6). `aqueous_slot` selects which.

    There is no oil, so the solution gas-oil ratio, the vaporized oil ratio and the dew-point
    pressure are zero, and so is the oil bubble-point pressure.

    :param region: The `EQUIL` record of the region.
    :param depths: Depth of each cell.
    :param connate_water_saturation: Connate water saturation of each cell.
    :param gas_table: The gas PVT table.
    :param water_table: The water PVT table.
    :param temperature: Temperature of each cell.
    :param unit_system: Unit system of the inputs.
    :param aqueous_slot: `"oil"` when the deck uses its oil phase for brine, otherwise `"water"`.
    :param capillary_pressure: The gas-water capillary pressure table of the cells' saturation
        region, or `None` for a sharp contact.
    :param residual_gas_saturation: Residual gas saturation of each cell, zero when `None`.
    :param depth_step: Step of the hydrostatic integration.
    :param saturation_samples: Samples on each capillary pressure curve.
        Defaults to the `CAPILLARY_INVERSION_SATURATION_SAMPLES` constant.
    :param active: Which of the cells take part in the flow simulation, which set the depth range
        that is integrated. All of the cells when `None`.
    :param maximum_water_saturation: The largest water saturation of each cell, which a cell far
        below the contact holds, with gas in the rest of its pores. Every cell has 1 when `None`.
    :returns: The pressure, saturations and dissolved-phase arrays of the cells.
    :raises ValidationError: If the region has no gas-water contact, or a PVT table is missing.
    """
    if saturation_samples is None:
        saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES
    if gas_table is None or water_table is None:
        raise ValidationError(
            "A gas and water model needs both a gas PVT table and a water PVT table."
        )
    if aqueous_slot == "oil":
        contact_depth, contact_capillary_pressure = region.goc_depth, region.pcgo_at_goc
        contact_items = "items 5 and 6"
    else:
        contact_depth, contact_capillary_pressure = region.woc_depth, region.pcow_at_woc
        contact_items = "items 3 and 4"

    if contact_depth is None:
        raise ValidationError(
            f"A gas and water model needs a gas-water contact depth in `EQUIL` ({contact_items})."
        )

    gradient_factor = get_hydrostatic_gradient_factor(unit_system)
    ranged_depths = depths[active] if active is not None and active.any() else depths
    min_depth = min(ranged_depths.min(), region.datum_depth, contact_depth)
    max_depth = max(ranged_depths.max(), region.datum_depth, contact_depth)

    order = np.argsort(depths)
    sorted_depths = depths[order]
    sorted_temperature = temperature[order]

    def bind_density(table: PVTTable) -> DepthBinder:
        def bind(depth: ColumnValues) -> PressureDensityFunction:
            temperature_at_depth = np.interp(depth, sorted_depths, sorted_temperature)

            def density_at(pressure: ColumnValues) -> ColumnValues:
                return table.density(pressure=pressure, temperature=temperature_at_depth).astype(  # type: ignore[union-attr, return-value]
                    COMPUTE_DTYPE, copy=False
                )

            return density_at

        return bind

    bind_water_density = bind_density(water_table)
    bind_gas_density = bind_density(gas_table)

    water_depths, water_pressures = _march_full_range(
        density_fn=lambda pressure, depth: bind_water_density(depth)(pressure),
        bind_depths=bind_water_density,
        reference_depth=region.datum_depth,
        reference_pressure=region.datum_pressure,
        min_depth=min_depth,
        max_depth=max_depth,
        gradient_factor=gradient_factor,
        step=depth_step,
    )
    gas_depths, gas_pressures = _march_full_range(
        density_fn=lambda pressure, depth: bind_gas_density(depth)(pressure),
        bind_depths=bind_gas_density,
        reference_depth=contact_depth,
        reference_pressure=np.interp(contact_depth, water_depths, water_pressures)
        + (contact_capillary_pressure if capillary_pressure is not None else 0.0),
        min_depth=min_depth,
        max_depth=max_depth,
        gradient_factor=gradient_factor,
        step=depth_step,
    )
    pressure = np.interp(depths, water_depths, water_pressures).astype(COMPUTE_DTYPE, copy=False)
    if capillary_pressure is None:
        # Without a capillary pressure curve the gas pressure is the reference pressure, so a
        # cell holding gas must carry the gas gradient to be in equilibrium.
        in_gas = depths < contact_depth
        pressure[in_gas] = np.interp(depths[in_gas], gas_depths, gas_pressures)

    n = len(depths)
    swc = np.asarray(connate_water_saturation, dtype=COMPUTE_DTYPE)
    largest_water = np.clip(
        np.broadcast_to(
            np.asarray(
                1.0 if maximum_water_saturation is None else maximum_water_saturation,
                dtype=COMPUTE_DTYPE,
            ),
            (n,),
        ),
        swc,
        1.0,
    )
    capillary_target = np.full(n, np.nan, dtype=COMPUTE_DTYPE)
    if capillary_pressure is not None:
        sgr = (
            np.asarray(residual_gas_saturation, dtype=COMPUTE_DTYPE)
            if residual_gas_saturation is not None
            else np.zeros(n, dtype=COMPUTE_DTYPE)
        )
        no_residual_oil = np.zeros(n, dtype=COMPUTE_DTYPE)
        scales_table = scaling is not None and isinstance(
            capillary_pressure, TwoPhaseCapillaryPressureTable
        )
        # What scales a curve is part of what tells two curves apart, as in the three-phase
        # initializer: a cell with no value for one is keyed by a number no value can be.
        scaling_keys = (
            tuple(
                np.broadcast_to(np.nan_to_num(getattr(scaling, name), nan=-1e300), (n,))
                for name in CAPILLARY_SCALING_FIELDS
            )
            if scaling is not None and scales_table
            else ()
        )
        curve_ids, unique_endpoints = index_unique_endpoints(
            swc,  # type: ignore[arg-type]
            no_residual_oil,
            no_residual_oil,
            sgr,  # type: ignore[arg-type]
            *scaling_keys,  # type: ignore[arg-type]
            largest_water,  # type: ignore[arg-type]
        )
        # One cell of each curve says which end-points scale it
        representative_cells = np.zeros(unique_endpoints[0].shape[0], dtype=np.float64)
        representative_cells[curve_ids] = np.arange(n)
        unique_endpoints = (*unique_endpoints, representative_cells)
        fractions = get_table_saturation_fractions(
            capillary_pressure=capillary_pressure,
            curve="gas_water",
            connate_water_saturation=float(swc.min()) if n else 0.0,
            fractions=np.linspace(0.0, 1.0, saturation_samples, dtype=COMPUTE_DTYPE),  # type: ignore[arg-type]
        )

        def build_curves(
            endpoints: tuple[NumberArray[OneDimension], ...],
        ) -> tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]:
            connate = endpoints[0]
            saturation_grid = (
                connate[:, None] + fractions[None, :] * (endpoints[-2] - connate)[:, None]
            )
            flat_water = saturation_grid.ravel()
            scaling_arguments: dict[str, typing.Any] = {}
            if scaling is not None and scales_table:
                cells = endpoints[-1].astype(np.intp)
                scaling_arguments = dict(
                    endpoints=scaling.select(cells).repeat(fractions.size),
                    axis_buffers=make_table_axis_buffers(
                        size=len(cells) * fractions.size,
                        # type: ignore[operator]
                    ),
                )
            pcgw_grid = capillary_pressure.evaluate(
                flat_water,
                np.zeros_like(flat_water),
                1.0 - flat_water,
                irreducible_water_saturation=np.repeat(endpoints[0], fractions.size),  # type: ignore[arg-type]
                residual_oil_saturation_water=np.repeat(endpoints[1], fractions.size),  # type: ignore[arg-type]
                residual_oil_saturation_gas=np.repeat(endpoints[2], fractions.size),  # type: ignore[arg-type]
                residual_gas_saturation=np.repeat(endpoints[3], fractions.size),  # type: ignore[arg-type]
                **scaling_arguments,
            )["gas_water"]
            return typing.cast(
                "tuple[NumberArray[TwoDimensions], NumberArray[TwoDimensions]]",
                (saturation_grid, np.reshape(pcgw_grid, saturation_grid.shape)),
            )

        target_capillary_pressure = typing.cast(
            "NumberArray[OneDimension]",
            np.interp(depths, gas_depths, gas_pressures) - pressure,
        )
        capillary_target[:] = target_capillary_pressure
        water_saturation, curve_capillary_pressure = invert_curves_per_cell(
            curve_ids=curve_ids,
            unique_endpoints=unique_endpoints,
            target_capillary_pressure=target_capillary_pressure,
            build_curves=build_curves,
            pressure_falls_with_saturation=True,
            prefer_highest_pressure_end=True,  # A cell exactly on the contact holds gas
            saturation_samples=fractions.size,
        )
        gas_saturation = 1.0 - water_saturation
        # Higher above the contact than the curve reaches, the water does not connect to the
        # contact and it is the gas that is in equilibrium: the gas keeps its own pressure and
        # the water pressure is that less the curve's largest
        beyond = target_capillary_pressure > curve_capillary_pressure
        beyond &= depths < contact_depth
        pressure[beyond] += target_capillary_pressure[beyond] - curve_capillary_pressure[beyond]
    else:
        below_contact = depths > contact_depth
        water_saturation = np.where(below_contact, largest_water, swc).astype(
            COMPUTE_DTYPE, copy=False
        )
        gas_saturation = (1.0 - water_saturation).astype(COMPUTE_DTYPE, copy=False)

    zeros = np.zeros(n, dtype=COMPUTE_DTYPE)
    return EquilibriumArrays(
        pressure=typing.cast("CellArray", pressure),
        water_saturation=typing.cast("CellArray", water_saturation),
        gas_saturation=typing.cast("CellArray", gas_saturation),
        solution_gor=typing.cast("CellArray", zeros),
        oil_bubble_point_pressure=typing.cast("CellArray", zeros.copy()),
        vaporized_oil_gas_ratio=typing.cast("CellArray", zeros.copy()),
        gas_dew_point_pressure=typing.cast("CellArray", zeros.copy()),
        oil_water_capillary_target=typing.cast("CellArray", capillary_target),
    )


CenterPointInitializer: typing.TypeAlias = typing.Callable[..., EquilibriumArrays]
"""
Computes the equilibrium arrays of cells at their center depths. The subdivision methods call one
on the depths sampled through each cell's thickness.
"""

SAMPLE_WEIGHTS = 0
"""Averages a field with the plain sample weights."""

OIL_CONTENT_WEIGHTS = 1
"""Averages a field with the sample weights times each sample's oil content."""

GAS_CONTENT_WEIGHTS = 2
"""Averages a field with the sample weights times each sample's gas content."""


@numba.njit(cache=True)
def average_samples(
    values: NumberArray[TwoDimensions],
    water_saturation: NumberArray[TwoDimensions],
    gas_saturation: NumberArray[TwoDimensions],
    sample_weights: NumberArray[TwoDimensions],
    weighting: Integer,
    averages: NumberArray[OneDimension],
) -> None:
    """
    Averages the samples of every cell in one pass, weighted as `weighting` says.

    A cell whose weights add up to nothing, such as one wholly in the gas cap that has no oil
    for the oil content weights, is averaged with the plain sample weights instead, and a cell
    whose plain weights add up to nothing averages to zero.
    """
    n_cells, n_samples = values.shape
    for cell in range(n_cells):
        total_weight = 0.0
        weighted_sum = 0.0
        for use_plain_weights in range(2):
            total_weight = 0.0
            weighted_sum = 0.0
            for sample in range(n_samples):
                weight = float(sample_weights[cell, sample])
                if use_plain_weights == 0:
                    if weighting == OIL_CONTENT_WEIGHTS:
                        oil = 1.0 - water_saturation[cell, sample] - gas_saturation[cell, sample]
                        weight *= min(max(oil, 0.0), 1.0)
                    elif weighting == GAS_CONTENT_WEIGHTS:
                        weight *= gas_saturation[cell, sample]
                total_weight += weight
                weighted_sum += values[cell, sample] * weight
            if use_plain_weights == 1 or weighting == SAMPLE_WEIGHTS or total_weight > 0.0:
                break
        averages[cell] = weighted_sum / total_weight if total_weight > 0.0 else 0.0


def average_equilibrium_samples(
    sample_arrays: EquilibriumArrays,
    *,
    n_cells: Integer,
    sample_weights: NumberArray[TwoDimensions],
) -> EquilibriumArrays:
    """
    Combines the samples taken through the thickness of each cell into one value per cell.

    Pressure and saturations are averaged with the given sample weights. The gas dissolved in
    oil (`solution_gor` and `oil_bubble_point_pressure`) only exists where there is oil, so those
    are averaged weighted by each sample's oil content, and the oil dissolved in gas
    (`vaporized_oil_gas_ratio` and `gas_dew_point_pressure`) is weighted by each sample's gas
    content. A cell that straddles a contact therefore keeps the dissolved ratio of the
    fluid that is actually in it, instead of one diluted by samples that hold none of that fluid.
    A cell with none of the fluid in any sample takes the plain weighted average.

    :param sample_arrays: Arrays for every sample of every cell, cell-major, so that the samples of
        a cell are consecutive.
    :param n_cells: Number of cells.
    :param sample_weights: Weight of each sample, shape `(n_cells, n_samples)`.
    :returns: One value per cell for every array.
    """
    water_saturation = typing.cast(
        "NumberArray[TwoDimensions]", np.reshape(sample_arrays.water_saturation, (n_cells, -1))
    )
    gas_saturation = typing.cast(
        "NumberArray[TwoDimensions]", np.reshape(sample_arrays.gas_saturation, (n_cells, -1))
    )
    weighting_by_field = {
        "solution_gor": OIL_CONTENT_WEIGHTS,
        "oil_bubble_point_pressure": OIL_CONTENT_WEIGHTS,
        "vaporized_oil_gas_ratio": GAS_CONTENT_WEIGHTS,
        "gas_dew_point_pressure": GAS_CONTENT_WEIGHTS,
    }

    averages = {}
    for name in EquilibriumArrays._fields:
        values = np.reshape(getattr(sample_arrays, name), (n_cells, -1))
        averages[name] = np.empty(n_cells, dtype=values.dtype)
        average_samples(
            values=typing.cast("NumberArray[TwoDimensions]", values),
            water_saturation=water_saturation,
            gas_saturation=gas_saturation,
            sample_weights=sample_weights,
            weighting=weighting_by_field.get(name, SAMPLE_WEIGHTS),
            averages=averages[name],
        )
    return EquilibriumArrays(**averages)


def repeat_per_sample(value: typing.Any, n_cells: Integer, count: Integer) -> typing.Any:
    """Repeats what holds a value for each cell, so that each cell's samples share it."""
    if isinstance(value, CellEndpoints):
        return value.repeat(count)
    if isinstance(value, np.ndarray) and value.shape == (n_cells,):
        return np.repeat(value, count)
    return value


def initialize_horizontal_subdivision_equilibrium(
    *,
    region: EquilibriumRegion,
    cell_top: CellArray,
    cell_bottom: CellArray,
    n_subdivisions: Integer | None = None,
    center_point_initializer: CenterPointInitializer = initialize_center_point_equilibrium,
    **kwargs: typing.Any,
) -> EquilibriumArrays:
    """
    Returns vertical-equilibrium averaging via `N` horizontal sub-divisions per cell
    (`region.accuracy_flag > 0`).

    Samples `N` depths between each cell's top/bottom (from the grid's
    per-cell AABB), evaluates `initialize_center_point_equilibrium` at all
    of them, and averages back down to one value per cell. Arithmetic mean
    assumes uniform cross-sectional area across depth and doesn't account for
    cell dip (see the tilted variant).
    """
    n_sub = n_subdivisions or abs(region.accuracy_flag)
    n_cells = len(cell_top)
    fractions = (np.arange(n_sub, dtype=cell_top.dtype) + 0.5) / n_sub
    sub_depth = cell_top[:, None] + fractions[None, :] * (cell_bottom - cell_top)[:, None]

    repeated_kwargs = {
        key: repeat_per_sample(value=value, n_cells=n_cells, count=n_sub)
        for key, value in kwargs.items()
    }
    sub_arrays = center_point_initializer(
        region=region,
        depths=sub_depth.ravel(),
        **repeated_kwargs,  # type: ignore[arg-type]
    )
    return average_equilibrium_samples(
        sample_arrays=sub_arrays,
        n_cells=n_cells,
        sample_weights=typing.cast(
            "NumberArray[TwoDimensions]", np.ones((n_cells, n_sub), dtype=cell_top.dtype)
        ),
    )


def initialize_tilted_subdivision_equilibrium(
    *,
    region: EquilibriumRegion,
    grid: Grid,
    cell_indices: IntArray[OneDimension],
    n_subdivisions: Integer | None = None,
    center_point_initializer: CenterPointInitializer = initialize_center_point_equilibrium,
    **kwargs: typing.Any,
) -> EquilibriumArrays:
    """
    Returns tilted-cell variant of horizontal subdivision, additionally accounting
    for cell dip (`region.accuracy_flag < 0`).

    Uses each cell's actual top/bottom face geometry (see
    `Grid.get_cell_top_bottom_faces`) rather than its AABB to get a
    dip-aware depth range, then weights the `N` sub-samples by a linear
    taper between the top and bottom face areas instead of averaging them
    with equal weight. This is a volume-weighted average under a
    linear-taper (frustum-like) cross-section model, which is exact for a
    cell whose cross-sectional area truly varies linearly from top to
    bottom and a first-order improvement otherwise; it is not a full
    polyhedron/plane-intersection volume average; genuinely irregular
    (e.g. non-monotonic) cross-sections along the cell's vertical axis are
    still only approximated.
    """
    n_sub = n_subdivisions or abs(region.accuracy_flag)
    n_cells = len(cell_indices)

    top_depth, bottom_depth, top_area, bottom_area = grid.get_cell_top_bottom_faces(
        cell_indices=cell_indices
    )
    top_depth = top_depth.astype(COMPUTE_DTYPE, copy=False)
    bottom_depth = bottom_depth.astype(COMPUTE_DTYPE, copy=False)
    top_area = top_area.astype(COMPUTE_DTYPE, copy=False)
    bottom_area = bottom_area.astype(COMPUTE_DTYPE, copy=False)

    fractions = (np.arange(n_sub, dtype=COMPUTE_DTYPE) + 0.5) / n_sub
    sub_depth = top_depth[:, None] + fractions[None, :] * (bottom_depth - top_depth)[:, None]
    area_weights = top_area[:, None] + fractions[None, :] * (bottom_area - top_area)[:, None]
    # Guards against a degenerate zero/negative taper (e.g. a pinched-out
    # face) collapsing the weighted average to NaN.
    area_weights = np.clip(area_weights, np.finfo(COMPUTE_DTYPE).tiny, None)

    repeated_kwargs = {
        key: repeat_per_sample(value=value, n_cells=n_cells, count=n_sub)
        for key, value in kwargs.items()
    }
    sub_arrays = center_point_initializer(
        region=region,
        depths=sub_depth.ravel(),
        **repeated_kwargs,  # type: ignore[arg-type]
    )
    return average_equilibrium_samples(
        sample_arrays=sub_arrays,
        n_cells=n_cells,
        sample_weights=area_weights,  # type: ignore[arg-type]
    )


MAXIMUM_REGION_KEY = 2**62
"""Largest combined region key that is built by multiplying region numbers, which stays below the
range of a 64-bit integer."""


def group_region_numbers(*region_numbers: IntCellArray | None) -> IntCellArray:
    """
    Numbers the groups of cells that have the same region number in every given array.

    The numbers of a group are combined as one mixed-radix number when that fits in a 64-bit
    integer, which keeps the groups in the order of their numbers. Otherwise (the numbers are far
    apart, or there are many distinct ones) each distinct combination gets a rank, so the
    combined key can never wrap around and merge two groups.

    :param region_numbers: One array of non-negative region numbers per cell for each region
        family, `None` entries are skipped.
    :returns: The group of every cell, as a number that is the same for cells of one group and
        different between groups.
    """
    arrays = [numbers for numbers in region_numbers if numbers is not None]
    radix_product = 1
    for numbers in arrays:
        radix_product *= int(numbers.max()) + 1

    if radix_product <= MAXIMUM_REGION_KEY:
        key = arrays[0].astype(np.int64)
        for numbers in arrays[1:]:
            key = key * (int(numbers.max()) + 1) + numbers
        return typing.cast(IntCellArray, key)

    _, inverse = np.unique(np.stack(arrays, axis=1), axis=0, return_inverse=True)
    return typing.cast(IntCellArray, inverse.reshape(-1))


def initialize_equilibrium_arrays(
    reservoir: Reservoir,
    pvt: PVT,
    equilibrium: Equilibrium,
    temperature: CellArray,
    *,
    satfunc: SatFunc | None = None,
    depth_step: Number = 1.0,
    saturation_samples: Integer | None = None,
    phases: DeckPhases | None = None,
) -> EquilibriumArrays:
    """
    Computes `EQUIL`-derived pressure/saturation/Rs/Rv arrays for every cell.

    Dispatches each `EQLNUM` region to the algorithm selected by that
    region's `accuracy_flag` and assembles the full-grid arrays.

    A model with gas and water and no oil is equilibrated with water as the reference phase, see
    `initialize_gas_water_center_point_equilibrium`. It is recognised from `phases`, or, when `phases` is not
    given, from a PVT region that has gas and water tables and no oil table.

    :param phases: The phases the model has, which decide how it is equilibrated.

    :param satfunc: Optional `SatFunc`; when given, saturations
        are computed via capillary-pressure inversion instead of a sharp
        contact (see `get_saturations_from_capillary_pressure`). Doing so
        requires a `SATNUM` region per cell to select the right
        capillary-pressure curve; if `reservoir.regions.saturation_region`
        is unavailable, every cell defaults to saturation region 1 and a
        `UserWarning` is raised (see `Warns`).
    :param saturation_samples: Sample count for the capillary-pressure
        inversion grid, forwarded to
        `get_saturations_from_capillary_pressure` whenever `satfunc` is
        supplied; ignored for sharp-contact initialization.
        Defaults to the `CAPILLARY_INVERSION_SATURATION_SAMPLES` constant.

    An equilibration region may span several PVT regions, and several saturation-function regions
    when capillary pressure is used. Each cell is equilibrated with the fluid properties and
    capillary pressure curves of its own regions, against the datum and contacts of its
    equilibration region. Cells of one equilibration region that sit in different PVT regions
    therefore do not share one column exactly, since each column integrates its own fluid.

    :raises ValidationError: If `reservoir`, `pvt`, `equilibrium`, or
        `satfunc` (when supplied) don't all share the same unit system;
        if a cell's `EQLNUM` has no matching `EquilibriumRegion`, or a
        required PVT table is missing.
    :warns UserWarning: If `satfunc` is supplied but
        `reservoir.regions.saturation_region` (`SATNUM`) is unavailable;
        every cell is assigned to saturation region 1 in that case. Supply
        `reservoir.regions.saturation_region` explicitly (e.g.
        `np.ones(n_cells, dtype=np.int32)` for a single-region reservoir)
        to make the assignment explicit and silence the warning.
    """
    if saturation_samples is None:
        saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES

    n_cells = reservoir.n_cells
    if pvt.unit_system != reservoir.unit_system:
        raise ValidationError(
            f"`reservoir.unit_system` ({reservoir.unit_system.value!r}) does not "
            f"match `pvt.unit_system` ({pvt.unit_system.value!r})."
        )
    if equilibrium.unit_system != reservoir.unit_system:
        raise ValidationError(
            f"`reservoir.unit_system` ({reservoir.unit_system.value!r}) does not "
            f"match `equilibrium.unit_system` ({equilibrium.unit_system.value!r})."
        )
    if (
        satfunc is not None
        and satfunc.unit_system is not None
        and satfunc.unit_system != reservoir.unit_system
    ):
        raise ValidationError(
            f"`reservoir.unit_system` ({reservoir.unit_system.value!r}) does not "
            f"match `satfunc.unit_system` ({satfunc.unit_system.value!r})."
        )

    equilibrium_region_index: IntCellArray = (
        reservoir.regions.equilibrium_region
        if reservoir.regions is not None and reservoir.regions.equilibrium_region is not None
        else typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))
    )
    pvt_region_index: IntCellArray = (
        reservoir.regions.pvt_region
        if reservoir.regions is not None and reservoir.regions.pvt_region is not None
        else typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))
    )
    saturation_region_index: IntCellArray | None = (
        reservoir.regions.saturation_region if reservoir.regions is not None else None
    )
    if satfunc is not None and saturation_region_index is None:
        warnings.warn(
            "`satfunc` was supplied but `reservoir.regions.saturation_region` "
            "(`SATNUM`) is unavailable; defaulting every cell to saturation region 1. "
            "Set `reservoir.regions.saturation_region` explicitly (e.g. "
            "`np.ones(reservoir.n_cells, dtype=np.int32)` for a single-region "
            "reservoir) to make this assignment explicit and silence this warning.",
            UserWarning,
            stacklevel=2,
        )
        saturation_region_index = typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))

    depth = reservoir.depth
    active_cells = get_active_cells(grid=reservoir.grid, n_cells=n_cells)

    # An equilibration region may span several PVT regions and, when capillary pressure sets the
    # saturations, several saturation-function regions. Each cell takes the fluid properties and
    # the capillary pressure curves of its own regions, so the cells are grouped by all three, and
    # each group is equilibrated against the datum, contacts and tables of its equilibration region.
    region_key = group_region_numbers(
        equilibrium_region_index,
        pvt_region_index,
        saturation_region_index if satfunc is not None else None,
    )

    # What scales each cell's curves, resolved once here as the simulator does
    endpoint_scaling = (
        build_endpoint_scaling(
            rock=reservoir.rock, satfunc=satfunc, saturation_region=saturation_region_index
        )
        if satfunc is not None and saturation_region_index is not None
        else None
    )

    largest_water_saturation = get_maximum_water_saturation(
        rock=reservoir.rock,
        scaling=endpoint_scaling,
        satfunc=satfunc,
        saturation_region=saturation_region_index,
        n_cells=n_cells,
    )

    region_keys = np.unique(region_key)
    single_region = len(region_keys) == 1
    # Every cell belongs to exactly one group, so each array is fully written below
    assembled = (
        None
        if single_region
        else EquilibriumArrays(
            *(np.empty(n_cells, dtype=COMPUTE_DTYPE) for _ in EquilibriumArrays._fields)
        )
    )

    for key in region_keys:
        # With one group the cells are all of the grid, which needs no mask and no copies
        mask = slice(None) if single_region else region_key == key
        first_cell = 0 if single_region else int(np.argmax(mask))  # type: ignore[arg-type]
        eqlnum = equilibrium_region_index[first_cell]
        equilibrium_region = equilibrium.region(eqlnum)
        pvt_region = pvt.region(pvt_region_index[first_cell])
        if phases is not None:
            log_ignored_contacts(region=equilibrium_region, eqlnum=eqlnum, phases=phases)

        capillary_pressure: CapillaryPressureTable | None = None
        if satfunc is not None:
            # Guaranteed non-`None` here: defaulted to region 1 (with a
            # warning) above whenever `satfunc` is supplied.
            assert saturation_region_index is not None
            capillary_pressure = satfunc.region(
                saturation_region_index[first_cell]
            ).capillary_pressure

        rsvd_table = (
            equilibrium.rsvd_tables.get(equilibrium_region.rsvd_table)
            if equilibrium_region.uses_rsvd and equilibrium.rsvd_tables
            else None
        )
        rvvd_table = (
            equilibrium.rvvd_tables.get(equilibrium_region.rvvd_table)
            if equilibrium_region.uses_rvvd and equilibrium.rvvd_tables
            else None
        )
        pbvd_table = (
            equilibrium.pbvd_tables.get(equilibrium_region.rsvd_table)
            if equilibrium_region.uses_rsvd and equilibrium.pbvd_tables
            else None
        )
        pdvd_table = (
            equilibrium.pdvd_tables.get(equilibrium_region.rvvd_table)
            if equilibrium_region.uses_rvvd and equilibrium.pdvd_tables
            else None
        )

        gas_water_model = (
            phases.is_gas_water
            if phases is not None
            else (
                pvt_region.tables.oil is None
                and pvt_region.tables.gas is not None
                and pvt_region.tables.water is not None
            )
        )
        initialization_kwargs: dict[str, typing.Any] = dict(
            region=equilibrium_region,
            **get_capillary_endpoint_arrays(
                rock=reservoir.rock, scaling=endpoint_scaling, cells=mask
            ),
            oil_table=pvt_region.tables.oil,
            gas_table=pvt_region.tables.gas,
            water_table=pvt_region.tables.water,
            rsvd_table=rsvd_table,
            rvvd_table=rvvd_table,
            pbvd_table=pbvd_table,
            pdvd_table=pdvd_table,
            temperature=temperature[mask],
            unit_system=reservoir.unit_system,
            capillary_pressure=capillary_pressure,
            depth_step=depth_step,
            saturation_samples=saturation_samples,
            scaling=endpoint_scaling.select(mask) if endpoint_scaling is not None else None,
            active=active_cells[mask] if active_cells is not None else None,
            maximum_water_saturation=largest_water_saturation[mask],
        )

        if not gas_water_model and capillary_pressure_uses_rock(capillary_pressure):
            initialization_kwargs["rock_overrides"] = get_leverett_rock_arguments(
                rock=reservoir.rock,
                cells=mask,  # type: ignore[arg-type]
            )

        center_point_initializer: CenterPointInitializer = initialize_center_point_equilibrium
        if gas_water_model:
            center_point_initializer = initialize_gas_water_center_point_equilibrium
            initialization_kwargs["aqueous_slot"] = (
                phases.aqueous_slot if phases is not None else "water"
            )

        if equilibrium_region.accuracy_flag == 0:
            region_arrays = center_point_initializer(
                depths=depth[mask],  # type: ignore[arg-type]
                **initialization_kwargs,
            )
        elif equilibrium_region.accuracy_flag > 0:
            region_arrays = initialize_horizontal_subdivision_equilibrium(
                cell_top=reservoir.grid.cell_min_xyz[mask, 2],  # type: ignore[arg-type]
                cell_bottom=reservoir.grid.cell_max_xyz[mask, 2],  # type: ignore[arg-type]
                center_point_initializer=center_point_initializer,
                **initialization_kwargs,
            )
        else:
            region_arrays = initialize_tilted_subdivision_equilibrium(
                grid=reservoir.grid,
                cell_indices=np.arange(n_cells) if single_region else np.nonzero(mask)[0],  # type: ignore[arg-type]
                center_point_initializer=center_point_initializer,
                **initialization_kwargs,
            )

        if assembled is None:
            return EquilibriumArrays(
                *(np.asarray(array, dtype=COMPUTE_DTYPE) for array in region_arrays)  # type: ignore[arg-type]
            )
        for assembled_array, region_array in zip(assembled, region_arrays, strict=True):
            assembled_array[mask] = region_array

    assert assembled is not None
    return assembled


def log_ignored_contacts(*, region: EquilibriumRegion, eqlnum: Integer, phases: Phases) -> None:
    """
    Logs the contacts an equilibration region gives for a phase the model does not have.

    A model without gas has no gas-oil contact and one without water has no water-oil contact,
    so the equilibration does not use them.

    :param region: The equilibration region.
    :param eqlnum: The number of the region, for the message.
    :param phases: The phases of the model.
    """
    if not phases.gas and region.goc_depth is not None:
        logger.debug(
            "Equilibration region %s gives a gas-oil contact at %s, which the model without gas "
            "does not use.",
            eqlnum,
            region.goc_depth,
        )
    if not phases.water and region.woc_depth is not None:
        logger.debug(
            "Equilibration region %s gives a water-oil contact at %s, which the model without "
            "water does not use.",
            eqlnum,
            region.woc_depth,
        )


@numba.njit(cache=True)
def all_finite(values: NumberArray[OneDimension]) -> Boolean:
    """Checks whether every value is finite, stopping at the first that is not."""
    for index in range(values.shape[0]):
        if not np.isfinite(values[index]):
            return False
    return True


def missing_initial_state_arrays(
    deck_file: DeckFile, *, phases: Phases | None = None
) -> list[str]:
    """
    Lists what the deck still has to give for its initial state to be covered without
    equilibration.

    The state is covered when the deck gives the pressure and every saturation but one (the last
    follows from the others adding to 1), so a model with two phases needs one saturation and a
    model with one phase needs none. Any saturation of a present phase will do: a model with oil
    and water takes `SWAT` or `SOIL`. A model that lets gas dissolve in oil also needs `RS`, and
    one that lets oil vaporize also needs `RV`. A model without oil has no `RS`, `RV` or `SOIL`.

    :param deck_file: The deck to read.
    :param phases: The phases of the model, or `None` if the deck does not declare them, in which
        case oil, water and gas are all taken as present.
    :returns: What is missing, each entry naming the keyword, or the keywords any one of which would
        do, with a leading count when more than one of them is needed. Empty when nothing is missing.
    """
    present = deck_file.has_many("PRESSURE", "RS", "RV", "SWAT", "SGAS", "SOIL")
    has_oil = phases is None or phases.oil
    has_water = phases is None or phases.water
    has_gas = phases is None or phases.gas
    missing: list[str] = []
    if not present["PRESSURE"]:
        missing.append("`PRESSURE`")

    saturation_keywords = [
        keyword
        for keyword, exists in (("SWAT", has_water), ("SGAS", has_gas), ("SOIL", has_oil))
        if exists
    ]
    given = sum(present[keyword] for keyword in saturation_keywords)
    needed = len(saturation_keywords) - 1 - given
    if needed > 0:
        quoted = [f"`{keyword}`" for keyword in saturation_keywords if not present[keyword]]
        if needed == 1:
            missing.append(" or ".join(quoted))
        else:
            missing.append(f"{needed} of " + ", ".join(quoted[:-1]) + f" and {quoted[-1]}")

    if has_oil and (phases is None or phases.dissolved_gas_in_oil) and not present["RS"]:
        missing.append("`RS`")
    if has_oil and (phases is None or phases.vaporized_oil) and not present["RV"]:
        missing.append("`RV`")
    return missing


def initial_state_needs_equilibration(
    deck_file: DeckFile, *, phases: Phases | None = None
) -> bool:
    """
    Checks whether the deck leaves part of the initial state to equilibration.

    :param deck_file: The deck to read.
    :param phases: The phases of the model, or `None` if the deck does not declare them, in which
        case oil, water and gas are all taken as present.
    :returns: `True` if equilibration (`EQUIL`) is needed to fill in the rest, that is, if
        `missing_initial_state_arrays` finds anything missing.
    """
    return bool(missing_initial_state_arrays(deck_file, phases=phases))


def describe_phases(phases: Phases | None) -> str:
    """
    Names the phases of a model for a message.

    :param phases: The phases of the model, or `None` if they are not known.
    :returns: For example `"oil and water"` or `"oil, water and gas"`, and `"black-oil"` when the
        phases are not known.
    """
    if phases is None:
        return "black-oil"
    names = [phase.value for phase in phases.phases]
    if len(names) < 2:
        return "".join(names) or "empty"
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def derive_saturation_from_oil(
    known: CellArray, oil: CellArray, known_name: str, derived_name: str
) -> CellArray:
    """
    Derives the water or gas saturation that an oil saturation and the other one leave.

    :param known: Saturation of the phase that is given, of every cell.
    :param oil: Oil saturation of every cell.
    :param known_name: Name of the phase that is given, for messages.
    :param derived_name: Name of the phase being worked out, for messages.
    :returns: `1 - known - oil`, for every cell.
    :raises ValidationError: If the given saturations already add up to more than 1.
    """
    derived = 1.0 - np.asarray(known) - np.asarray(oil)
    if derived.size and float(derived.min()) < -1e-6:
        raise ValidationError(
            f"`oil_saturation` plus the {known_name} saturation exceeds 1.0, so the "
            f"{derived_name} saturation would be negative (by up to {-float(derived.min()):.3e})."
        )
    return typing.cast("CellArray", np.clip(derived, 0.0, 1.0))


@numba.njit(cache=True)
def derive_oil_saturation(
    water_saturation: NumberArray[OneDimension],
    gas_saturation: NumberArray[OneDimension],
    oil_saturation: NumberArray[OneDimension],
) -> tuple[Number, Number, Number, Number, Number]:
    """
    Fills `oil_saturation` with what the water and gas leave, limited to `[0, 1]`, and returns the
    ranges the validation needs, all from one pass over the cells.

    :returns: `(lowest water, highest water, lowest gas, highest gas, largest amount by which
        water plus gas exceeds 1)`.
    """
    lowest_water = np.inf
    highest_water = -np.inf
    lowest_gas = np.inf
    highest_gas = -np.inf
    largest_excess = -np.inf
    for index in range(water_saturation.shape[0]):
        water = water_saturation[index]
        gas = gas_saturation[index]
        lowest_water = min(lowest_water, water)
        highest_water = max(highest_water, water)
        lowest_gas = min(lowest_gas, gas)
        highest_gas = max(highest_gas, gas)
        largest_excess = max(largest_excess, water + gas - 1.0)
        oil_saturation[index] = min(max(1.0 - water - gas, 0.0), 1.0)
    return lowest_water, highest_water, lowest_gas, highest_gas, largest_excess


def get_temperature_array_from_regions(
    temperature: Temperature,
    pvt_region_index: IntCellArray,
    depth: CellArray,
) -> CellArray:
    """
    Evaluates a `Temperature` at every cell's depth, grouped by `PVTNUM` (the
    same grain `PVT.from_deck` resolves `Temperature` against, so PVT
    tables and this array stay consistent).

    Duck-types each region's spec. A bare number is broadcast, anything
    with an `at_depth` method (e.g. a depth-dependent table) is evaluated
    per cell.
    """
    result = np.empty(len(pvt_region_index), dtype=COMPUTE_DTYPE)
    for pvtnum, mask in iterate_regions(pvt_region_index):
        spec = temperature.region(pvtnum)
        if isinstance(spec, (TemperatureGradient, TemperatureTable)):
            result[mask] = spec.at_depth(depth[mask]).astype(COMPUTE_DTYPE, copy=False)  # type: ignore[union-attr]
        else:
            result[mask] = spec  # type: ignore[arg-type]
    return typing.cast(CellArray, result)


def resolve_temperature(
    reservoir: Reservoir,
    deck_file: DeckFile | None,
    temperature: Temperature | Number | CellArray | None,
    unit_system: UnitSystem | None = None,
) -> CellArray:
    """
    Resolves per-cell temperature. Explicit `temperature` kwarg > deck
    `RTEMP`/`TEMPVD` > error.
    """
    n_cells = reservoir.n_cells

    source: Temperature | None = None
    if isinstance(temperature, Temperature):
        source = temperature
    elif temperature is not None:
        return typing.cast(CellArray, np.full(n_cells, temperature, dtype=COMPUTE_DTYPE))
    elif deck_file is not None and (
        deck_file.has("RTEMP") or deck_file.has("TEMPVD") or deck_file.has("RTEMPVD")
    ):
        # Ensure that the load `Temperture`'s unit syatem is consistent with what we need
        unit_system = unit_system if unit_system is not None else reservoir.unit_system
        source = Temperature.from_deck(deck_file).convert(unit_system)
    else:
        raise ValidationError(
            "No temperature source available. Pass `temperature=` explicitly "
            "(a constant, or a `Temperature`), or supply a `deck_file` "
            "with `RTEMP`/`TEMPVD`."
        )

    pvt_region_index: IntCellArray = (
        reservoir.regions.pvt_region
        if reservoir.regions is not None and reservoir.regions.pvt_region is not None
        else typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))
    )
    return get_temperature_array_from_regions(
        temperature=source,
        pvt_region_index=pvt_region_index,
        depth=reservoir.depth,
    )


class InitialCapillaryPressures(typing.NamedTuple):
    """The capillary pressures of every cell at a state's saturations."""

    oil_water: CellArray
    """Shape `(n_cells,)`. `Pcow`."""

    gas_oil: CellArray
    """Shape `(n_cells,)`. `Pcgo`."""

    gas_water: CellArray
    """Shape `(n_cells,)`. `Pcgw`."""


def compute_initial_capillary_pressures(
    *,
    reservoir: Reservoir,
    water_saturation: CellArray,
    oil_saturation: CellArray,
    gas_saturation: CellArray,
    satfunc: SatFunc | None = None,
) -> InitialCapillaryPressures | None:
    """
    Returns the capillary pressures of every cell at the given saturations.

    They set the pressure of each phase (`bores.phase_pressures.compute_phase_pressures`), and
    through it the pressure each phase's properties are evaluated at in the masses of the initial
    state, in the same way as the PVT cache of a simulation does.

    :param reservoir: Reservoir geometry and rock properties, which give each cell's
        endpoint saturations and saturation region.
    :param water_saturation: Shape `(n_cells,)`.
    :param oil_saturation: Shape `(n_cells,)`.
    :param gas_saturation: Shape `(n_cells,)`.
    :param satfunc: The saturation functions. A region that has no capillary pressure has zero
        capillary pressure.
    :returns: The capillary pressures, or `None` if there are no saturation functions or none of
        their regions has capillary pressure, so that every phase sits at the reference pressure.
    """
    if satfunc is None:
        return None
    saturation_region = (
        reservoir.regions.saturation_region if reservoir.regions is not None else None
    )
    n_cells = len(water_saturation)
    if saturation_region is None:
        saturation_region = typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))

    rock = reservoir.rock
    endpoint_scaling = build_endpoint_scaling(
        rock=rock, satfunc=satfunc, saturation_region=saturation_region
    )
    result: InitialCapillaryPressures | None = None
    for satnum, mask in iterate_regions(saturation_region):
        capillary_pressure = satfunc.region(satnum).capillary_pressure
        if capillary_pressure is None:
            continue
        if result is None:
            result = InitialCapillaryPressures(
                oil_water=typing.cast(CellArray, np.zeros(n_cells, dtype=COMPUTE_DTYPE)),
                gas_oil=typing.cast(CellArray, np.zeros(n_cells, dtype=COMPUTE_DTYPE)),
                gas_water=typing.cast(CellArray, np.zeros(n_cells, dtype=COMPUTE_DTYPE)),
            )
        evaluated = capillary_pressure.evaluate(
            water_saturation=water_saturation[mask],  # type: ignore[arg-type]
            oil_saturation=oil_saturation[mask],  # type: ignore[arg-type]
            gas_saturation=gas_saturation[mask],  # type: ignore[arg-type]
            **get_capillary_overrides_of_cells(rock=rock, scaling=endpoint_scaling, cells=mask),
            **(
                get_leverett_rock_arguments(rock=rock, cells=mask)  # type: ignore[arg-type]
                if capillary_pressure_uses_rock(capillary_pressure)
                else {}
            ),
            **(
                dict(
                    endpoints=endpoint_scaling.select(mask),
                    axis_buffers=make_table_axis_buffers(
                        size=int(np.count_nonzero(mask))
                        if isinstance(mask, np.ndarray)
                        else n_cells,
                    ),
                )
                if endpoint_scaling is not None
                and isinstance(
                    capillary_pressure,
                    (ThreePhaseCapillaryPressureTable, TwoPhaseCapillaryPressureTable),
                )
                else {}
            ),
        )
        result.oil_water[mask] = evaluated["oil_water"]
        result.gas_oil[mask] = evaluated["gas_oil"]
        result.gas_water[mask] = evaluated["gas_water"]
    return result


def compute_water_phase_pressure(
    reservoir: Reservoir,
    state: ReservoirState,
    satfunc: SatFunc | None = None,
) -> CellArray:
    """
    Returns the initial water-phase pressure of every cell, which is the oil-phase pressure less the
    oil-water capillary pressure at the cell's saturations (`Pw = Po - Pcow`).

    :param reservoir: Reservoir geometry and rock properties, which give each cell's
        endpoint saturations and saturation region.
    :param state: The reservoir state, whose `pressure` is the oil-phase pressure.
    :param satfunc: The saturation functions. Without them, or for a region that has no
        capillary pressure, `Pcow` is taken as zero.
    :returns: Water-phase pressure of every cell, in the same unit system as `state`.
    """
    water_pressure = np.asarray(state.pressure).copy()
    capillary_pressures = compute_initial_capillary_pressures(
        reservoir=reservoir,
        water_saturation=state.water_saturation,
        oil_saturation=state.oil_saturation,
        gas_saturation=state.gas_saturation,
        satfunc=satfunc,
    )
    if capillary_pressures is not None:
        water_pressure -= capillary_pressures.oil_water
    return typing.cast(CellArray, water_pressure)


def initialize_water_gas_state(
    *,
    pvt: PVT,
    pvt_region_index: IntCellArray,
    pressure: CellArray,
    temperature: CellArray,
    gas_solubility_in_water: CellArray | None = None,
    salinity: CellArray | None = None,
    iterations: Integer | None = None,
    supersaturation_tolerance: Number | None = None,
) -> tuple[CellArray, CellArray]:
    """
    Returns the initial gas dissolved in water (`Rsw`) and the water bubble-point pressure of every cell.

    Each `PVTNUM` region's own tables are used, with `Rsw` read from its gas table:

    - Without `gas_solubility_in_water`, the water is taken as saturated with gas, `Rsw` is the
      saturated value at the cell's pressure and temperature, and the bubble-point pressure is the
      water table's value at that pressure. This is what `solution_gor` and
      `oil_bubble_point_pressure` do for oil when no `RS` is supplied.
    - With `gas_solubility_in_water`, the bubble-point pressure is the pressure at which saturated
      water holds that `Rsw`, capped at the cell's pressure since water cannot hold more gas than
      saturation. An `Rsw` below what the table holds at the lowest pressure searched (0.1% of the
      cell's pressure) gets that lowest pressure. An `Rsw` above the saturated value is kept as
      given and reported with a warning, since water cannot hold it at equilibrium.

    Looking up `Rsw` needs a salinity, so a region whose gas table holds `Rsw` data and has no
    default salinity needs `salinity` to be given.

    A region whose gas table has no `Rsw` data gets zero `Rsw` and zero bubble-point pressure when
    `Rsw` is not supplied. When it is supplied there, the bubble-point pressure falls back to the
    cell's pressure (saturated water).

    :param pvt: PVT tables for all regions.
    :param pvt_region_index: `PVTNUM` per cell.
    :param pressure: Shape `(n_cells,)` cell pressure.
    :param temperature: Shape `(n_cells,)` cell temperature.
    :param gas_solubility_in_water: Optional shape `(n_cells,)` explicit `Rsw`.
    :param salinity: Optional shape `(n_cells,)` water salinity (ppm NaCl). Each table's own
        default salinity is used where `None`.
    :param iterations: Bisection steps used to find the bubble-point pressure of an explicit `Rsw`.
        Defaults to the `WATER_BUBBLE_POINT_ITERATIONS` constant.
    :param supersaturation_tolerance: Fraction of the saturated `Rsw` by which an explicit `Rsw`
        may exceed it before it is reported. Defaults to the `PRESSURE_CONSISTENCY_TOLERANCE`
        constant.
    :returns: The `Rsw` array and the water bubble-point pressure array.
    :warns UserWarning: If an explicit `Rsw` exceeds the saturated value in any cell.
    """
    if iterations is None:
        iterations = c.WATER_BUBBLE_POINT_ITERATIONS

    supersaturation_tolerance = typing.cast(
        "Number",
        c.PRESSURE_CONSISTENCY_TOLERANCE
        if supersaturation_tolerance is None
        else supersaturation_tolerance,
    )
    supersaturated_cells = 0
    largest_excess = 0.0
    n_cells = len(pressure)
    solubility = np.zeros(n_cells, dtype=COMPUTE_DTYPE)
    bubble_point = np.zeros(n_cells, dtype=COMPUTE_DTYPE)

    for pvtnum, mask in iterate_regions(pvt_region_index):
        tables = pvt.region(pvtnum).tables
        p = pressure[mask]  # type: ignore
        t = temperature[mask]  # type: ignore
        s = salinity[mask] if salinity is not None else None  # type: ignore
        gas = tables.gas
        water = tables.water

        saturated = (
            gas.solubility_in_water(pressure=p, temperature=t, salinity=s)
            if gas is not None and gas.has_solubility_in_water
            else None
        )

        if gas_solubility_in_water is None:
            if saturated is None:
                continue
            solubility[mask] = saturated  # type: ignore
            region_bubble_point = (
                water.bubble_point_pressure(temperature=t, pressure=p, salinity=s)
                if water is not None
                else None
            )
            bubble_point[mask] = region_bubble_point if region_bubble_point is not None else p  # type: ignore
            continue

        rsw = np.asarray(gas_solubility_in_water[mask], dtype=COMPUTE_DTYPE)  # type: ignore
        solubility[mask] = rsw  # type: ignore
        if saturated is None:
            bubble_point[mask] = p  # type: ignore
            continue

        # Saturated `Rsw` rises with pressure, so the bubble point is found by bisection between
        # a pressure low enough to hold less than `rsw` and the cell's own pressure.
        saturated = np.broadcast_to(saturated, p.shape)
        excess = rsw - saturated * (1.0 + supersaturation_tolerance)
        if np.any(excess > 0.0):
            supersaturated_cells += int(np.count_nonzero(excess > 0.0))
            largest_excess = max(largest_excess, float(np.max(rsw - saturated)))
        search_dtype = np.result_type(p.dtype, COMPUTE_DTYPE)
        low = np.asarray(p * 1e-3, dtype=search_dtype)
        high = np.array(p, dtype=search_dtype, copy=True)
        middle = np.empty_like(high)
        above = np.empty(p.shape, dtype=np.bool_)
        for _ in range(iterations):  # type: ignore[arg-type]
            np.add(low, high, out=middle)
            middle *= 0.5
            holds = gas.solubility_in_water(pressure=middle, temperature=t, salinity=s)  # type: ignore[union-attr]
            below = np.broadcast_to(holds, p.shape) < rsw  # type: ignore[arg-type]
            np.logical_not(below, out=above)
            np.copyto(low, middle, where=below)
            np.copyto(high, middle, where=above)

        region_bubble_point = 0.5 * (low + high)
        # At or above the saturated value the water is saturated, so its bubble point is `p`.
        bubble_point[mask] = np.where(rsw >= saturated, p, region_bubble_point)  # type: ignore

    if supersaturated_cells:
        warnings.warn(
            f"{supersaturated_cells} cell(s) have more dissolved gas in water than the water can "
            f"hold at their pressure and temperature; the largest excess is {largest_excess:.4g}. "
            "The state does not lie on the fluid's saturation curve, so supply "
            "`gas_solubility_in_water` consistently with the pressure, or leave it out.",
            UserWarning,
            stacklevel=3,
        )
    return typing.cast(CellArray, solubility), typing.cast(CellArray, bubble_point)


def get_active_cells(grid: Grid, n_cells: Integer) -> BooleanCellArray | None:
    """
    Gets a mask of which cells of the grid take part in the flow simulation.

    :param grid: The grid whose cells are described.
    :param n_cells: Number of cells the arrays being initialized have.
    :returns: A boolean array with one entry per cell, or `None` when the grid does not describe
        exactly `n_cells` cells.
    """
    cell_statuses = np.asarray(grid.cell_statuses)
    if cell_statuses.shape != (n_cells,):
        return None
    return cell_statuses == int(CellStatus.ACTIVE)


def check_absent_oil_field(*, field: str, values: CellArray | None) -> None:
    """
    Checks that an array describing oil is zero everywhere, as it must be in a model with no oil.

    :param field: The name of the field, used in the error message.
    :param values: The values supplied for the field, or `None` if none were.
    :raises ValidationError: If any value is not zero.
    """
    if values is None:
        return
    largest = np.max(np.abs(np.asarray(values))) if np.size(values) else 0.0
    if largest > 0.0:
        raise ValidationError(
            f"`{field}` describes oil, but the model has no oil phase. It must be zero in every "
            f"cell, but it reaches {largest:.6g}."
        )


def warn_on_unused_dissolution_data(
    *,
    phases: Phases,
    solution_gor: CellArray,
    vaporized_oil_gas_ratio: CellArray,
    gas_solubility_in_water: CellArray,
) -> None:
    """
    Warns when a state holds dissolved or vaporized components that the model does not allow.

    A model that does not let gas dissolve in oil has no use for a nonzero `solution_gor`, and
    likewise for vaporized oil and gas dissolved in water. The values are kept as given.

    :param phases: The phases of the model and which components move between them.
    :param solution_gor: Gas dissolved in oil of every cell.
    :param vaporized_oil_gas_ratio: Oil vaporized in gas of every cell.
    :param gas_solubility_in_water: Gas dissolved in water of every cell.
    :warns UserWarning: For every array that is nonzero in a model that does not allow it.
    """
    checks = (
        ("solution_gor", solution_gor, phases.oil and not phases.dissolved_gas_in_oil),
        (
            "vaporized_oil_gas_ratio",
            vaporized_oil_gas_ratio,
            phases.oil and not phases.vaporized_oil,
        ),
        (
            "gas_solubility_in_water",
            gas_solubility_in_water,
            not phases.dissolved_gas_in_water,
        ),
    )
    nonzero = [field for field, values, not_allowed in checks if not_allowed and np.any(values)]
    if nonzero:
        names = ", ".join(f"`{field}`" for field in nonzero)
        warnings.warn(
            f"{names} {'is' if len(nonzero) == 1 else 'are'} nonzero, but the model does not "
            "allow it.",
            UserWarning,
            stacklevel=3,
        )


def warn_on_inconsistent_phase_state(
    *,
    pressure: CellArray,
    oil_bubble_point_pressure: CellArray,
    gas_dew_point_pressure: CellArray,
    water_saturation: CellArray,
    gas_saturation: CellArray,
    oil_saturation: CellArray,
    active: BooleanCellArray | None,
    explicit_fields: typing.Collection[str],
    oil_presence_saturation: Number | None = None,
    gas_presence_saturation: Number | None = None,
    free_phase_saturation: Number | None = None,
    pressure_consistency_tolerance: Number | None = None,
) -> None:
    """
    Warns about cells whose pressure, saturations and bubble or dew point cannot coexist.

    Oil that holds more dissolved gas than it can at its pressure must release it, so a cell with
    oil, no free gas and a pressure below the oil bubble point is not a state that can exist. Gas
    that holds more vaporized oil than it can at its pressure must drop it out, so a cell with gas,
    no free oil and a pressure below the gas dew point is not one either. Free gas in oil that is
    undersaturated, or free oil in undersaturated gas, is physically possible only as a transient,
    so it is reported as well. Only cells that take part in the flow simulation are examined.

    The state is still returned. A deliberate mismatch, such as a measured pressure history
    matched against a derived `Rs` profile, is a legitimate use of explicit arrays.

    :param pressure: Pressure of every cell.
    :param oil_bubble_point_pressure: Oil bubble-point pressure of every cell.
    :param gas_dew_point_pressure: Gas dew-point pressure of every cell.
    :param water_saturation: Water saturation of every cell.
    :param gas_saturation: Gas saturation of every cell.
    :param oil_saturation: Oil saturation of every cell.
    :param active: Which cells take part in the flow simulation, or `None` to examine all of them.
    :param explicit_fields: Names of the fields that were supplied rather than derived. They are
        named in the warning, since a state built only from equilibration or only from explicit
        arrays is consistent by construction and a mix is where an inconsistency arises.
    :param oil_presence_saturation: Oil saturation above which a cell is treated as holding oil.
        Defaults to the `OIL_PRESENCE_SATURATION` constant.
    :param gas_presence_saturation: Gas saturation above which a cell is treated as holding gas.
        Defaults to the `GAS_PRESENCE_SATURATION` constant.
    :param free_phase_saturation: Saturation at or below which a phase is treated as absent.
        Defaults to the `FREE_PHASE_SATURATION` constant.
    :param pressure_consistency_tolerance: Fraction of the bubble point or dew point by which a
        cell's pressure may stray from it before the cell is reported. Defaults to the
        `PRESSURE_CONSISTENCY_TOLERANCE` constant.
    :warns UserWarning: For every kind of inconsistency found.
    """
    oil_presence_saturation = typing.cast(
        "Number",
        c.OIL_PRESENCE_SATURATION if oil_presence_saturation is None else oil_presence_saturation,
    )
    gas_presence_saturation = typing.cast(
        "Number",
        c.GAS_PRESENCE_SATURATION if gas_presence_saturation is None else gas_presence_saturation,
    )
    free_phase_saturation = typing.cast(
        "Number",
        c.FREE_PHASE_SATURATION if free_phase_saturation is None else free_phase_saturation,
    )
    pressure_consistency_tolerance = typing.cast(
        "Number",
        c.PRESSURE_CONSISTENCY_TOLERANCE
        if pressure_consistency_tolerance is None
        else pressure_consistency_tolerance,
    )
    pressure_floor = 1.0 - pressure_consistency_tolerance
    pressure_ceiling = 1.0 + pressure_consistency_tolerance
    has_oil = oil_saturation > oil_presence_saturation
    has_gas = gas_saturation > gas_presence_saturation
    no_free_gas = gas_saturation <= free_phase_saturation
    no_free_oil = oil_saturation <= free_phase_saturation
    oil_below_bubble_point = pressure < oil_bubble_point_pressure * pressure_floor
    gas_below_dew_point = pressure < gas_dew_point_pressure * pressure_floor

    findings = {
        "oil below its bubble point without free gas": (
            has_oil & no_free_gas & oil_below_bubble_point,
            oil_bubble_point_pressure - pressure,
        ),
        "free gas in oil that is above its bubble point": (
            has_oil
            & (gas_saturation > free_phase_saturation)
            & (pressure > oil_bubble_point_pressure * pressure_ceiling),
            pressure - oil_bubble_point_pressure,
        ),
        "gas below its dew point without free oil": (
            has_gas & no_free_oil & gas_below_dew_point,
            gas_dew_point_pressure - pressure,
        ),
        # A dew point of zero is dry gas, which never holds vaporized oil, so it has no dew curve
        # for free oil to be inconsistent with
        "free oil in gas that is above its dew point": (
            has_gas
            & (oil_saturation > free_phase_saturation)
            & (gas_dew_point_pressure > 0.0)
            & (pressure > gas_dew_point_pressure * pressure_ceiling),
            pressure - gas_dew_point_pressure,
        ),
    }
    mixing = (
        f"Explicit fields: {sorted(explicit_fields)}."
        if explicit_fields
        else "No field was supplied explicitly."
    )
    descriptions: list[str] = []
    for description, (offending, shortfall) in findings.items():
        if active is not None:
            offending = offending & active

        count = int(offending.sum())
        if count:
            descriptions.append(
                f"{count} cell(s) have {description} (the largest difference is "
                f"{float(shortfall[offending].max()):.4g} in pressure units)"
            )

    if descriptions:
        warnings.warn(
            f"{'; '.join(descriptions)}. {mixing} The state does not lie on the fluid's "
            "saturation curve, so supply `pressure`, `solution_gor` and "
            "`vaporized_oil_gas_ratio` together, or let equilibration derive them together.",
            UserWarning,
            stacklevel=3,
        )


class InitialWaterScaling(typing.NamedTuple):
    """What honouring `SWATINIT` changed, see `scale_capillary_pressure_to_initial_water`."""

    water_saturation: CellArray
    """Water saturation of each cell, `SWATINIT` where it was honoured."""

    gas_saturation: CellArray
    """Gas saturation of each cell, limited to what the water leaves."""

    maximum_water_capillary_pressure: CellArray
    """`PCW` each honoured cell's capillary pressure curve is scaled to, `NaN` elsewhere."""

    connate_water_saturation: CellArray
    """The connate water of each honoured cell whose `SWL` was moved down to `SWATINIT`, `NaN` elsewhere."""

    honoured: BooleanCellArray
    """Which cells hold their `SWATINIT`."""


def rock_with_scaled_capillary_pressure(*, rock: Rock, result: InitialWaterScaling) -> Rock:
    """
    Returns the rock with the capillary pressure end-points `scale_capillary_pressure_to_initial_water`
    found, so that the simulator reads the same curves equilibrium was held on. Endpoint scaling
    is switched on, since the curves are now scaled.

    :param rock: The rock, left as it is.
    :param result: What honouring `SWATINIT` found.
    :returns: A rock whose `PCW` and `SWLPC` of the honoured cells are the found ones.
    """
    if not result.honoured.any():
        return rock

    def merged(current: CellArray | None, found: CellArray) -> CellArray:
        base = (
            np.full(len(found), np.nan, dtype=found.dtype)
            if current is None
            else np.array(current, dtype=found.dtype)
        )
        given = np.isfinite(found)
        base[given] = found[given]
        return typing.cast("CellArray", base)

    values = rock.drainage_endpoints or DrainageEndpoints(unit_system=rock.unit_system)
    values = attrs.evolve(
        values,
        maximum_oil_water_capillary_pressure=merged(
            values.maximum_oil_water_capillary_pressure, result.maximum_water_capillary_pressure
        ),
    )
    return attrs.evolve(
        rock,
        drainage_endpoints=values,
        capillary_connate_water_saturation=(
            merged(
                # A curve starts at the cell's own connate water unless `SWLPC` says otherwise
                rock.connate_water_saturation
                if rock.capillary_connate_water_saturation is None
                else rock.capillary_connate_water_saturation,
                result.connate_water_saturation,
            )
            if np.isfinite(result.connate_water_saturation).any()
            else rock.capillary_connate_water_saturation
        ),
        endpoint_scaling=True,
    )


SWATINIT_AGREEMENT_TOLERANCE: float = 1e-6
"""How close equilibrium's water saturation must be to `SWATINIT` for the cell to count as holding it."""


def scale_capillary_pressure_to_initial_water(
    *,
    initial_water_saturation: CellArray,
    capillary_target: CellArray,
    water_saturation: CellArray,
    gas_saturation: CellArray,
    rock: Rock,
    satfunc: SatFunc,
    saturation_region: IntCellArray,
) -> InitialWaterScaling:
    """
    Holds each cell at its `SWATINIT` by rescaling its oil-water capillary pressure curve, as
    Eclipse does: the curve's `PCW` becomes `P_target * Pc_t,max / Pc_t(a(SWATINIT))`, where
    `P_target = Po - Pw` is the capillary pressure equilibrium asks of the cell, `Pc_t` the
    table's own curve, `Pc_t,max` its largest pressure and `a` the cell's map of its saturation
    range onto the table's. The cell then holds `SWATINIT` and is in equilibrium on its own curve.

    A cell whose `SWATINIT` is below its `SWLPC` has its connate water, and the start of its
    capillary pressure curve, moved down to it. Gas in a cell is limited to `1 - SWATINIT`,
    so `SWATINIT` wins where it and the gas-oil inversion overlap.

    A cell keeps the saturation equilibrium gave it, with a warning that counts them (unless the
    saturation already is its `SWATINIT`, as in the water zone, where nothing is left to honour),
    when
    equilibrium asks for no positive capillary pressure of it (it is at or below the free water
    level, or no water profile reaches it), when its region has no tabulated oil-water capillary
    pressure curve, which excludes parametric models and hysteresis tables, or when the table's
    curve is zero at its `SWATINIT`, which leaves nothing to scale.

    :param initial_water_saturation: `SWATINIT` of each cell, `NaN` where the deck gave none.
    :param capillary_target: `Po - Pw` of each cell from equilibration, `NaN` where unknown.
    :param water_saturation: Water saturation equilibration gave.
    :param gas_saturation: Gas saturation equilibration gave.
    :param rock: The rock, whose end-points scale the curves.
    :param satfunc: The saturation functions.
    :param saturation_region: Saturation region number of each cell.
    :returns: The saturations and what the honoured cells' curves are scaled to.
    """
    n_cells = len(water_saturation)
    water = np.array(water_saturation, dtype=COMPUTE_DTYPE)
    gas = np.array(gas_saturation, dtype=COMPUTE_DTYPE)
    maximum_pressure = np.full(n_cells, np.nan, dtype=COMPUTE_DTYPE)
    connate = np.full(n_cells, np.nan, dtype=COMPUTE_DTYPE)
    honoured = np.zeros(n_cells, dtype=np.bool_)
    wanted = np.isfinite(initial_water_saturation)
    if not wanted.any():
        return InitialWaterScaling(
            water_saturation=typing.cast("CellArray", water),
            gas_saturation=typing.cast("CellArray", gas),
            maximum_water_capillary_pressure=typing.cast("CellArray", maximum_pressure),
            connate_water_saturation=typing.cast("CellArray", connate),
            honoured=typing.cast("BooleanCellArray", honoured),
        )

    # A cell that equilibrium already holds at its `SWATINIT` (the water zone, where both are 1)
    # has nothing left to honour, so it is not counted among those that are not
    unreachable = np.count_nonzero(
        wanted
        & ~(capillary_target > 0.0)
        & (np.abs(initial_water_saturation - water) > SWATINIT_AGREEMENT_TOLERANCE)
    )
    wanted &= capillary_target > 0.0
    scaling = build_endpoint_scaling(
        rock=rock, satfunc=satfunc, saturation_region=saturation_region
    )
    without_table = flat_curve = 0
    for satnum, selector in iterate_regions(saturation_region):
        region = satfunc.region(satnum)
        water_table = get_maximum_water_capillary_pressure(region.capillary_pressure)
        cells = np.flatnonzero(wanted if isinstance(selector, slice) else wanted & selector)
        if cells.size == 0:
            continue
        if water_table is None or water_table[0] <= 0.0:
            without_table += cells.size
            continue
        table_maximum, pressure_key = water_table
        gas_water = pressure_key == "gas_water"

        target = np.asarray(capillary_target[cells], dtype=np.float64)
        swatinit = np.asarray(initial_water_saturation[cells], dtype=np.float64)
        endpoints = (
            scaling.select(cells)  # type: ignore[arg-type]
            if scaling is not None
            else get_table_endpoints(table=region.relative_permeability)
        )
        start = np.broadcast_to(endpoints.capillary_connate_water, swatinit.shape)
        moved = swatinit < start - 1e-12
        # The curve is read as the table has it, so no `PCW` scales it, and from the saturation
        # the cell is held at, which is where its range starts if that is below `SWLPC`
        unscaled = endpoints._replace(
            capillary_connate_water=np.where(moved, swatinit, start),
            maximum_oil_water_capillary_pressure=np.full(1, np.nan),
        )
        pressure = np.asarray(
            region.capillary_pressure.evaluate(  # type: ignore[union-attr]
                water_saturation=swatinit,
                oil_saturation=np.zeros_like(swatinit) if gas_water else 1.0 - swatinit,
                gas_saturation=1.0 - swatinit if gas_water else np.zeros_like(swatinit),
                endpoints=unscaled,
                axis_buffers=make_table_axis_buffers(size=cells.size),
            )[pressure_key],
            dtype=np.float64,
        )
        usable = pressure > 0.0
        flat_curve += np.count_nonzero(~usable)
        cells, target, swatinit, pressure, moved = (
            cells[usable],
            target[usable],
            swatinit[usable],
            pressure[usable],
            moved[usable],
        )
        maximum_pressure[cells] = target * table_maximum / pressure
        connate[cells[moved]] = swatinit[moved]
        water[cells] = swatinit
        honoured[cells] = True

    gas[honoured] = np.minimum(gas[honoured], 1.0 - water[honoured])
    reasons: list[str] = []
    for count, reason in (
        (
            unreachable,
            "equilibrium asks them for no positive capillary pressure (they are at or below the free water level, or no water contact reaches them)",
        ),
        (without_table, "their region has no tabulated oil-water capillary pressure curve"),
        (flat_curve, "their capillary pressure curve is zero at that saturation"),
    ):
        if count:
            reasons.append(f"in {count} cell(s) because {reason}")

    if reasons:
        warnings.warn(
            f"`SWATINIT` is not honoured {'; '.join(reasons)}; those cells keep the water "
            "saturation equilibration gave them.",
            category=UserWarning,
            stacklevel=3,
        )
    return InitialWaterScaling(
        water_saturation=typing.cast("CellArray", water),
        gas_saturation=typing.cast("CellArray", gas),
        maximum_water_capillary_pressure=typing.cast("CellArray", maximum_pressure),
        connate_water_saturation=typing.cast("CellArray", connate),
        honoured=typing.cast("BooleanCellArray", honoured),
    )


def resolve_held_vaporized_water_ratio(
    *,
    explicit: CellArray | None,
    deck_file: DeckFile | None,
    reservoir: Reservoir,
    unit_system: UnitSystem,
) -> CellArray | None:
    """
    Finds the `Rvw` that the gas of a cell with no liquid water holds, from the arrays and tables
    given.

    The order is the explicit array, the deck's `RVW`, then the `RVWVD` table that the `EQUIL`
    record of the cell's equilibration region names (the table item `RVVD` uses), at the cell's
    depth. A region whose record names no table holds the saturated value, as `NaN`.

    :param explicit: The array passed in, or `None`.
    :param deck_file: The deck to read `RVW` and `RVWVD` from, if any.
    :param reservoir: The reservoir, for its cells' depths and equilibration regions.
    :param unit_system: Unit system of the model, which `RVW` and `RVWVD` must be given in.
    :returns: Shape `(n_cells,)` ratio in the model's units, or `None` when nothing gives one.
    :raises ValidationError: If an array has the wrong shape or is not finite and non-negative, or
        the deck is in another unit system than the model, or the table an `EQUIL` record names is not in `RVWVD`.
    """
    n_cells = reservoir.n_cells
    ratio = explicit
    if ratio is None and deck_file is not None:
        keywords = [name for name in ("RVW", "RVWVD") if deck_file.has(name)]
        if keywords and deck_file.unit_system != unit_system:
            raise ValidationError(
                f"The deck is in {deck_file.unit_system.value} units but the reservoir is in "
                f"{unit_system.value} units, so {keywords[0]} would be read in the wrong units."
            )
        # A FIELD deck gives the ratio in STB/Mscf, while this codebase works in STB/scf
        factor = c.SCF_TO_MSCF if deck_file.unit_system == UnitSystem.FIELD else 1.0
        deck_array = deck_file.get("RVW") if deck_file.has("RVW") else None
        if deck_array is not None:
            ratio = typing.cast(CellArray, np.asarray(deck_array) * factor)
        elif deck_file.has("RVWVD"):
            # Each region takes the table its `EQUIL` record names, as `RVVD` is taken. A region
            # that names none holds the saturated value, which a `NaN` stands for
            equilibrium = Equilibrium.from_deck(deck_file)
            regions = reservoir.regions
            region_index = (
                regions.equilibrium_region
                if regions is not None and regions.equilibrium_region is not None
                else np.ones(n_cells, dtype=np.int32)
            )
            depth = reservoir.depth
            values = np.full(n_cells, np.nan, dtype=COMPUTE_DTYPE)
            for number in np.unique(region_index):
                region = equilibrium.region(int(number))
                if not region.uses_rvvd:
                    continue
                table = (equilibrium.rvwvd_tables or {}).get(region.rvvd_table)
                if table is None:
                    raise ValidationError(
                        f"`RVWVD` has no table {region.rvvd_table}, which the `EQUIL` record of "
                        f"equilibration region {number} names."
                    )
                mask = region_index == number
                values[mask] = table.at_depth(depth[mask])  # type: ignore[arg-type]
            ratio = typing.cast(CellArray, values)
    if ratio is None:
        return None
    ratio = np.asarray(ratio, dtype=COMPUTE_DTYPE)  # type: ignore[assignment]
    if ratio.shape != (n_cells,):  # type: ignore[union-attr]
        raise ValidationError(
            f"The vaporized water-gas ratio has shape {ratio.shape}; expected ({n_cells},)."  # type: ignore[union-attr]
        )
    given = ratio[~np.isnan(ratio)]  # type: ignore[index]
    if n_cells > 0 and not (np.isfinite(given).all() and (given.size == 0 or given.min() >= 0.0)):
        raise ValidationError("The vaporized water-gas ratio must be finite and non-negative.")
    return typing.cast(CellArray, ratio)


def initialize_state_and_rock(
    reservoir: Reservoir,
    pvt: PVT,
    *,
    deck_file: DeckFile | None = None,
    equilibrium: Equilibrium | None = None,
    satfunc: SatFunc | None = None,
    temperature: Temperature | Number | CellArray | None = None,
    pressure: CellArray | None = None,
    water_saturation: CellArray | None = None,
    gas_saturation: CellArray | None = None,
    oil_saturation: CellArray | None = None,
    solution_gor: CellArray | None = None,
    vaporized_oil_gas_ratio: CellArray | None = None,
    vaporized_water_gas_ratio: CellArray | None = None,
    gas_solubility_in_water: CellArray | None = None,
    water_salinity: CellArray | None = None,
    depth_step: Number = 1.0,
    hysteresis_enabled: Boolean = False,
    saturation_samples: Integer | None = None,
    phases: DeckPhases | None = None,
    oil_presence_saturation: Number | None = None,
    gas_presence_saturation: Number | None = None,
    free_phase_saturation: Number | None = None,
    pressure_consistency_tolerance: Number | None = None,
    capillary_effects_enabled: Boolean = True,
    check_consistency: Boolean = True,
) -> tuple[ReservoirState, Rock]:
    """
    Builds a complete `ReservoirState` from equilibration data (e.g `EQUIL`) and/or explicit
    arrays, and the rock the state is in equilibrium on.

    The rock is the one of `reservoir`, unless the rock gives `SWATINIT` and the water
    saturation comes from equilibration with capillary pressure: then each cell's oil-water
    capillary pressure curve is scaled to hold that saturation (see
    `scale_capillary_pressure_to_initial_water`), and the rock returned has those curves' `PCW` and `SWLPC`.
    A simulation has to use that rock, or the state would not be in equilibrium.

    "Explicit array/keyword" means either the corresponding kwarg here, or
    (if the kwarg is `None`) the matching `PRESSURE`/`SWAT`/`SGAS`/`RS`/`RV`
    keyword in `deck_file`. Any field left uncovered by both is filled in
    from equilibration, which therefore only runs at all if at least one
    field needs it. `oil_saturation` is derived as
    `1 - water_saturation - gas_saturation` unless it is given too (see `oil_saturation` below).

    `oil_bubble_point_pressure` and `gas_dew_point_pressure` are taken from
    equilibration when it derives the matching `solution_gor` and `vaporized_oil_gas_ratio`.
    Wherever one of those is given explicitly, or no equilibration is involved, each
    `PVTNUM` region's own PVT tables are queried per-cell -
    `oil_bubble_point_pressure` from `PVTTable.bubble_point_pressure(temperature,
    solution_gor)` on the oil table, `gas_dew_point_pressure` from
    `PVTTable.dew_point_pressure(temperature, vaporized_oil_ratio)` on the gas table - and only
    fall back to an assumption where a table has no such data: saturated oil
    (`oil_bubble_point_pressure = pressure`) and no free gas ever
    (`gas_dew_point_pressure = 0`).

    A model with gas and water and no oil has no oil saturation, so its water and gas saturations
    must add up to 1. Its `pressure` is the water pressure, and the gas pressure is that plus the
    gas-water capillary pressure.

    Gas dissolved in water (`gas_solubility_in_water`) is never derived by equilibration. It is
    taken from the `gas_solubility_in_water` kwarg, or the `RSW` keyword in `deck_file`, and
    otherwise each `PVTNUM` region's gas table gives the value for water saturated with gas at the
    cell's pressure and temperature, which is zero where that table has no `Rsw` data. The
    `water_bubble_point_pressure` follows from it, see `initialize_water_gas_state`.

    Note:
    Ensure the unit system of all inputs (`reservoir`, `pvt`, ..., and any explicit arrays) is consistent.
    The function will raise a `ValidationError` if there is a detected mismatch.

    :param reservoir: Reservoir geometry and rock properties.
    :param pvt: PVT tables for all regions.
    :param deck_file: Optional `DeckFile` to read explicit arrays from.
    :param equilibrium: Optional `Equilibrium` for any fields not covered by an
        explicit array/keyword.
    :param satfunc: Optional `SatFunc` for capillary-pressure-based
        saturations instead of a sharp contact. If supplied and
        `reservoir.regions.saturation_region` (SATNUM) is unavailable, every
        cell defaults to saturation region 1 and a `UserWarning` is raised
        (see `initialize_equilibrium_arrays`).
    :param temperature: Optional per-cell temperature (constant or `Temperature`)
        for equilibration. If `None`, will be read from `deck_file` if available.
    :param pressure: Optional explicit pressure array (overrides `PRESSURE` keyword).
    :param water_saturation: Optional explicit water saturation array (overrides `SWAT` keyword).
    :param gas_saturation: Optional explicit gas saturation array (overrides `SGAS` keyword).
    :param oil_saturation: Optional explicit oil saturation array (overrides the `SOIL` keyword).
        Any two of water, gas and oil saturation fix the third. Given with both water and gas
        saturation it has to agree with them. Given with one of them it sets the other, so that
        saturation needs no equilibration. Given alone it cannot say how the rest splits between
        water and gas, so it is ignored with a warning.
    :param solution_gor: Optional explicit solution GOR array (overrides `RS` keyword).
    :param vaporized_oil_gas_ratio: Optional explicit vaporized oil ratio array (overrides `RV` keyword).
    :param vaporized_water_gas_ratio: Optional explicit `Rvw` array that the gas of a cell with no
        liquid water holds, in the same units as `vaporized_oil_gas_ratio` (overrides the `RVW`
        keyword, which overrides `RVWVD`). Used only by a model whose gas carries water vapor. Gas
        beside liquid water holds the saturated value, and every cell does where nothing is given.
    :param gas_solubility_in_water: Optional explicit gas solubility in water (`Rsw`) array, in the
        same units as `solution_gor` (overrides `RSW` keyword).
    :param water_salinity: Optional per-cell water salinity (ppm NaCl) used to look up `Rsw` and the
        water bubble-point pressure. Each PVT table's own default salinity is used if `None`.
    :param depth_step: Step size for hydrostatic integration in equilibration.
    :param hysteresis_enabled: If `True`, initialize hysteresis state from the
        resolved saturations (`Hysteresis.from_saturation`) for
        later scanning-curve tracking. Works regardless of whether
        saturations came from a sharp contact or capillary-pressure
        inversion; `satfunc` is not itself required.
    :param saturation_samples: Sample count for the capillary-pressure
        inversion grid, forwarded to `initialize_equilibrium_arrays` when
        `satfunc` is supplied.
        Defaults to the `CAPILLARY_INVERSION_SATURATION_SAMPLES` constant.
    :param phases: The phases the model has. When omitted they are read from `deck_file`, if it
        declares any, and otherwise the model has oil unless none of its PVT regions has an oil
        table.
    :param oil_presence_saturation: Oil saturation above which a cell is treated as holding oil
        when the state is checked for consistency. Defaults to `OIL_PRESENCE_SATURATION`.
    :param gas_presence_saturation: Gas saturation above which a cell is treated as holding gas
        when the state is checked for consistency. Defaults to `GAS_PRESENCE_SATURATION`.
    :param free_phase_saturation: Saturation at or below which a phase is treated as absent when
        the state is checked for consistency. Defaults to `FREE_PHASE_SATURATION`.
    :param pressure_consistency_tolerance: Fraction of the bubble or dew point by which a cell's
        pressure may stray from it before the state is reported as inconsistent. Defaults to
        `PRESSURE_CONSISTENCY_TOLERANCE`.
    :param capillary_effects_enabled: Whether capillary pressure separates the phase pressures,
        which set the pressure each phase's properties are evaluated at for the masses and the
        gas dissolved in water. Match it to `PhysicsOptions.capillary_effects_enabled`, so that
        the initial state agrees with the PVT cache of the simulation. If `False`, every phase is
        evaluated at the reference pressure.
    :param check_consistency: Warn about cells whose pressure, saturations and bubble or dew point
        cannot coexist. Turn it off for a state a run has already solved, such as one read from a
        restart file, where `DRSDT` or `DRVDT` can leave free gas in oil below its saturated
        `Rs`.
    :raises ValidationError: If some field is covered by neither an
        explicit array/keyword nor `equilibrium`/`deck_file`, if `reservoir`
        and `pvt` unit systems disagree, or if `equilibrium`/`satfunc`
        (when supplied) don't share that same unit system, or if
        saturations are physically inconsistent.
    :warns UserWarning: If `satfunc` is supplied but
        `reservoir.regions.saturation_region` (`SATNUM`) is unavailable; see
        `initialize_equilibrium_arrays`. Also if exactly one of
        `pressure`/`solution_gor` (or `pressure`/`vaporized_oil_gas_ratio`) is
        explicit while the other is equilibration-derived, since `EQUIL`
        derives `solution_gor`/`vaporized_oil_gas_ratio` from its own
        internally-integrated hydrostatic pressure profile, not from an
        explicit `pressure` override as the two may end up off the oil
        bubble-point / gas dew-point curve together.
    """
    if saturation_samples is None:
        saturation_samples = c.CAPILLARY_INVERSION_SATURATION_SAMPLES
    if phases is None and deck_file is not None and declares_phases(deck_file):
        phases = read_deck_phases(deck_file)

    has_oil = phases.oil if phases is not None else pvt.has_oil

    n_cells = reservoir.n_cells
    unit_system = reservoir.unit_system
    if pvt.unit_system != unit_system:
        raise ValidationError(
            f"`reservoir.unit_system` ({unit_system.value!r}) does not "
            f"match `pvt.unit_system` ({pvt.unit_system.value!r})."
        )
    if equilibrium is not None and equilibrium.unit_system != unit_system:
        raise ValidationError(
            f"`reservoir.unit_system` ({unit_system.value!r}) does not "
            f"match `equilibrium.unit_system` ({equilibrium.unit_system.value!r})."
        )
    if satfunc is not None and satfunc.unit_system != unit_system:
        raise ValidationError(
            f"`reservoir.unit_system` ({unit_system.value!r}) does not "
            f"match `satfunc.unit_system` ({satfunc.unit_system.value!r})."
        )
    if isinstance(temperature, Temperature) and temperature.unit_system != unit_system:
        raise ValidationError(
            f"`reservoir.unit_system` ({unit_system.value!r}) does not "
            f"match `temperature.unit_system` ({temperature.unit_system.value!r})."
        )

    temperature_array = resolve_temperature(
        reservoir=reservoir,
        deck_file=deck_file,
        temperature=temperature,
        unit_system=unit_system,
    )
    explicit: dict[str, CellArray | None] = {
        "pressure": pressure,
        "water_saturation": water_saturation,
        "gas_saturation": gas_saturation,
        "solution_gor": solution_gor,
        "vaporized_oil_gas_ratio": vaporized_oil_gas_ratio,
    }
    field_keywords = {
        "pressure": "PRESSURE",
        "water_saturation": "SWAT",
        "gas_saturation": "SGAS",
        "solution_gor": "RS",
        "vaporized_oil_gas_ratio": "RV",
    }
    if deck_file is not None:
        if deck_file.unit_system != unit_system:
            dimensional_keywords = [
                keyword
                for field, keyword in field_keywords.items()
                if explicit[field] is None
                and keyword in ("PRESSURE", "RS", "RV")
                and deck_file.get(keyword) is not None
            ]
            if deck_file.has("RSW") and gas_solubility_in_water is None:
                dimensional_keywords.append("RSW")
            if dimensional_keywords:
                raise ValidationError(
                    f"The deck is in {deck_file.unit_system.value} units but the reservoir is in "
                    f"{unit_system.value} units, so {', '.join(dimensional_keywords)} would be read "
                    "in the wrong units. Convert the reservoir to the deck's unit system, or pass "
                    "the arrays explicitly in the reservoir's units."
                )
        # A FIELD deck gives `RS` in Mscf/stb and `RV` in stb/Mscf, while this codebase works in
        # scf/stb and stb/scf. Arrays passed in directly are already in the codebase's units.
        deck_unit_factors = (
            {"RS": c.MSCF_TO_SCF, "RV": c.SCF_TO_MSCF}
            if deck_file.unit_system == UnitSystem.FIELD
            else {}
        )
        for field, keyword in field_keywords.items():
            if explicit[field] is None:
                deck_array = deck_file.get(keyword)
                if deck_array is not None:
                    factor = deck_unit_factors.get(keyword)
                    if factor is not None:
                        deck_array = np.asarray(deck_array) * factor
                    explicit[field] = typing.cast(CellArray, deck_array)

    explicit_oil_saturation: CellArray | None = oil_saturation
    if explicit_oil_saturation is None and deck_file is not None:
        explicit_oil_saturation = deck_file.get("SOIL")
    if explicit_oil_saturation is not None:
        explicit_oil_saturation = typing.cast(
            "CellArray",
            np.asarray(explicit_oil_saturation, dtype=COMPUTE_DTYPE),
        )
        has_water = phases is None or phases.water
        has_gas = phases is None or phases.gas
        known_water = explicit["water_saturation"]
        known_gas = explicit["gas_saturation"]
        if known_water is not None and known_gas is None and has_gas:
            explicit["gas_saturation"] = derive_saturation_from_oil(
                known=known_water,
                oil=explicit_oil_saturation,
                known_name="water",
                derived_name="gas",
            )
        elif known_gas is not None and known_water is None and has_water:
            explicit["water_saturation"] = derive_saturation_from_oil(
                known=known_gas,
                oil=explicit_oil_saturation,
                known_name="gas",
                derived_name="water",
            )
        elif known_water is None and known_gas is None:
            if has_water and not has_gas:
                explicit["water_saturation"] = typing.cast(
                    CellArray, np.clip(1.0 - explicit_oil_saturation, 0.0, 1.0)
                )
            elif has_gas and not has_water:
                explicit["gas_saturation"] = typing.cast(
                    CellArray, np.clip(1.0 - explicit_oil_saturation, 0.0, 1.0)
                )
            else:
                warnings.warn(
                    "An oil saturation was given without a water or gas saturation, which "
                    "cannot say how the rest splits between water and gas, so it is ignored.",
                    category=UserWarning,
                    stacklevel=2,
                )
                explicit_oil_saturation = None

    # The saturation of the phase a model lacks is 0, and the last saturation of the phases it
    # has is what the others leave, so a model with two phases needs one saturation, not two.
    # Only a saturation that is known leaves the other to be derived, so this never stands in
    # for equilibration.
    if phases is not None:
        known_water = explicit["water_saturation"]
        known_gas = explicit["gas_saturation"]
        if not phases.gas and known_gas is None and known_water is not None:
            explicit["gas_saturation"] = typing.cast(
                CellArray, np.zeros(n_cells, dtype=COMPUTE_DTYPE)
            )
        if not phases.water and known_water is None and known_gas is not None:
            explicit["water_saturation"] = typing.cast(
                CellArray, np.zeros(n_cells, dtype=COMPUTE_DTYPE)
            )
        if not phases.oil and phases.water and phases.gas:
            if known_water is not None and known_gas is None:
                explicit["gas_saturation"] = typing.cast(
                    CellArray, np.clip(1.0 - np.asarray(known_water), 0.0, 1.0)
                )
            elif known_gas is not None and known_water is None:
                explicit["water_saturation"] = typing.cast(
                    CellArray, np.clip(1.0 - np.asarray(known_gas), 0.0, 1.0)
                )

    # A model without oil has no dissolved gas or vaporized oil to derive, and a model that does
    # not let gas dissolve in oil or oil vaporize into gas has no use for that ratio, so only
    # the rest can call for equilibration.
    oil_dependent_fields = ("solution_gor", "vaporized_oil_gas_ratio")
    unused_fields = {
        "solution_gor": not has_oil or (phases is not None and not phases.dissolved_gas_in_oil),
        "vaporized_oil_gas_ratio": not has_oil
        or (phases is not None and not phases.vaporized_oil),
    }
    equilibrated_fields = [field for field in explicit if not unused_fields.get(field)]
    if not has_oil:
        for field in oil_dependent_fields:
            check_absent_oil_field(field=field, values=explicit[field])
        if explicit_oil_saturation is not None:
            check_absent_oil_field(field="oil_saturation", values=explicit_oil_saturation)

    equilibrium_arrays: EquilibriumArrays | None = None
    if any(explicit[field] is None for field in equilibrated_fields):
        if equilibrium is None:
            if deck_file is not None and deck_file.get("EQUIL"):
                equilibrium = Equilibrium.from_deck(deck_file).convert(unit_system)
            else:
                missing = [field for field in equilibrated_fields if explicit[field] is None]
                raise ValidationError(
                    f"The initial state of this {describe_phases(phases)} model is not covered: "
                    f"{', '.join(f'`{field}`' for field in missing)} "
                    f"{'is' if len(missing) == 1 else 'are'} not given, and there is no "
                    "`EQUIL` data to derive "
                    f"{'it' if len(missing) == 1 else 'them'} from. Give them as arguments or "
                    "as deck keywords (a saturation that the others leave is derived), or "
                    "supply `equilibrium` or a deck with `EQUIL`."
                )
        equilibrium_arrays = initialize_equilibrium_arrays(
            reservoir=reservoir,
            pvt=pvt,
            equilibrium=equilibrium,
            temperature=temperature_array,
            satfunc=satfunc,
            depth_step=depth_step,
            saturation_samples=saturation_samples,
            phases=phases,
        )

        # `pressure` and `solution_gor`/`vaporized_oil_gas_ratio` are physically
        # coupled through the oil bubble-point / gas dew-point curve. `EQUIL`
        # derives Rs/Rv from its own internally-integrated hydrostatic
        # pressure profile, not from an explicit `pressure` override, so
        # taking exactly one of the pair from `EQUIL` and the other from an
        # explicit array/keyword can silently produce a state that isn't on
        # that curve (e.g. an Rs inconsistent with the stored pressure).
        # Supplying both explicitly, or neither, keeps them consistent by
        # construction; this only warns (rather than raising) since a
        # deliberately mismatched pair, e.g. a measured `pressure` history-
        # matched against an `EQUIL`-only Rs/Rv profile, is a legitimate,
        # if unusual, use of the per-field override contract above.
        pressure_is_explicit = explicit["pressure"] is not None
        mismatched_fields = [
            field
            for field in (oil_dependent_fields if has_oil else ())
            if pressure_is_explicit != (explicit[field] is not None)
        ]
        if mismatched_fields:
            names = ", ".join(f"`{field}`" for field in mismatched_fields)
            warnings.warn(
                f"`pressure` is explicit but {names} "
                f"{'is' if len(mismatched_fields) == 1 else 'are'} `EQUIL`-derived (or vice "
                "versa); the two may be physically inconsistent since `EQUIL` derives them from "
                "its own internally-integrated hydrostatic pressure profile, not from the "
                "explicit `pressure` array. Supply both explicitly, or neither, to guarantee a "
                "state consistent with the oil bubble-point / gas dew-point curve.",
                UserWarning,
                stacklevel=2,
            )

    def resolve(field: str, equilibrium_value: CellArray | None) -> CellArray:
        value = explicit[field]
        if value is None and unused_fields.get(field):
            if not has_oil or equilibrium_value is None:
                return typing.cast("CellArray", np.zeros(n_cells, dtype=COMPUTE_DTYPE))
            return equilibrium_value
        if value is not None:
            array = np.asarray(value, dtype=COMPUTE_DTYPE)
            if array.shape != (n_cells,):
                raise ValidationError(
                    f"Explicit `{field}` has shape {array.shape}; expected ({n_cells},)."
                )
            return typing.cast(CellArray, array)
        assert equilibrium_value is not None  # Guaranteed by the branch above
        return equilibrium_value

    pressure_array = resolve(
        "pressure",
        equilibrium_arrays.pressure if equilibrium_arrays is not None else None,
    )
    water_saturation_array = resolve(
        "water_saturation",
        equilibrium_arrays.water_saturation if equilibrium_arrays is not None else None,
    )
    gas_saturation_array = resolve(
        "gas_saturation",
        equilibrium_arrays.gas_saturation if equilibrium_arrays is not None else None,
    )
    solution_gor_array = resolve(
        "solution_gor",
        equilibrium_arrays.solution_gor if equilibrium_arrays is not None else None,
    )
    vaporized_oil_ratio_array = resolve(
        "vaporized_oil_gas_ratio",
        equilibrium_arrays.vaporized_oil_gas_ratio if equilibrium_arrays is not None else None,
    )
    if equilibrium_arrays is not None:
        oil_bubble_point_pressure_array = equilibrium_arrays.oil_bubble_point_pressure
        gas_dew_point_pressure_array = equilibrium_arrays.gas_dew_point_pressure
    else:
        # Filled in per-`PVTNUM` below from each region's own PVT tables.
        # `oil_bubble_point_pressure_array` falls back to `pressure_array` (assume
        # saturated oil) and `gas_dew_point_pressure_array` falls back to zero
        # (assume no free gas) only where a region's table has no
        # bubble-/dew-point data of its own.
        oil_bubble_point_pressure_array = (
            pressure_array.copy() if has_oil else np.zeros(n_cells, dtype=COMPUTE_DTYPE)
        )
        gas_dew_point_pressure_array = np.zeros(n_cells, dtype=COMPUTE_DTYPE)

    initial_water_saturation = reservoir.rock.initial_water_saturation
    if initial_water_saturation is not None and np.isfinite(initial_water_saturation).any():
        if (
            equilibrium_arrays is None
            or explicit["water_saturation"] is not None
            or satfunc is None
            or not capillary_effects_enabled
        ):
            warnings.warn(
                "`SWATINIT` is ignored, because the water saturation is given explicitly or "
                "equilibrium does not use capillary pressure.",
                category=UserWarning,
                stacklevel=2,
            )
        else:
            honoured = scale_capillary_pressure_to_initial_water(
                initial_water_saturation=initial_water_saturation,
                capillary_target=equilibrium_arrays.oil_water_capillary_target,
                water_saturation=water_saturation_array,
                gas_saturation=gas_saturation_array,
                rock=reservoir.rock,
                satfunc=satfunc,
                saturation_region=(
                    reservoir.regions.saturation_region
                    if reservoir.regions is not None
                    and reservoir.regions.saturation_region is not None
                    else typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))
                ),
            )
            water_saturation_array = honoured.water_saturation
            if explicit["gas_saturation"] is None:
                gas_saturation_array = honoured.gas_saturation
            reservoir = Reservoir(
                grid=reservoir.grid,
                rock=rock_with_scaled_capillary_pressure(rock=reservoir.rock, result=honoured),
                regions=reservoir.regions,
                faults=reservoir.faults,
                unit_system=reservoir.unit_system,
            )

    for field_name, field_array in (
        ("pressure", pressure_array),
        ("water_saturation", water_saturation_array),
        ("gas_saturation", gas_saturation_array),
        ("solution_gor", solution_gor_array),
        ("vaporized_oil_gas_ratio", vaporized_oil_ratio_array),
    ):
        if not all_finite(values=field_array):
            raise ValidationError(f"`{field_name}` contains NaN or infinite values.")

    if n_cells > 0 and pressure_array.min() <= 0.0:
        raise ValidationError("`pressure` must be positive in every cell.")

    if explicit_oil_saturation is not None and n_cells > 0:
        disagreement = float(
            np.max(
                np.abs(
                    1.0 - water_saturation_array - gas_saturation_array - explicit_oil_saturation
                )
            )
        )
        if disagreement > 1e-6:
            raise ValidationError(
                "`water_saturation`, `gas_saturation` and `oil_saturation` must add up to 1.0 in "
                f"every cell, but they are off by up to {disagreement:.3e}."
            )

    oil_saturation_array = np.empty(n_cells, dtype=COMPUTE_DTYPE)
    (
        lowest_water,
        highest_water,
        lowest_gas,
        highest_gas,
        largest_saturation_excess,
    ) = derive_oil_saturation(
        water_saturation=water_saturation_array,
        gas_saturation=gas_saturation_array,
        oil_saturation=oil_saturation_array,
    )
    for field_name, lowest, highest in (
        ("water_saturation", lowest_water, highest_water),
        ("gas_saturation", lowest_gas, highest_gas),
    ):
        if lowest < -1e-6 or highest > 1.0 + 1e-6:
            raise ValidationError(
                f"`{field_name}` must be between 0 and 1 in every cell; got values from "
                f"{lowest:.4g} to {highest:.4g}."
            )

    if largest_saturation_excess > 1e-6:
        raise ValidationError(
            "water_saturation + gas_saturation exceeds 1.0 in at least one "
            f"cell (max excess {largest_saturation_excess:.3e})."
        )
    if not has_oil and n_cells > 0:
        largest_shortfall = float(oil_saturation_array.max())
        if largest_shortfall > 1e-6:
            raise ValidationError(
                "A model with no oil needs water_saturation + gas_saturation to equal 1.0 in "
                f"every cell, but it is short of 1.0 by up to {largest_shortfall:.3e}."
            )
        oil_saturation_array[:] = 0.0

    pore_volumes = reservoir.compute_pore_volumes(pressure_array)
    pvt_region_index: IntCellArray = (
        reservoir.regions.pvt_region
        if reservoir.regions is not None and reservoir.regions.pvt_region is not None
        else typing.cast(IntCellArray, np.ones(n_cells, dtype=np.int32))
    )

    # A bubble/dew point equilibration returns belongs to the `Rs`/`Rv` it derived, so
    # an explicit `Rs`/`Rv` has to get its own from the PVT tables instead.
    bubble_point_from_tables = has_oil and (
        equilibrium_arrays is None or explicit["solution_gor"] is not None
    )
    dew_point_from_tables = has_oil and (
        equilibrium_arrays is None or explicit["vaporized_oil_gas_ratio"] is not None
    )
    if bubble_point_from_tables or dew_point_from_tables:
        for pvtnum, mask in iterate_regions(pvt_region_index):
            pvt_region = pvt.region(pvtnum)
            t = temperature_array[mask]  # type: ignore

            if bubble_point_from_tables:
                oil_bubble_point = pvt_region.tables.oil.bubble_point_pressure(  # type: ignore[union-attr]
                    temperature=t,
                    solution_gor=solution_gor_array[mask],  # type: ignore
                )
                if oil_bubble_point is not None:
                    oil_bubble_point_pressure_array[mask] = oil_bubble_point  # type: ignore

            if dew_point_from_tables and pvt_region.tables.gas is not None:
                gas_dew_point = pvt_region.tables.gas.dew_point_pressure(
                    temperature=t,
                    vaporized_oil_ratio=vaporized_oil_ratio_array[mask],  # type: ignore
                )
                if gas_dew_point is not None:
                    gas_dew_point_pressure_array[mask] = gas_dew_point  # type: ignore

    if check_consistency:
        warn_on_inconsistent_phase_state(
            pressure=pressure_array,
            oil_bubble_point_pressure=typing.cast(CellArray, oil_bubble_point_pressure_array),
            gas_dew_point_pressure=typing.cast(CellArray, gas_dew_point_pressure_array),
            water_saturation=water_saturation_array,
            gas_saturation=gas_saturation_array,
            oil_saturation=oil_saturation_array,
            active=get_active_cells(grid=reservoir.grid, n_cells=n_cells),
            explicit_fields=[field for field, value in explicit.items() if value is not None],
            oil_presence_saturation=oil_presence_saturation,
            gas_presence_saturation=gas_presence_saturation,
            free_phase_saturation=free_phase_saturation,
            pressure_consistency_tolerance=pressure_consistency_tolerance,
        )

    solubility_in_water_input = gas_solubility_in_water
    if solubility_in_water_input is None and deck_file is not None:
        deck_solubility = deck_file.get("RSW")
        if deck_solubility is not None:
            if deck_file.unit_system == UnitSystem.FIELD:
                # A FIELD deck gives `RSW` in Mscf/stb, like `RS`
                deck_solubility = np.asarray(deck_solubility) * c.MSCF_TO_SCF
            solubility_in_water_input = typing.cast(CellArray, deck_solubility)

    if solubility_in_water_input is not None:
        solubility_in_water_input = np.asarray(solubility_in_water_input, dtype=COMPUTE_DTYPE)
        if solubility_in_water_input.shape != (n_cells,):
            raise ValidationError(
                f"Explicit `gas_solubility_in_water` has shape {solubility_in_water_input.shape}; "
                f"expected ({n_cells},)."
            )
        if not all_finite(values=solubility_in_water_input) or (  # type: ignore[arg-type]
            n_cells > 0 and solubility_in_water_input.min() < 0.0
        ):
            raise ValidationError(
                "`gas_solubility_in_water` must be finite and non-negative in every cell."
            )

    if water_salinity is not None:
        water_salinity = np.asarray(water_salinity, dtype=COMPUTE_DTYPE)  # type: ignore
        if water_salinity.shape != (n_cells,):  # type: ignore[attr-defined]
            raise ValidationError(
                f"`water_salinity` has shape {water_salinity.shape}; expected ({n_cells},)."  # type: ignore[attr-defined]
            )

    # Water that no gas has reached holds none, which is how a CO2 storage model starts, and a
    # model that does not let gas dissolve in water has no dissolved gas to start from.
    starts_without_dissolved_gas = phases is not None and (
        phases.co2_storage or not phases.dissolved_gas_in_water
    )
    reference_phase = FluidPhase.OIL if has_oil else FluidPhase.WATER
    capillary_pressures = (
        compute_initial_capillary_pressures(
            reservoir=reservoir,
            water_saturation=water_saturation_array,
            oil_saturation=oil_saturation_array,
            gas_saturation=gas_saturation_array,
            satfunc=satfunc,
        )
        if capillary_effects_enabled
        else None
    )
    capillary_arrays = {
        "oil_water_capillary_pressure": capillary_pressures.oil_water
        if capillary_pressures is not None
        else None,
        "gas_oil_capillary_pressure": capillary_pressures.gas_oil
        if capillary_pressures is not None
        else None,
        "gas_water_capillary_pressure": capillary_pressures.gas_water
        if capillary_pressures is not None
        else None,
    }
    water_pressure_array, _, _ = compute_phase_pressures(
        pressure=pressure_array,
        reference_phase=reference_phase,
        capillary_effects_enabled=capillary_effects_enabled,
        **capillary_arrays,
    )
    if solubility_in_water_input is None and starts_without_dissolved_gas:
        gas_solubility_in_water_array = typing.cast(
            "CellArray", np.zeros(n_cells, dtype=COMPUTE_DTYPE)
        )
        water_bubble_point_pressure_array = typing.cast(
            "CellArray", np.zeros(n_cells, dtype=COMPUTE_DTYPE)
        )
    else:
        gas_solubility_in_water_array, water_bubble_point_pressure_array = (
            initialize_water_gas_state(
                pvt=pvt,
                pvt_region_index=pvt_region_index,
                pressure=water_pressure_array,
                temperature=temperature_array,
                gas_solubility_in_water=typing.cast("CellArray | None", solubility_in_water_input),
                salinity=water_salinity,
            )
        )
    if phases is not None:
        warn_on_unused_dissolution_data(
            phases=phases,
            solution_gor=solution_gor_array,
            vaporized_oil_gas_ratio=vaporized_oil_ratio_array,
            gas_solubility_in_water=gas_solubility_in_water_array,
        )

    held_vaporized_water_ratio = (
        resolve_held_vaporized_water_ratio(
            explicit=vaporized_water_gas_ratio,
            deck_file=deck_file,
            reservoir=reservoir,
            unit_system=unit_system,
        )
        if phases is not None and phases.vaporized_water
        else None
    )
    masses = compute_masses(
        pressure=pressure_array,
        temperature=temperature_array,
        oil_saturation=oil_saturation_array,
        water_saturation=water_saturation_array,
        gas_saturation=gas_saturation_array,
        solution_gor=solution_gor_array,
        vaporized_oil_gas_ratio=vaporized_oil_ratio_array,
        pore_volumes=pore_volumes,
        pvt=pvt,
        pvt_region_index=pvt_region_index,
        gas_solubility_in_water=gas_solubility_in_water_array,
        salinity=water_salinity,
        reference_phase=reference_phase,
        capillary_effects_enabled=capillary_effects_enabled,
        vaporized_water=phases is not None and phases.vaporized_water,
        held_vaporized_water_ratio=held_vaporized_water_ratio,
        unit_system=unit_system,
        **capillary_arrays,
    )

    hysteresis = (
        Hysteresis.from_saturation(
            water_saturation=water_saturation_array,
            gas_saturation=gas_saturation_array,
        )
        if hysteresis_enabled
        else None
    )
    state = ReservoirState(
        pressure=pressure_array,
        temperature=temperature_array,
        oil_saturation=oil_saturation_array,  # type: ignore[arg-type]
        water_saturation=water_saturation_array,
        gas_saturation=gas_saturation_array,
        solution_gor=solution_gor_array,
        oil_bubble_point_pressure=typing.cast("CellArray", oil_bubble_point_pressure_array),
        vaporized_oil_gas_ratio=vaporized_oil_ratio_array,
        gas_dew_point_pressure=typing.cast("CellArray", gas_dew_point_pressure_array),
        gas_solubility_in_water=gas_solubility_in_water_array,
        water_bubble_point_pressure=water_bubble_point_pressure_array,
        oil_mass=masses.oil_mass,
        water_mass=masses.water_mass,
        free_gas_mass=masses.free_gas_mass,
        dissolved_gas_mass_in_oil=masses.dissolved_gas_mass_in_oil,
        dissolved_gas_mass_in_water=masses.dissolved_gas_mass_in_water,
        vaporized_oil_mass_in_gas=masses.vaporized_oil_mass_in_gas,
        vaporized_water_gas_ratio=masses.vaporized_water_gas_ratio,
        vaporized_water_mass_in_gas=masses.vaporized_water_mass_in_gas,
        hysteresis=hysteresis,
        unit_system=unit_system,
    )
    return state, reservoir.rock


Params = typing.ParamSpec("Params")


def drop_rock_from_result(
    function: typing.Callable[Params, tuple[ReservoirState, Rock]],
) -> typing.Callable[Params, ReservoirState]:
    """Makes a function that returns the state and the rock return only the state."""

    @functools.wraps(function)
    def wrapper(*args: Params.args, **kwargs: Params.kwargs) -> ReservoirState:
        return function(*args, **kwargs)[0]

    return wrapper


initialize_reservoir_state = drop_rock_from_result(initialize_state_and_rock)
