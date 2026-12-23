"""
Compiled evaluation of one phase's PVT properties over the cells of a region, in one pass.

`PVTTable` reads a property at a time, each read a NumPy call over the region's cells with its
own temporaries, and a full evaluation makes dozens of them. For a table made of linear tables
(`LinearTable`) the same numbers come from one loop over the cells that finds the table cell once
and reads every property from it. These kernels are that loop, written so that every value is
**bitwise** what `PVTTable` gives: the tests compare them with `np.array_equal`, never with a
tolerance, and the order of every operation here follows the query it replaces.

Two shapes of phase are covered:

- A *live* phase, which holds dissolved (oil) or vaporized (gas) oil or gas: a saturation curve
  of 2-D tables over `(P, T)`, and an undersaturated branch of 3-D tables over `(P, T, Rs or Rv)`.
- A *flat* phase, which holds none (dead oil, dry gas, water of one salinity): 2-D tables only.

Anything else (cubic tables, the compressibility branch of an oil, gas dissolved in water, several
salinities) has no fused form, and `PVTTable.get_fused_tables` returns `None` for it.
"""

import typing

import numba
import numpy as np

from bores.blackoil.interpolation import LinearTable, compute_third_axis_slope, find_knot_interval
from bores.types import (
    Boolean,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)

__all__ = [
    "FlatFields",
    "FlatTables",
    "LiveFields",
    "LiveTables",
    "build_flat_tables",
    "build_live_tables",
    "evaluate_flat_phase",
    "evaluate_live_phase",
]


class LiveTables(typing.NamedTuple):
    """
    The linear tables of a live phase, flat so that numba can unpack them in a parallel kernel.

    A property's slopes follow its values, and `branch_*` is the undersaturated 3-D table.
    """

    pressures: NumberArray[OneDimension]
    """Pressure knots, shared by every table."""

    temperatures: NumberArray[OneDimension]
    """Temperature knots, shared by every table."""

    thirds: NumberArray[OneDimension]
    """`Rs` or `Rv` knots of the undersaturated tables."""

    fvf: np.ndarray
    """`1 / B` along the saturation curve."""

    fvf_slopes: np.ndarray
    """`∂(1/B)/∂P` along the saturation curve."""

    viscosity: np.ndarray
    """Viscosity along the saturation curve."""

    viscosity_slopes: np.ndarray
    """`∂μ/∂P` along the saturation curve."""

    ratio: np.ndarray
    """`Rs` or `Rv` along the saturation curve."""

    ratio_slopes: np.ndarray
    """`∂R/∂P` along the saturation curve."""

    branch_fvf: np.ndarray
    """`1 / B` of the undersaturated branch."""

    branch_fvf_slopes: np.ndarray
    """`∂(1/B)/∂P` of the undersaturated branch."""

    branch_viscosity: np.ndarray
    """Viscosity of the undersaturated branch."""

    branch_viscosity_slopes: np.ndarray
    """`∂μ/∂P` of the undersaturated branch."""

    stock_tank_oil_density: Number
    """Density of the oil at stock-tank conditions."""

    stock_tank_gas_density: Number
    """Density of the gas at stock-tank conditions."""

    stb_to_volume: Number
    """Converts a ratio in standard volumes per stock-tank barrel to a volume ratio."""


class FlatTables(typing.NamedTuple):
    """The linear tables of a phase with nothing dissolved in it, flat for the same reason."""

    pressures: NumberArray[OneDimension]
    """Pressure knots, shared by every table."""

    temperatures: NumberArray[OneDimension]
    """Temperature knots, shared by every table."""

    fvf: np.ndarray
    """`1 / B`."""

    fvf_slopes: np.ndarray
    """`∂(1/B)/∂P`."""

    viscosity: np.ndarray
    """Viscosity."""

    viscosity_slopes: np.ndarray
    """`∂μ/∂P`."""

    density: np.ndarray
    """Density."""

    density_slopes: np.ndarray
    """`∂ρ/∂P`."""

    zero_ratio: Boolean
    """
    Whether the phase has a `Rs` table that is zero everywhere, which is what a deck's dead oil
    (`PVDO`, `PVCDO`) carries. The evaluation then fills the ratio fields with it.
    """


class LiveFields(typing.NamedTuple):
    """The cache arrays a live phase writes, of the cache's own dtype and length `n_cells`."""

    fvf: NumberArray[OneDimension]
    """Formation volume factor `B`."""

    dfvf_dp: NumberArray[OneDimension]
    """`∂B/∂P`."""

    viscosity: NumberArray[OneDimension]
    """Viscosity."""

    dviscosity_dp: NumberArray[OneDimension]
    """`∂μ/∂P`."""

    density: NumberArray[OneDimension]
    """Density."""

    ddensity_dp: NumberArray[OneDimension]
    """`∂ρ/∂P`."""

    dfvf_dstate: NumberArray[OneDimension]
    """`∂B/∂R` at constant pressure, `Rs` for oil and `Rv` for gas."""

    dviscosity_dstate: NumberArray[OneDimension]
    """`∂μ/∂R` at constant pressure."""

    ddensity_dstate: NumberArray[OneDimension]
    """`∂ρ/∂R` at constant pressure."""

    ratio: NumberArray[OneDimension]
    """`Rs` or `Rv` the cell holds."""

    saturated_ratio: NumberArray[OneDimension]
    """`Rs` or `Rv` on the saturation curve at the cell's pressure."""

    dratio_dp: NumberArray[OneDimension]
    """`∂R/∂P`."""


class FlatFields(typing.NamedTuple):
    """
    The cache arrays a flat phase writes.

    A phase with no state variable (water) passes empty arrays for the three `*_dstate` fields and
    `has_state=False`, which never reads or writes them. The three ratio fields are empty unless
    the tables have `zero_ratio`.
    """

    fvf: NumberArray[OneDimension]
    """Formation volume factor `B`."""

    dfvf_dp: NumberArray[OneDimension]
    """`∂B/∂P`."""

    viscosity: NumberArray[OneDimension]
    """Viscosity."""

    dviscosity_dp: NumberArray[OneDimension]
    """`∂μ/∂P`."""

    density: NumberArray[OneDimension]
    """Density."""

    ddensity_dp: NumberArray[OneDimension]
    """`∂ρ/∂P`."""

    dfvf_dstate: NumberArray[OneDimension]
    """`∂B/∂R`, zero where undersaturated."""

    dviscosity_dstate: NumberArray[OneDimension]
    """`∂μ/∂R`, zero where undersaturated."""

    ddensity_dstate: NumberArray[OneDimension]
    """`∂ρ/∂R`, zero where undersaturated."""

    ratio: NumberArray[OneDimension]
    """`Rs` the cell holds, written only for tables with `zero_ratio`."""

    saturated_ratio: NumberArray[OneDimension]
    """`Rs` on the saturation curve, written only for tables with `zero_ratio`."""

    dratio_dp: NumberArray[OneDimension]
    """`∂Rs/∂P`, written only for tables with `zero_ratio`."""


def get_shared_knots(
    tables: typing.Sequence[LinearTable],
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension]] | None:
    """
    Returns the pressure and temperature knots the tables share, or `None` if they differ.

    :param tables: The linear tables of one phase.
    """
    first = tables[0]
    for table in tables[1:]:
        if not (
            np.array_equal(table.pressures, first.pressures)
            and np.array_equal(table.temperatures, first.temperatures)
        ):
            return None
    return first.pressures, first.temperatures


def can_fuse(table: LinearTable, *, reciprocal: Boolean, third: Boolean) -> Boolean:
    """
    Whether a linear table is one the kernels read: double precision, of the dimension asked for,
    and stored as `1 / B` exactly when the kernel inverts it.

    :param table: The table.
    :param reciprocal: Whether the kernel expects `values` to hold `1 / B`.
    :param third: Whether the table has a third axis.
    """
    return (
        table.values.dtype == np.float64
        and table.slopes.dtype == np.float64
        and table.reciprocal == reciprocal
        and (table.thirds.size > 0) == third
    )


def build_flat_tables(
    *,
    fvf: LinearTable,
    viscosity: LinearTable,
    density: LinearTable,
    zero_ratio: Boolean = False,
) -> FlatTables | None:
    """
    Gathers the tables of a flat phase for `evaluate_flat_phase`.

    :param fvf: The formation volume factor table, stored as `1 / B`.
    :param viscosity: The viscosity table.
    :param density: The density table.
    :param zero_ratio: Whether the phase has a `Rs` table that is zero everywhere.
    :returns: The tables, or `None` if the kernel cannot read them.
    """
    if not (
        can_fuse(fvf, reciprocal=True, third=False)
        and can_fuse(viscosity, reciprocal=False, third=False)
        and can_fuse(density, reciprocal=False, third=False)
    ):
        return None

    knots = get_shared_knots([fvf, viscosity, density])
    if knots is None:
        return None
    return FlatTables(
        pressures=knots[0],
        temperatures=knots[1],
        fvf=fvf.values,
        fvf_slopes=fvf.slopes,
        viscosity=viscosity.values,
        viscosity_slopes=viscosity.slopes,
        density=density.values,
        density_slopes=density.slopes,
        zero_ratio=bool(zero_ratio),
    )


def build_live_tables(
    *,
    fvf: LinearTable,
    viscosity: LinearTable,
    ratio: LinearTable,
    branch_fvf: LinearTable,
    branch_viscosity: LinearTable,
    stock_tank_oil_density: Number,
    stock_tank_gas_density: Number,
    stb_to_volume: Number,
) -> LiveTables | None:
    """
    Gathers the tables of a live phase for `evaluate_live_phase`.

    :param fvf: The saturation curve's formation volume factor table, stored as `1 / B`.
    :param viscosity: The saturation curve's viscosity table.
    :param ratio: The saturation curve's `Rs` or `Rv` table.
    :param branch_fvf: The undersaturated 3-D formation volume factor table, stored as `1 / B`.
    :param branch_viscosity: The undersaturated 3-D viscosity table.
    :param stock_tank_oil_density: Density of the oil at stock-tank conditions.
    :param stock_tank_gas_density: Density of the gas at stock-tank conditions.
    :param stb_to_volume: Converts a standard-volume ratio to a volume ratio.
    :returns: The tables, or `None` if the kernel cannot read them.
    """
    if not (
        can_fuse(fvf, reciprocal=True, third=False)
        and can_fuse(viscosity, reciprocal=False, third=False)
        and can_fuse(ratio, reciprocal=False, third=False)
        and can_fuse(branch_fvf, reciprocal=True, third=True)
        and can_fuse(branch_viscosity, reciprocal=False, third=True)
    ):
        return None

    knots = get_shared_knots([fvf, viscosity, ratio, branch_fvf, branch_viscosity])
    if knots is None or not np.array_equal(branch_fvf.thirds, branch_viscosity.thirds):
        return None
    return LiveTables(
        pressures=knots[0],
        temperatures=knots[1],
        thirds=branch_fvf.thirds,
        fvf=fvf.values,
        fvf_slopes=fvf.slopes,
        viscosity=viscosity.values,
        viscosity_slopes=viscosity.slopes,
        ratio=ratio.values,
        ratio_slopes=ratio.slopes,
        branch_fvf=branch_fvf.values,
        branch_fvf_slopes=branch_fvf.slopes,
        branch_viscosity=branch_viscosity.values,
        branch_viscosity_slopes=branch_viscosity.slopes,
        stock_tank_oil_density=float(stock_tank_oil_density),
        stock_tank_gas_density=float(stock_tank_gas_density),
        stb_to_volume=float(stb_to_volume),
    )


@numba.njit(cache=True, inline="always", error_model="numpy")
def locate_cell(
    pressures: NumberArray[OneDimension],
    temperatures: NumberArray[OneDimension],
    pressure: Number,
    temperature: Number,
) -> tuple[Integer, Integer, Number, Number, Number, Boolean]:
    """
    Finds the 2-D table cell of a point and its weights, held at the end value outside the knots.

    :returns: The pressure and temperature cell, the weight of the next temperature knot, that
        of the lower one, the weight of the next pressure knot (`NaN` for a `NaN` coordinate, so
        that every value read from it is `NaN`) and whether the pressure is inside its knots.
    """
    i = find_knot_interval(knots=pressures, x=pressure)
    j = find_knot_interval(knots=temperatures, x=temperature)
    clamped_temperature = min(max(temperature, temperatures[0]), temperatures[-1])
    toward_next_temperature = (clamped_temperature - temperatures[j]) / (
        temperatures[j + 1] - temperatures[j]
    )
    clamped_pressure = min(max(pressure, pressures[0]), pressures[-1])
    toward_next_pressure = (clamped_pressure - pressures[i]) / (pressures[i + 1] - pressures[i])
    if pressure != pressure or temperature != temperature:
        toward_next_pressure = np.nan
    inside = pressure >= pressures[0] and pressure <= pressures[-1]
    return (
        i,
        j,
        toward_next_temperature,
        1.0 - toward_next_temperature,
        toward_next_pressure,
        inside,
    )


@numba.njit(cache=True, inline="always", error_model="numpy")
def read_curve(
    values: NumberArray[TwoDimensions],
    slopes: NumberArray[TwoDimensions],
    reciprocal: Boolean,
    i: Integer,
    j: Integer,
    toward_next_temperature: Number,
    toward_this_temperature: Number,
    toward_next_pressure: Number,
    inside: Boolean,
) -> tuple[Number, Number]:
    """
    Reads a 2-D table and its slope along pressure at a located point, as `evaluate_bilinear_point` does.

    :returns: The value, and its slope along pressure (of `B` when `reciprocal`, where the table
        holds `1 / B`).
    """
    if inside:
        slope = slopes[i, j] * toward_this_temperature + slopes[i, j + 1] * toward_next_temperature
    else:
        # Zero outside the knots, and `NaN` for a `NaN` pressure, whose weight is `NaN`
        slope = 0.0 * toward_next_pressure

    value = (
        values[i, j] * toward_this_temperature + values[i, j + 1] * toward_next_temperature
    ) * (1.0 - toward_next_pressure) + (
        values[i + 1, j] * toward_this_temperature + values[i + 1, j + 1] * toward_next_temperature
    ) * toward_next_pressure
    if reciprocal:
        return 1.0 / value, -slope / (value * value)
    return value, slope


@numba.njit(cache=True, inline="always", error_model="numpy")
def read_branch(
    values: NumberArray[ThreeDimensions],
    slopes: NumberArray[ThreeDimensions],
    thirds: NumberArray[OneDimension],
    reciprocal: Boolean,
    i: Integer,
    j: Integer,
    k: Integer,
    toward_next_temperature: Number,
    toward_next_pressure: Number,
    toward_next_third: Number,
    on_knot: Boolean,
) -> tuple[Number, Number, Number]:
    """
    Reads a 3-D table, its slope along pressure and its slope along the third axis at a point,
    as `evaluate_trilinear_point` does, the end cell's function continuing outside the knots.

    :returns: The value, the slope along pressure and the slope along the third axis (of `B` when
        `reciprocal`, where the table holds `1 / B`).
    """
    toward_this_temperature = 1.0 - toward_next_temperature
    toward_this_pressure = 1.0 - toward_next_pressure
    toward_this_third = 1.0 - toward_next_third
    pressure_slope = (
        slopes[i, j, k] * toward_this_third + slopes[i, j, k + 1] * toward_next_third
    ) * toward_this_temperature + (
        slopes[i, j + 1, k] * toward_this_third + slopes[i, j + 1, k + 1] * toward_next_third
    ) * toward_next_temperature

    value = (
        (values[i, j, k] * toward_this_third + values[i, j, k + 1] * toward_next_third)
        * toward_this_temperature
        + (values[i, j + 1, k] * toward_this_third + values[i, j + 1, k + 1] * toward_next_third)
        * toward_next_temperature
    ) * toward_this_pressure + (
        (values[i + 1, j, k] * toward_this_third + values[i + 1, j, k + 1] * toward_next_third)
        * toward_this_temperature
        + (
            values[i + 1, j + 1, k] * toward_this_third
            + values[i + 1, j + 1, k + 1] * toward_next_third
        )
        * toward_next_temperature
    ) * toward_next_pressure

    if toward_next_pressure != toward_next_pressure:
        # The slope along pressure does not read the pressure, but is `NaN` for a `NaN` one
        pressure_slope = np.nan

    third_slope = compute_third_axis_slope(
        table=values,
        thirds=thirds,
        i=i,
        j=j,
        k=k,
        p1=toward_next_pressure,
        t1=toward_next_temperature,
    )
    if on_knot:
        # On a knot the two intervals disagree; take their mean, as a central difference does
        third_slope = 0.5 * (
            third_slope
            + compute_third_axis_slope(
                table=values,
                thirds=thirds,
                i=i,
                j=j,
                k=k - 1,
                p1=toward_next_pressure,
                t1=toward_next_temperature,
            )
        )
    if toward_next_third != toward_next_third:
        third_slope = np.nan
    if reciprocal:
        return (
            1.0 / value,
            -pressure_slope / (value * value),
            -third_slope / (value * value),
        )
    return value, pressure_slope, third_slope


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def evaluate_live_phase(
    cells: NumberArray[OneDimension],
    every_cell: Boolean,
    tables: LiveTables,
    pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    state: NumberArray[OneDimension],
    saturated: NumberArray[OneDimension],
    ceiling: NumberArray[OneDimension],
    has_ceiling: Boolean,
    ceiling_tolerance: Number,
    is_oil: Boolean,
    switching_only: Boolean,
    write_regime: Boolean,
    regime: NumberArray[OneDimension],
    fields: LiveFields,
) -> Integer:
    """
    Evaluates a live phase, oil or wet gas, at the cells given, writing straight into the cache.

    A saturated cell is read off the saturation curve at its pressure. An undersaturated one is
    read off its own branch at the `Rs` or `Rv` it holds, extrapolated past the curve if it holds
    more than the curve does. A saturated cell above its `ceiling` is taken as undersaturated at
    the ceiling, which is how a limit on the rise of the ratio (`DRSDT`, `DRVDT`) acts. Fields of
    a saturated cell that belong to the branch (the derivatives with respect to the ratio) are
    left as they were.

    :param cells: The cells to evaluate, ignored when `every_cell`.
    :param every_cell: Evaluate cells `0..n-1` instead of `cells`.
    :param tables: The phase's tables.
    :param pressure: Phase pressure of every cell.
    :param temperature: Temperature of every cell.
    :param state: `Rs` or `Rv` every cell holds.
    :param saturated: The regime of every cell, `True` for saturated.
    :param ceiling: The most `Rs` or `Rv` every cell may have, read if `has_ceiling`.
    :param has_ceiling: Whether `ceiling` is given.
    :param ceiling_tolerance: Relative and absolute slack of the ceiling test.
    :param is_oil: Whether the phase is the oil (its own density is the oil's, and the other's the
        gas's) or the gas.
    :param switching_only: Write only the formation volume factor and saturated ratio (and the
        regime), which is all the variable switching reads.
    :param write_regime: Whether to record the regime a ceiling leaves in `regime`.
    :param regime: Where the regime is recorded, read if `write_regime`.
    :param fields: The cache arrays written.
    :returns: How many of the cells have a pressure outside the tables' knots, where a curve holds
        its end value and a branch continues its end cell.
    """
    # Unpacked here, not read through the tuples in the loop: numba then compiles the loop to
    # plain array reads
    pressures = tables.pressures
    temperatures = tables.temperatures
    thirds = tables.thirds
    fvf = tables.fvf
    fvf_slopes = tables.fvf_slopes
    viscosity = tables.viscosity
    viscosity_slopes = tables.viscosity_slopes
    ratio = tables.ratio
    ratio_slopes = tables.ratio_slopes
    branch_fvf = tables.branch_fvf
    branch_fvf_slopes = tables.branch_fvf_slopes
    branch_viscosity = tables.branch_viscosity
    branch_viscosity_slopes = tables.branch_viscosity_slopes
    own_density = tables.stock_tank_oil_density if is_oil else tables.stock_tank_gas_density
    other_density = tables.stock_tank_gas_density if is_oil else tables.stock_tank_oil_density
    stb_to_volume = tables.stb_to_volume
    out_fvf = fields.fvf
    out_dfvf_dp = fields.dfvf_dp
    out_viscosity = fields.viscosity
    out_dviscosity_dp = fields.dviscosity_dp
    out_density = fields.density
    out_ddensity_dp = fields.ddensity_dp
    out_dfvf_dstate = fields.dfvf_dstate
    out_dviscosity_dstate = fields.dviscosity_dstate
    out_ddensity_dstate = fields.ddensity_dstate
    out_ratio = fields.ratio
    out_saturated_ratio = fields.saturated_ratio
    out_dratio_dp = fields.dratio_dp

    count = pressure.shape[0] if every_cell else cells.shape[0]
    outside = 0
    for position in numba.prange(count):
        # Both sides cast: a mix of the loop's unsigned index and a signed one is a float
        cell = np.int64(position) if every_cell else np.int64(cells[position])
        p = pressure[cell]
        t = temperature[cell]
        held = state[cell]
        if p < pressures[0] or p > pressures[-1]:
            outside += 1
        is_saturated = saturated[cell]

        i, j, toward_next_t, toward_this_t, toward_next_p, inside = locate_cell(
            pressures, temperatures, p, t
        )
        saturated_ratio, saturated_ratio_dp = read_curve(
            values=ratio,
            slopes=ratio_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        out_saturated_ratio[cell] = saturated_ratio
        if (
            has_ceiling
            and is_saturated
            and saturated_ratio > ceiling[cell] * (1.0 + ceiling_tolerance) + ceiling_tolerance
        ):
            is_saturated = False
            held = ceiling[cell]
        if write_regime:
            regime[cell] = is_saturated

        if is_saturated:
            b, db_dp = read_curve(
                values=fvf,
                slopes=fvf_slopes,
                reciprocal=True,
                i=i,
                j=j,
                toward_next_temperature=toward_next_t,
                toward_this_temperature=toward_this_t,
                toward_next_pressure=toward_next_p,
                inside=inside,
            )
            out_fvf[cell] = b
            if switching_only:
                continue
            mu, dmu_dp = read_curve(
                values=viscosity,
                slopes=viscosity_slopes,
                reciprocal=False,
                i=i,
                j=j,
                toward_next_temperature=toward_next_t,
                toward_this_temperature=toward_this_t,
                toward_next_pressure=toward_next_p,
                inside=inside,
            )
            # Rebuilt from the `Rs` or `Rv` and `B` read here, as the undersaturated branch is, not
            # read off a density table, which interpolates `ρ` where `1 / B` is interpolated
            if is_oil:
                rho = (own_density + saturated_ratio * other_density / stb_to_volume) / b
                other_per_volume = other_density / stb_to_volume
            else:
                rho = (own_density + saturated_ratio * other_density * stb_to_volume) / b
                other_per_volume = other_density * stb_to_volume
            out_dfvf_dp[cell] = db_dp
            out_viscosity[cell] = mu
            out_dviscosity_dp[cell] = dmu_dp
            out_density[cell] = rho
            out_ddensity_dp[cell] = (other_per_volume * saturated_ratio_dp - rho * db_dp) / b
            out_ratio[cell] = saturated_ratio
            out_dratio_dp[cell] = saturated_ratio_dp
            continue

        # The branch is read at the cell's own coordinates, with no clamping of its weights
        k = find_knot_interval(knots=thirds, x=held)
        toward_next_third = (held - thirds[k]) / (thirds[k + 1] - thirds[k])
        toward_next_t = (t - temperatures[j]) / (temperatures[j + 1] - temperatures[j])
        toward_next_p = (p - pressures[i]) / (pressures[i + 1] - pressures[i])
        on_knot = k > 0 and held == thirds[k]
        b, db_dp, db_dstate = read_branch(
            values=branch_fvf,
            slopes=branch_fvf_slopes,
            thirds=thirds,
            reciprocal=True,
            i=i,
            j=j,
            k=k,
            toward_next_temperature=toward_next_t,
            toward_next_pressure=toward_next_p,
            toward_next_third=toward_next_third,
            on_knot=on_knot,
        )
        out_fvf[cell] = b
        if switching_only:
            continue
        mu, dmu_dp, dmu_dstate = read_branch(
            values=branch_viscosity,
            slopes=branch_viscosity_slopes,
            thirds=thirds,
            reciprocal=False,
            i=i,
            j=j,
            k=k,
            toward_next_temperature=toward_next_t,
            toward_next_pressure=toward_next_p,
            toward_next_third=toward_next_third,
            on_knot=on_knot,
        )
        # The density is rebuilt from the stock-tank densities, which the saturation curve's
        # table cannot give off the curve
        if is_oil:
            other_per_volume = other_density / stb_to_volume
            rho = (own_density + held * other_density / stb_to_volume) / b
        else:
            other_per_volume = other_density * stb_to_volume
            rho = (own_density + held * other_density * stb_to_volume) / b

        out_dfvf_dp[cell] = db_dp
        out_viscosity[cell] = mu
        out_dviscosity_dp[cell] = dmu_dp
        out_density[cell] = rho
        out_ddensity_dp[cell] = -rho * db_dp / b
        out_dfvf_dstate[cell] = db_dstate
        out_dviscosity_dstate[cell] = dmu_dstate
        out_ddensity_dstate[cell] = (other_per_volume - rho * db_dstate) / b
        out_ratio[cell] = held
        out_dratio_dp[cell] = 0.0
    return outside


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def evaluate_flat_phase(
    cells: NumberArray[OneDimension],
    every_cell: Boolean,
    tables: FlatTables,
    pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    state: NumberArray[OneDimension],
    saturated: NumberArray[OneDimension],
    has_state: Boolean,
    switching_only: Boolean,
    fields: FlatFields,
) -> Integer:
    """
    Evaluates a phase with nothing dissolved in it at the cells given, writing into the cache.

    :param cells: The cells to evaluate, ignored when `every_cell`.
    :param every_cell: Evaluate cells `0..n-1` instead of `cells`.
    :param tables: The phase's tables.
    :param pressure: Phase pressure of every cell.
    :param temperature: Temperature of every cell.
    :param state: `Rs` or `Rv` every cell holds, read if `has_state` or the tables have
        `zero_ratio`.
    :param saturated: The regime of every cell, read if `has_state` or the tables have
        `zero_ratio`.
    :param has_state: Whether the phase has a state variable whose derivatives are filled, as zeros
        for an undersaturated cell (nothing depends on it, `NaN` where the state is) and left `NaN`
        for a saturated one.
    :param switching_only: Write only the formation volume factor.
    :param fields: The cache arrays written.
    :returns: How many of the cells have a pressure outside the tables' knots.
    """
    pressures = tables.pressures
    temperatures = tables.temperatures
    fvf = tables.fvf
    fvf_slopes = tables.fvf_slopes
    viscosity = tables.viscosity
    viscosity_slopes = tables.viscosity_slopes
    density = tables.density
    density_slopes = tables.density_slopes
    out_fvf = fields.fvf
    out_dfvf_dp = fields.dfvf_dp
    out_viscosity = fields.viscosity
    out_dviscosity_dp = fields.dviscosity_dp
    out_density = fields.density
    out_ddensity_dp = fields.ddensity_dp
    out_dfvf_dstate = fields.dfvf_dstate
    out_dviscosity_dstate = fields.dviscosity_dstate
    out_ddensity_dstate = fields.ddensity_dstate
    out_ratio = fields.ratio
    out_saturated_ratio = fields.saturated_ratio
    out_dratio_dp = fields.dratio_dp
    zero_ratio = tables.zero_ratio

    count = pressure.shape[0] if every_cell else cells.shape[0]
    outside = 0
    for position in numba.prange(count):
        cell = np.int64(position) if every_cell else np.int64(cells[position])
        if pressure[cell] < pressures[0] or pressure[cell] > pressures[-1]:
            outside += 1
        i, j, toward_next_t, toward_this_t, toward_next_p, inside = locate_cell(
            pressures, temperatures, pressure[cell], temperature[cell]
        )
        # A zero table reads zero, and `NaN` for a `NaN` coordinate, which weighs the read
        no_ratio = 0.0 * toward_next_p
        if zero_ratio:
            out_saturated_ratio[cell] = no_ratio

        b, db_dp = read_curve(
            values=fvf,
            slopes=fvf_slopes,
            reciprocal=True,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        out_fvf[cell] = b
        if switching_only:
            continue
        mu, dmu_dp = read_curve(
            values=viscosity,
            slopes=viscosity_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        rho, drho_dp = read_curve(
            values=density,
            slopes=density_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        out_dfvf_dp[cell] = db_dp
        out_viscosity[cell] = mu
        out_dviscosity_dp[cell] = dmu_dp
        out_density[cell] = rho
        out_ddensity_dp[cell] = drho_dp
        if zero_ratio:
            out_ratio[cell] = no_ratio if saturated[cell] else state[cell]
            out_dratio_dp[cell] = no_ratio
        if has_state and not saturated[cell]:
            # Differences, so that a `NaN` value or state gives `NaN`, as the table query does
            unread = 0.0 * state[cell]
            out_dfvf_dstate[cell] = b - b + unread
            out_dviscosity_dstate[cell] = mu - mu + unread
            out_ddensity_dstate[cell] = rho - rho + unread
    return outside
