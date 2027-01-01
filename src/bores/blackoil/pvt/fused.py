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

A third shape is a *gas-water pair*: a dry gas that dissolves in a water of one salinity, which the
water then holds (CO2/brine). Each phase's values depend on the other's table, so one kernel
evaluates both.

Anything else (cubic tables, the compressibility branch of an oil, a wet gas that dissolves in water,
several salinities) has no fused form, and `PVTTable.get_fused_tables` returns `None` for it.

References:


No source: this module computes the same values as `PVTTable` faster. Each value is written to be
bitwise equal to the query it replaces.
"""

import typing

import numba
import numpy as np

from bores.blackoil.interpolation import (
    NOT_ANCHORED,
    LinearTable,
    compute_third_axis_slope,
    evaluate_anchored_point,
    find_knot_interval,
)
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
    "GasWaterFields",
    "GasWaterTables",
    "LiveFields",
    "LiveTables",
    "build_flat_tables",
    "build_gas_water_tables",
    "build_live_tables",
    "evaluate_flat_phase",
    "evaluate_gas_water",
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

    branch_anchors: np.ndarray
    """The saturated end of each branch, as `LinearTable.anchors`."""

    branch_anchored_along: Integer
    """Which axis the branches run along, as `LinearTable.anchored_along`."""

    stock_tank_oil_density: Number
    """Density of the oil at stock-tank conditions."""

    stock_tank_gas_density: Number
    """Density of the gas at stock-tank conditions."""

    stb_to_volume: Number
    """Converts a ratio in standard volumes per stock-tank barrel to a volume ratio."""

    viscosity_quotient: Boolean
    """
    Whether `viscosity` and `branch_viscosity` hold `1 / (B·μ)`, read as `μ = (1 / B) / value`
    (`quotient_viscosity`), instead of `μ`.
    """

    branch_pressures: NumberArray[OneDimension]
    """Pressure knots of the undersaturated tables, which are not continued by added rows."""

    lowest_pressure: Number
    """The lowest pressure of the deck's table. The knots can reach further (`extend_pressure_rows`)."""

    highest_pressure: Number
    """The highest pressure of the deck's table."""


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

    viscosity_quotient: Boolean
    """Whether `viscosity` holds `1 / (B·μ)`, read as `μ = (1 / B) / value`."""

    zero_ratio: Boolean
    """
    Whether the phase has a `Rs` table that is zero everywhere, which is what a deck's dead oil
    (`PVDO`, `PVCDO`) carries. The evaluation then fills the ratio fields with it.
    """

    lowest_pressure: Number
    """The lowest pressure of the deck's table. The knots can reach further (`extend_pressure_rows`)."""

    highest_pressure: Number
    """The highest pressure of the deck's table."""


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


class GasWaterTables(typing.NamedTuple):
    """
    The linear tables of a dry gas and the water of one salinity that holds it, flat for numba.

    Every table shares the pressure and temperature knots. A `*_slopes` array holds `∂/∂P` of the
    values before it.
    """

    pressures: NumberArray[OneDimension]
    """Pressure knots, shared by every table."""

    temperatures: NumberArray[OneDimension]
    """Temperature knots, shared by every table."""

    water_fvf: np.ndarray
    """`1 / Bw` of the water with no gas in it."""

    water_fvf_slopes: np.ndarray
    """`∂(1/Bw)/∂P`."""

    water_viscosity: np.ndarray
    """Water viscosity."""

    water_viscosity_slopes: np.ndarray
    """`∂μw/∂P`."""

    dissolved_volume: np.ndarray
    """`DV`, the volume the dissolved gas adds to the water, per unit of `Rsw / f`."""

    dissolved_volume_slopes: np.ndarray
    """`∂DV/∂P`."""

    solubility: np.ndarray
    """`Rsw`, the most gas the water holds, at the table's salinity."""

    solubility_slopes: np.ndarray
    """`∂Rsw/∂P`."""

    gas_fvf: np.ndarray
    """`1 / Bg`."""

    gas_fvf_slopes: np.ndarray
    """`∂(1/Bg)/∂P`."""

    gas_viscosity: np.ndarray
    """Gas viscosity."""

    gas_viscosity_slopes: np.ndarray
    """`∂μg/∂P`."""

    gas_density: np.ndarray
    """Gas density."""

    gas_density_slopes: np.ndarray
    """`∂ρg/∂P`."""

    vaporized_water: np.ndarray
    """`Rvw`, the water the gas carries as vapor. Empty when the gas table has none."""

    vaporized_water_slopes: np.ndarray
    """`∂Rvw/∂P`. Empty when the gas table has none."""

    has_vaporized_water: Boolean
    """Whether the gas table has `Rvw`, which is then written."""

    gas_viscosity_quotient: Boolean
    """Whether `gas_viscosity` holds `1 / (Bg·μg)`, read as `μg = (1 / Bg) / value`."""

    stock_tank_water_density: Number
    """Density of the water at stock-tank conditions."""

    stock_tank_gas_density: Number
    """Density of the gas at stock-tank conditions."""

    stb_to_volume: Number
    """Converts a ratio in standard volumes per stock-tank barrel to a volume ratio."""

    lowest_pressure: Number
    """The lowest pressure of the deck's table. The knots can reach further (`extend_pressure_rows`)."""

    highest_pressure: Number
    """The highest pressure of the deck's table."""


class GasWaterFields(typing.NamedTuple):
    """The cache arrays a gas-water pair writes, of the cache's own dtype and length `n_cells`."""

    water_fvf: NumberArray[OneDimension]
    """Water formation volume factor `Bw`, with the dissolved gas."""

    water_dfvf_dp: NumberArray[OneDimension]
    """`∂Bw/∂P`, along the solubility curve for a saturated cell."""

    water_viscosity: NumberArray[OneDimension]
    """Water viscosity."""

    water_dviscosity_dp: NumberArray[OneDimension]
    """`∂μw/∂P`."""

    water_density: NumberArray[OneDimension]
    """Water density, with the dissolved gas."""

    water_ddensity_dp: NumberArray[OneDimension]
    """`∂ρw/∂P`, along the solubility curve for a saturated cell."""

    water_dfvf_dsolubility: NumberArray[OneDimension]
    """`∂Bw/∂Rsw` at constant pressure, `NaN` for a saturated cell."""

    water_ddensity_dsolubility: NumberArray[OneDimension]
    """`∂ρw/∂Rsw` at constant pressure, `NaN` for a saturated cell."""

    solubility: NumberArray[OneDimension]
    """`Rsw` on the solubility curve at the cell's water pressure."""

    dsolubility_dp: NumberArray[OneDimension]
    """`∂Rsw/∂P`."""

    gas_fvf: NumberArray[OneDimension]
    """Gas formation volume factor `Bg`."""

    gas_dfvf_dp: NumberArray[OneDimension]
    """`∂Bg/∂P`."""

    gas_viscosity: NumberArray[OneDimension]
    """Gas viscosity."""

    gas_dviscosity_dp: NumberArray[OneDimension]
    """`∂μg/∂P`."""

    gas_density: NumberArray[OneDimension]
    """Gas density."""

    gas_ddensity_dp: NumberArray[OneDimension]
    """`∂ρg/∂P`."""

    vaporized_water: NumberArray[OneDimension]
    """`Rvw` at the cell's gas pressure, written when the tables have it."""

    dvaporized_water_dp: NumberArray[OneDimension]
    """`∂Rvw/∂P`, written when the tables have `Rvw`."""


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


def can_fuse(
    table: LinearTable, *, reciprocal: Boolean, third: Boolean, quotient: Boolean = False
) -> Boolean:
    """
    Whether a linear table is one the kernels read: double precision, of the dimension asked for,
    and stored as `1 / B` exactly when the kernel inverts it.

    :param table: The table.
    :param reciprocal: Whether the kernel expects `values` to hold `1 / B`.
    :param third: Whether the table has a third axis.
    :param quotient: Whether the table holds `1 / (B·μ)`, the kernel reading `μ` from it.
    """
    return (
        table.values.dtype == np.float64
        and table.slopes.dtype == np.float64
        and table.reciprocal == reciprocal
        and table.quotient == quotient
        and (table.thirds.size > 0) == third
    )


def build_flat_tables(
    *,
    fvf: LinearTable,
    viscosity: LinearTable,
    density: LinearTable,
    pressure_range: tuple[Number, Number],
    zero_ratio: Boolean = False,
) -> FlatTables | None:
    """
    Gathers the tables of a flat phase for `evaluate_flat_phase`.

    :param fvf: The formation volume factor table, stored as `1 / B`.
    :param viscosity: The viscosity table.
    :param density: The density table.
    :param pressure_range: The lowest and highest pressure of the deck's table.
    :param zero_ratio: Whether the phase has a `Rs` table that is zero everywhere.
    :returns: The tables, or `None` if the kernel cannot read them.
    """
    if not (
        can_fuse(fvf, reciprocal=True, third=False)
        and can_fuse(viscosity, reciprocal=False, third=False, quotient=viscosity.quotient)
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
        viscosity_quotient=bool(viscosity.quotient),
        zero_ratio=bool(zero_ratio),
        lowest_pressure=float(pressure_range[0]),
        highest_pressure=float(pressure_range[1]),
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
    pressure_range: tuple[Number, Number],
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
    :param pressure_range: The lowest and highest pressure of the deck's table.
    :returns: The tables, or `None` if the kernel cannot read them.
    """
    if not (
        can_fuse(fvf, reciprocal=True, third=False)
        and can_fuse(viscosity, reciprocal=False, third=False, quotient=viscosity.quotient)
        and can_fuse(ratio, reciprocal=False, third=False)
        and can_fuse(branch_fvf, reciprocal=True, third=True)
        and can_fuse(branch_viscosity, reciprocal=False, third=True, quotient=viscosity.quotient)
    ):
        return None

    knots = get_shared_knots([fvf, viscosity, ratio])
    branch_knots = get_shared_knots([branch_fvf, branch_viscosity])
    if (
        knots is None
        or branch_knots is None
        or not np.array_equal(knots[1], branch_knots[1])
        or not np.array_equal(branch_fvf.thirds, branch_viscosity.thirds)
        or branch_fvf.anchored_along != branch_viscosity.anchored_along
        or not np.array_equal(branch_fvf.anchors, branch_viscosity.anchors)
    ):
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
        branch_anchors=branch_fvf.anchors,
        branch_anchored_along=branch_fvf.anchored_along,
        stock_tank_oil_density=float(stock_tank_oil_density),
        stock_tank_gas_density=float(stock_tank_gas_density),
        stb_to_volume=float(stb_to_volume),
        viscosity_quotient=bool(viscosity.quotient),
        branch_pressures=branch_knots[0],
        lowest_pressure=float(pressure_range[0]),
        highest_pressure=float(pressure_range[1]),
    )


def build_gas_water_tables(
    *,
    water_fvf: LinearTable,
    water_viscosity: LinearTable,
    dissolved_volume: LinearTable,
    solubility: LinearTable,
    gas_fvf: LinearTable,
    gas_viscosity: LinearTable,
    gas_density: LinearTable,
    vaporized_water: LinearTable | None,
    stock_tank_water_density: Number,
    stock_tank_gas_density: Number,
    stb_to_volume: Number,
    pressure_range: tuple[Number, Number],
) -> GasWaterTables | None:
    """
    Gathers the tables of a dry gas and the water that holds it for `evaluate_gas_water`.

    :param water_fvf: The water's gas-free `Bw` table, stored as `1 / B`.
    :param water_viscosity: The water's viscosity table.
    :param dissolved_volume: The water's dissolved-gas volume table.
    :param solubility: The gas's `Rsw` table at the water's salinity.
    :param gas_fvf: The gas's `Bg` table, stored as `1 / B`.
    :param gas_viscosity: The gas's viscosity table.
    :param gas_density: The gas's density table.
    :param vaporized_water: The gas's `Rvw` table, or `None` if it has none.
    :param stock_tank_water_density: Density of the water at stock-tank conditions.
    :param stock_tank_gas_density: Density of the gas at stock-tank conditions.
    :param stb_to_volume: Converts a standard-volume ratio to a volume ratio.
    :param pressure_range: The lowest and highest pressure of the deck's gas table.
    :returns: The tables, or `None` if the kernel cannot read them.
    """
    reciprocals = (water_fvf, gas_fvf)
    plain = [water_viscosity, dissolved_volume, solubility, gas_density]
    if vaporized_water is not None:
        plain.append(vaporized_water)

    if not (
        all(can_fuse(table, reciprocal=True, third=False) for table in reciprocals)
        and all(can_fuse(table, reciprocal=False, third=False) for table in plain)
        and can_fuse(gas_viscosity, reciprocal=False, third=False, quotient=gas_viscosity.quotient)
    ):
        return None

    knots = get_shared_knots([*reciprocals, *plain, gas_viscosity])
    if knots is None:
        return None
    # Two-dimensional like the tables, so the kernel types the read it skips
    nothing = np.empty((0, 0), dtype=np.float64)
    return GasWaterTables(
        pressures=knots[0],
        temperatures=knots[1],
        water_fvf=water_fvf.values,
        water_fvf_slopes=water_fvf.slopes,
        water_viscosity=water_viscosity.values,
        water_viscosity_slopes=water_viscosity.slopes,
        dissolved_volume=dissolved_volume.values,
        dissolved_volume_slopes=dissolved_volume.slopes,
        solubility=solubility.values,
        solubility_slopes=solubility.slopes,
        gas_fvf=gas_fvf.values,
        gas_fvf_slopes=gas_fvf.slopes,
        gas_viscosity=gas_viscosity.values,
        gas_viscosity_slopes=gas_viscosity.slopes,
        gas_density=gas_density.values,
        gas_density_slopes=gas_density.slopes,
        vaporized_water=nothing if vaporized_water is None else vaporized_water.values,
        vaporized_water_slopes=nothing if vaporized_water is None else vaporized_water.slopes,
        has_vaporized_water=vaporized_water is not None,
        stock_tank_water_density=float(stock_tank_water_density),
        stock_tank_gas_density=float(stock_tank_gas_density),
        stb_to_volume=float(stb_to_volume),
        gas_viscosity_quotient=bool(gas_viscosity.quotient),
        lowest_pressure=float(pressure_range[0]),
        highest_pressure=float(pressure_range[1]),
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
    pressures: NumberArray[OneDimension],
    thirds: NumberArray[OneDimension],
    anchors: NumberArray[TwoDimensions],
    anchored_along: Integer,
    pressure: Number,
    third: Number,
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

    :returns: The value, the slope along pressure and the slope along the third axis, of what the
        table holds.
    """
    if anchored_along != NOT_ANCHORED:
        return evaluate_anchored_point(
            pressures=pressures,
            thirds=thirds,
            table=values,
            slopes=slopes,
            anchors=anchors,
            anchored_along=anchored_along,
            pressure=pressure,
            third=third,
            j=j,
            t1=toward_next_temperature,
        )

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
    return value, pressure_slope, third_slope


@numba.njit(cache=True, inline="always", error_model="numpy")
def quotient_viscosity(
    inverse_fvf: Number,
    inverse_fvf_slope: Number,
    inverse_fvf_other_slope: Number,
    inverse_viscosity: Number,
    inverse_viscosity_slope: Number,
    inverse_viscosity_other_slope: Number,
) -> tuple[Number, Number, Number]:
    """
    Gives the viscosity `μ = (1 / B) / (1 / (B·μ))` and its slopes from the two tables read.

    The slope of a quotient `g / h` is `(g' - μ·h') / h`, along pressure and along the third axis.

    :param inverse_fvf: `1 / B`, read from the formation volume factor table.
    :param inverse_fvf_slope: `∂(1 / B)/∂P`.
    :param inverse_fvf_other_slope: `∂(1 / B)` along the third axis (zero for a 2-D table).
    :param inverse_viscosity: `1 / (B·μ)`, read from the viscosity table.
    :param inverse_viscosity_slope: `∂(1 / (B·μ))/∂P`.
    :param inverse_viscosity_other_slope: `∂(1 / (B·μ))` along the third axis.
    :returns: `μ`, `∂μ/∂P` and the slope of `μ` along the third axis.
    """
    mu = inverse_fvf / inverse_viscosity
    return (
        mu,
        (inverse_fvf_slope - mu * inverse_viscosity_slope) / inverse_viscosity,
        (inverse_fvf_other_slope - mu * inverse_viscosity_other_slope) / inverse_viscosity,
    )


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
    :returns: How many of the cells have a pressure outside the deck's table, where a curve is
        continued or holds its end value and a branch continues its end cell.
    """
    # Unpacked here, not read through the tuples in the loop: numba then compiles the loop to
    # plain array reads
    pressures = tables.pressures
    branch_pressures = tables.branch_pressures
    lowest_pressure = tables.lowest_pressure
    highest_pressure = tables.highest_pressure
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
    branch_anchors = tables.branch_anchors
    branch_anchored_along = tables.branch_anchored_along
    own_density = tables.stock_tank_oil_density if is_oil else tables.stock_tank_gas_density
    other_density = tables.stock_tank_gas_density if is_oil else tables.stock_tank_oil_density
    stb_to_volume = tables.stb_to_volume
    viscosity_quotient = tables.viscosity_quotient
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
        if p < lowest_pressure or p > highest_pressure:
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
            if viscosity_quotient:
                inverse_b, inverse_b_dp = read_curve(
                    values=fvf,
                    slopes=fvf_slopes,
                    reciprocal=False,
                    i=i,
                    j=j,
                    toward_next_temperature=toward_next_t,
                    toward_this_temperature=toward_this_t,
                    toward_next_pressure=toward_next_p,
                    inside=inside,
                )
                mu, dmu_dp, _ = quotient_viscosity(inverse_b, inverse_b_dp, 0.0, mu, dmu_dp, 0.0)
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
        ib = find_knot_interval(knots=branch_pressures, x=p)
        toward_next_p = (p - branch_pressures[ib]) / (
            branch_pressures[ib + 1] - branch_pressures[ib]
        )
        on_knot = k > 0 and held == thirds[k]
        inverse_b, inverse_b_dp, inverse_b_dstate = read_branch(
            values=branch_fvf,
            slopes=branch_fvf_slopes,
            pressures=branch_pressures,
            thirds=thirds,
            anchors=branch_anchors,
            anchored_along=branch_anchored_along,
            pressure=p,
            third=held,
            i=ib,
            j=j,
            k=k,
            toward_next_temperature=toward_next_t,
            toward_next_pressure=toward_next_p,
            toward_next_third=toward_next_third,
            on_knot=on_knot,
        )
        b = 1.0 / inverse_b
        db_dp = -inverse_b_dp / (inverse_b * inverse_b)
        db_dstate = -inverse_b_dstate / (inverse_b * inverse_b)
        out_fvf[cell] = b
        if switching_only:
            continue

        mu, dmu_dp, dmu_dstate = read_branch(
            values=branch_viscosity,
            slopes=branch_viscosity_slopes,
            pressures=branch_pressures,
            thirds=thirds,
            anchors=branch_anchors,
            anchored_along=branch_anchored_along,
            pressure=p,
            third=held,
            i=ib,
            j=j,
            k=k,
            toward_next_temperature=toward_next_t,
            toward_next_pressure=toward_next_p,
            toward_next_third=toward_next_third,
            on_knot=on_knot,
        )
        if viscosity_quotient:
            mu, dmu_dp, dmu_dstate = quotient_viscosity(
                inverse_b, inverse_b_dp, inverse_b_dstate, mu, dmu_dp, dmu_dstate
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
    :returns: How many of the cells have a pressure outside the deck's table.
    """
    pressures = tables.pressures
    lowest_pressure = tables.lowest_pressure
    highest_pressure = tables.highest_pressure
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
    viscosity_quotient = tables.viscosity_quotient

    count = pressure.shape[0] if every_cell else cells.shape[0]
    outside = 0
    for position in numba.prange(count):
        cell = np.int64(position) if every_cell else np.int64(cells[position])
        if pressure[cell] < lowest_pressure or pressure[cell] > highest_pressure:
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
        if viscosity_quotient:
            inverse_b, inverse_b_dp = read_curve(
                values=fvf,
                slopes=fvf_slopes,
                reciprocal=False,
                i=i,
                j=j,
                toward_next_temperature=toward_next_t,
                toward_this_temperature=toward_this_t,
                toward_next_pressure=toward_next_p,
                inside=inside,
            )
            mu, dmu_dp, _ = quotient_viscosity(inverse_b, inverse_b_dp, 0.0, mu, dmu_dp, 0.0)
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


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def evaluate_gas_water(
    cells: NumberArray[OneDimension],
    every_cell: Boolean,
    tables: GasWaterTables,
    water_pressure: NumberArray[OneDimension],
    gas_pressure: NumberArray[OneDimension],
    temperature: NumberArray[OneDimension],
    held: NumberArray[OneDimension],
    water_saturated: NumberArray[OneDimension],
    switching_only: Boolean,
    fields: GasWaterFields,
) -> Integer:
    """
    Evaluates a dry gas and the water that holds it over a region's cells, in one parallel pass.

    The water holds `Rsw` of gas, which swells it: `Bw = Bw,gf + Rsw·DV / f` and
    `ρw = (ρw,SC + Rsw·ρg,SC / f) / Bw`. A saturated cell holds the most the gas table says it can
    at its water pressure, and moves along that curve: its pressure derivatives add the change of
    `Rsw` with pressure, and it has no derivative with respect to `Rsw`, which is `NaN`. An
    undersaturated cell holds the `Rsw` it is given.

    :param cells: The region's cells, unread when `every_cell`.
    :param every_cell: Whether the region holds every cell.
    :param tables: The linear tables of the gas and the water.
    :param water_pressure: Water pressure of every cell.
    :param gas_pressure: Gas pressure of every cell.
    :param temperature: Temperature of every cell.
    :param held: The `Rsw` of every cell, read where it is undersaturated.
    :param water_saturated: Whether each cell's water is saturated with gas, as `0` and `1`.
    :param switching_only: Write only the formation volume factors, the solubility and the
        vaporized water ratio.
    :param fields: The cache arrays written.
    :returns: How many pressures, water and gas, lie outside the tables' knots.
    """
    pressures = tables.pressures
    lowest_pressure = tables.lowest_pressure
    highest_pressure = tables.highest_pressure
    temperatures = tables.temperatures
    water_fvf = tables.water_fvf
    water_fvf_slopes = tables.water_fvf_slopes
    water_viscosity = tables.water_viscosity
    water_viscosity_slopes = tables.water_viscosity_slopes
    dissolved_volume = tables.dissolved_volume
    dissolved_volume_slopes = tables.dissolved_volume_slopes
    solubility = tables.solubility
    solubility_slopes = tables.solubility_slopes
    gas_fvf = tables.gas_fvf
    gas_fvf_slopes = tables.gas_fvf_slopes
    gas_viscosity = tables.gas_viscosity
    gas_viscosity_slopes = tables.gas_viscosity_slopes
    gas_density = tables.gas_density
    gas_density_slopes = tables.gas_density_slopes
    vaporized_water = tables.vaporized_water
    vaporized_water_slopes = tables.vaporized_water_slopes
    has_vaporized_water = tables.has_vaporized_water
    gas_viscosity_quotient = tables.gas_viscosity_quotient
    water_density_at_stock_tank = tables.stock_tank_water_density
    gas_density_at_stock_tank = tables.stock_tank_gas_density
    factor = tables.stb_to_volume
    out_water_fvf = fields.water_fvf
    out_water_dfvf_dp = fields.water_dfvf_dp
    out_water_viscosity = fields.water_viscosity
    out_water_dviscosity_dp = fields.water_dviscosity_dp
    out_water_density = fields.water_density
    out_water_ddensity_dp = fields.water_ddensity_dp
    out_water_dfvf_dsolubility = fields.water_dfvf_dsolubility
    out_water_ddensity_dsolubility = fields.water_ddensity_dsolubility
    out_solubility = fields.solubility
    out_dsolubility_dp = fields.dsolubility_dp
    out_gas_fvf = fields.gas_fvf
    out_gas_dfvf_dp = fields.gas_dfvf_dp
    out_gas_viscosity = fields.gas_viscosity
    out_gas_dviscosity_dp = fields.gas_dviscosity_dp
    out_gas_density = fields.gas_density
    out_gas_ddensity_dp = fields.gas_ddensity_dp
    out_vaporized_water = fields.vaporized_water
    out_dvaporized_water_dp = fields.dvaporized_water_dp

    count = water_pressure.shape[0] if every_cell else cells.shape[0]
    outside = 0
    for position in numba.prange(count):
        cell = np.int64(position) if every_cell else np.int64(cells[position])
        if water_pressure[cell] < lowest_pressure or water_pressure[cell] > highest_pressure:
            outside += 1
        if gas_pressure[cell] < lowest_pressure or gas_pressure[cell] > highest_pressure:
            outside += 1

        # The water, at its own pressure
        i, j, toward_next_t, toward_this_t, toward_next_p, inside = locate_cell(
            pressures, temperatures, water_pressure[cell], temperature[cell]
        )
        gas_free_b, gas_free_db_dp = read_curve(
            values=water_fvf,
            slopes=water_fvf_slopes,
            reciprocal=True,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        volume, volume_dp = read_curve(
            values=dissolved_volume,
            slopes=dissolved_volume_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        limit, limit_dp = read_curve(
            values=solubility,
            slopes=solubility_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        water_mu, water_dmu_dp = read_curve(
            values=water_viscosity,
            slopes=water_viscosity_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        saturated = water_saturated[cell] != 0.0
        dissolved = limit if saturated else held[cell]
        out_solubility[cell] = limit
        b = gas_free_b + dissolved * volume / factor
        out_water_fvf[cell] = b

        # The gas, at its own pressure
        i, j, toward_next_t, toward_this_t, toward_next_p, inside = locate_cell(
            pressures, temperatures, gas_pressure[cell], temperature[cell]
        )
        gas_b, gas_db_dp = read_curve(
            values=gas_fvf,
            slopes=gas_fvf_slopes,
            reciprocal=True,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        gas_mu, gas_dmu_dp = read_curve(
            values=gas_viscosity,
            slopes=gas_viscosity_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        if gas_viscosity_quotient:
            inverse_gas_b, inverse_gas_b_dp = read_curve(
                values=gas_fvf,
                slopes=gas_fvf_slopes,
                reciprocal=False,
                i=i,
                j=j,
                toward_next_temperature=toward_next_t,
                toward_this_temperature=toward_this_t,
                toward_next_pressure=toward_next_p,
                inside=inside,
            )
            gas_mu, gas_dmu_dp, _ = quotient_viscosity(
                inverse_gas_b, inverse_gas_b_dp, 0.0, gas_mu, gas_dmu_dp, 0.0
            )

        gas_rho, gas_drho_dp = read_curve(
            values=gas_density,
            slopes=gas_density_slopes,
            reciprocal=False,
            i=i,
            j=j,
            toward_next_temperature=toward_next_t,
            toward_this_temperature=toward_this_t,
            toward_next_pressure=toward_next_p,
            inside=inside,
        )
        out_gas_fvf[cell] = gas_b
        drvw_dp = 0.0
        if has_vaporized_water:
            rvw, drvw_dp = read_curve(
                values=vaporized_water,
                slopes=vaporized_water_slopes,
                reciprocal=False,
                i=i,
                j=j,
                toward_next_temperature=toward_next_t,
                toward_this_temperature=toward_this_t,
                toward_next_pressure=toward_next_p,
                inside=inside,
            )
            out_vaporized_water[cell] = rvw

        if switching_only:
            continue

        # The water's derivatives, from the reads above
        db_dp = gas_free_db_dp + dissolved * volume_dp / factor
        mass = water_density_at_stock_tank + dissolved * gas_density_at_stock_tank / factor
        water_rho = mass / b
        dwater_rho_dp = -water_rho * db_dp / b
        db_dsolubility = volume / factor
        dwater_rho_dsolubility = (
            gas_density_at_stock_tank / factor * b - mass * db_dsolubility
        ) / b**2
        out_water_viscosity[cell] = water_mu
        out_water_dviscosity_dp[cell] = water_dmu_dp
        out_water_density[cell] = water_rho
        out_dsolubility_dp[cell] = limit_dp
        if saturated:
            # Moves along the solubility curve, so `Rsw` is not independent
            out_water_dfvf_dp[cell] = db_dp + db_dsolubility * limit_dp
            out_water_ddensity_dp[cell] = dwater_rho_dp + dwater_rho_dsolubility * limit_dp
            out_water_dfvf_dsolubility[cell] = np.nan
            out_water_ddensity_dsolubility[cell] = np.nan
        else:
            out_water_dfvf_dp[cell] = db_dp + 0.0
            out_water_ddensity_dp[cell] = dwater_rho_dp + 0.0
            out_water_dfvf_dsolubility[cell] = db_dsolubility
            out_water_ddensity_dsolubility[cell] = dwater_rho_dsolubility

        # Gas
        out_gas_dfvf_dp[cell] = gas_db_dp
        out_gas_viscosity[cell] = gas_mu
        out_gas_dviscosity_dp[cell] = gas_dmu_dp
        out_gas_density[cell] = gas_rho
        out_gas_ddensity_dp[cell] = gas_drho_dp
        if has_vaporized_water:
            out_dvaporized_water_dp[cell] = drvw_dp
    return outside
