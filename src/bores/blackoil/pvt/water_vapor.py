"""
The water vapor pass: how the water that a gas carries changes its properties, in a model with oil.

The gas's own tables (`PVTG`, or the saturated row of `PVTGW`) give `Bg`, `μg` and the density of
the gas at the oil it carries. This pass runs after them, over the cells of one PVT region, and
rewrites the gas fields of the PVT cache for the water the cell's gas carries (`Rvw`):

    1/Bg'        = 1/Bg + E(P, Rvw)
    1/(μg'·Bg')  = 1/(μg·Bg) + F(P, Rvw)
    ρg'          = (ρg·Bg + f·ρw,sc·Rvw) / Bg'

where `E` and `F` are the tables of `WaterVaporData` (zero at the saturated state `Rvw_sat(P)`) and
`f` is the stock-tank volume factor. A gas that holds the most water it can (`Rvw` is `NaN`, or at
or above `Rvw_sat`) keeps its tables' `Bg` and `μg` and carries `Rvw_sat` in its density, so a
model whose gas is always saturated with water reads as if it had no pass but for that density.

The combined rule is BORES's own design, not from a paper: it makes the gas continuous where it
meets the saturated state, whichever tables hold it. `E` and `F` are read bilinearly over
`(P, s)` with `s = Rvw / Rvw_sat(P)`, so `E(P, 1) = 0` holds exactly.

The derivatives written follow the cache's convention: a cell with water vapor of its own (`Rvw`
below `Rvw_sat`) has partial derivatives at fixed `Rv` and `Rvw`, and `∂/∂Rvw` of each property. A
saturated cell moves along its saturation curve, so its pressure derivative is the total one and
it has no `∂/∂Rvw` (`NaN`).
"""

import typing

import numba
import numpy as np

from bores.blackoil.pvt.data import WaterVaporData
from bores.types import (
    Boolean,
    FloatArray,
    IntArray,
    Integer,
    Number,
    OneDimension,
    TwoDimensions,
)

__all__ = [
    "WaterVaporFields",
    "WaterVaporTables",
    "apply_water_vapor",
    "build_water_vapor_tables",
    "read_inverse_fvf_excess",
    "read_water_vapor",
]


class WaterVaporTables(typing.NamedTuple):
    """The tables `apply_water_vapor` reads, in double precision."""

    pressures: FloatArray[OneDimension]
    """Pressures of the tables, increasing."""

    saturated_ratio: FloatArray[OneDimension]
    """`Rvw_sat` at each pressure."""

    fractions: FloatArray[OneDimension]
    """Knots of `s = Rvw / Rvw_sat`."""

    excess_inverse_fvf: FloatArray[TwoDimensions]
    """`E(P, s)`, the change of `1/Bg` from the saturated gas, shape `(n_p, n_s)`."""

    excess_inverse_fvf_viscosity: FloatArray[TwoDimensions]
    """`F(P, s)`, the change of `1/(μg·Bg)` from the saturated gas, shape `(n_p, n_s)`."""

    water_mass: Number
    """`f · ρw,sc`: the mass that a unit of `Rvw` adds per standard volume of gas."""


class WaterVaporFields(typing.NamedTuple):
    """The arrays of a PVT cache that `apply_water_vapor` reads and rewrites, shape `(n_cells,)`."""

    fvf: FloatArray[OneDimension]
    """Gas formation volume factor `Bg`. Read as the gas's own, rewritten with the vapor."""

    dfvf_dp: FloatArray[OneDimension]
    """`∂Bg/∂P`. Read as the gas's own, rewritten with the vapor."""

    dfvf_drv: FloatArray[OneDimension]
    """`∂Bg/∂Rv`, `NaN` for a gas saturated with oil. Read as the gas's own, rewritten."""

    viscosity: FloatArray[OneDimension]
    """Gas viscosity `μg`. Read as the gas's own, rewritten with the vapor."""

    dviscosity_dp: FloatArray[OneDimension]
    """`∂μg/∂P`. Read as the gas's own, rewritten with the vapor."""

    dviscosity_drv: FloatArray[OneDimension]
    """`∂μg/∂Rv`, `NaN` for a gas saturated with oil. Read as the gas's own, rewritten."""

    density: FloatArray[OneDimension]
    """Gas density `ρg`. Read as the gas's own, rewritten with the vapor's mass."""

    ddensity_dp: FloatArray[OneDimension]
    """`∂ρg/∂P`. Read as the gas's own, rewritten with the vapor."""

    ddensity_drv: FloatArray[OneDimension]
    """`∂ρg/∂Rv`, `NaN` for a gas saturated with oil. Read as the gas's own, rewritten."""

    dfvf_drvw: FloatArray[OneDimension]
    """`∂Bg/∂Rvw`, written. Has no cells when the cache has no room for the derivatives of `Rvw`."""

    dviscosity_drvw: FloatArray[OneDimension]
    """`∂μg/∂Rvw`, written. Has no cells with `dfvf_drvw`."""

    ddensity_drvw: FloatArray[OneDimension]
    """`∂ρg/∂Rvw`, written. Has no cells with `dfvf_drvw`."""

    saturated_ratio: FloatArray[OneDimension]
    """`Rvw_sat` at each cell's gas pressure, written."""

    dsaturated_ratio_dp: FloatArray[OneDimension]
    """`dRvw_sat/dP` at each cell's gas pressure, written."""


def build_water_vapor_tables(data: WaterVaporData, *, water_mass: Number) -> WaterVaporTables:
    """
    Builds the tables of `apply_water_vapor` from a region's water vapor data.

    :param data: The region's `WaterVaporData`.
    :param water_mass: `f · ρw,sc`, the stock-tank water density times the factor that reconciles
        the units of `Rvw` and density (`get_stb_to_volume_factor`).
    :returns: The tables, in contiguous double precision.
    """
    return WaterVaporTables(
        pressures=np.ascontiguousarray(data.pressures, dtype=np.float64),  # type: ignore[arg-type]
        saturated_ratio=np.ascontiguousarray(data.saturated_ratio, dtype=np.float64),  # type: ignore[arg-type]
        fractions=np.ascontiguousarray(data.fractions, dtype=np.float64),  # type: ignore[arg-type]
        excess_inverse_fvf=np.ascontiguousarray(data.excess_inverse_fvf, dtype=np.float64),  # type: ignore[arg-type]
        excess_inverse_fvf_viscosity=np.ascontiguousarray(  # type: ignore[arg-type]
            data.excess_inverse_fvf_viscosity, dtype=np.float64
        ),
        water_mass=float(water_mass),
    )


@numba.njit(cache=True, inline="always")
def bracket(knots: FloatArray[OneDimension], x: Number) -> tuple[Integer, Number, Number]:
    """
    Finds where `x` lies between increasing knots.

    :param knots: The knots, at least two.
    :param x: The position.
    :returns: The index `k` of the segment `[knots[k], knots[k + 1]]`, the fraction of the segment
        at `x`, and its slope with `x`. Beyond the knots the end segment is used with fraction 0 or
        1 and slope 0, so a table holds its end value there.
    """
    count = knots.shape[0]
    if x <= knots[0]:
        return 0, 0.0, 0.0
    if x >= knots[count - 1]:
        return count - 2, 1.0, 0.0

    low = 0
    high = count - 1
    while high - low > 1:
        middle = (low + high) // 2
        if knots[middle] <= x:
            low = middle
        else:
            high = middle
    width = knots[low + 1] - knots[low]
    return low, (x - knots[low]) / width, 1.0 / width


@numba.njit(cache=True, inline="always")
def read_water_vapor(
    pressure: Number,
    ratio: Number,
    pressures: FloatArray[OneDimension],
    saturated_ratio: FloatArray[OneDimension],
    fractions: FloatArray[OneDimension],
    excess_inverse_fvf: FloatArray[TwoDimensions],
    excess_inverse_fvf_viscosity: FloatArray[TwoDimensions],
) -> tuple[Number, Number, Number, Number, Number, Number, Number, Number]:
    """
    Reads `Rvw_sat`, `E` and `F` and their derivatives at one pressure and water vapor ratio.

    A `NaN` ratio, one at or above `Rvw_sat`, or a pressure with no water in its gas is the
    saturated state, where `E = F = 0` with no derivative.

    :param pressure: The gas pressure.
    :param ratio: `Rvw` of the gas, `NaN` when it is saturated with water.
    :param pressures: The tables' pressures.
    :param saturated_ratio: `Rvw_sat` at each pressure.
    :param fractions: Knots of `s = Rvw / Rvw_sat`.
    :param excess_inverse_fvf: `E(P, s)`.
    :param excess_inverse_fvf_viscosity: `F(P, s)`.
    :returns: `Rvw_sat`, `dRvw_sat/dP`, `E`, `∂E/∂P` and `∂E/∂Rvw` (each at fixed `Rvw`), then
        `F`, `∂F/∂P` and `∂F/∂Rvw`.
    """
    pressure_segment, pressure_weight, dweight_dp = bracket(knots=pressures, x=pressure)
    low_ratio = saturated_ratio[pressure_segment]
    high_ratio = saturated_ratio[pressure_segment + 1]
    saturated = low_ratio * (1.0 - pressure_weight) + high_ratio * pressure_weight
    dsaturated_dp = (high_ratio - low_ratio) * dweight_dp
    if not (ratio >= 0.0) or saturated <= 0.0 or ratio >= saturated:
        return saturated, dsaturated_dp, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    fraction = ratio / saturated
    segment, weight, dweight_ds = bracket(knots=fractions, x=fraction)
    # `∂s/∂P` at fixed `Rvw`
    dfraction_dp = -fraction * dsaturated_dp / saturated

    e00 = excess_inverse_fvf[pressure_segment, segment]
    e01 = excess_inverse_fvf[pressure_segment, segment + 1]
    e10 = excess_inverse_fvf[pressure_segment + 1, segment]
    e11 = excess_inverse_fvf[pressure_segment + 1, segment + 1]
    excess = (1.0 - pressure_weight) * ((1.0 - weight) * e00 + weight * e01) + pressure_weight * (
        (1.0 - weight) * e10 + weight * e11
    )
    excess_dp = ((1.0 - weight) * (e10 - e00) + weight * (e11 - e01)) * dweight_dp
    excess_ds = (
        (1.0 - pressure_weight) * (e01 - e00) + pressure_weight * (e11 - e10)
    ) * dweight_ds

    f00 = excess_inverse_fvf_viscosity[pressure_segment, segment]
    f01 = excess_inverse_fvf_viscosity[pressure_segment, segment + 1]
    f10 = excess_inverse_fvf_viscosity[pressure_segment + 1, segment]
    f11 = excess_inverse_fvf_viscosity[pressure_segment + 1, segment + 1]
    fluidity = (1.0 - pressure_weight) * (
        (1.0 - weight) * f00 + weight * f01
    ) + pressure_weight * ((1.0 - weight) * f10 + weight * f11)
    fluidity_dp = ((1.0 - weight) * (f10 - f00) + weight * (f11 - f01)) * dweight_dp
    fluidity_ds = (
        (1.0 - pressure_weight) * (f01 - f00) + pressure_weight * (f11 - f10)
    ) * dweight_ds

    return (
        saturated,
        dsaturated_dp,
        excess,
        excess_dp + excess_ds * dfraction_dp,
        excess_ds / saturated,
        fluidity,
        fluidity_dp + fluidity_ds * dfraction_dp,
        fluidity_ds / saturated,
    )


@numba.njit(cache=True, parallel=True)
def apply_water_vapor(
    cells: IntArray[OneDimension],
    every_cell: Boolean,
    tables: WaterVaporTables,
    gas_pressure: FloatArray[OneDimension],
    ratio: FloatArray[OneDimension],
    has_ratio: Boolean,
    switching_only: Boolean,
    fields: WaterVaporFields,
) -> None:
    """
    Rewrites the gas fields of a PVT cache for the water vapor the gas of each cell carries.

    The cache holds the gas's own `Bg`, `μg`, density and their derivatives when this runs, and
    holds the gas of the model after it. It runs once per evaluation of a region: running it twice
    would add the vapor twice.

    :param cells: The cells to rewrite, ignored when `every_cell`.
    :param every_cell: Whether to rewrite every cell.
    :param tables: The region's water vapor tables.
    :param gas_pressure: Gas pressure of every cell.
    :param ratio: `Rvw` of every cell, `NaN` where the gas is saturated with water. Read only when
        `has_ratio`; without it every gas is saturated with water.
    :param has_ratio: Whether `ratio` holds the cells' `Rvw`.
    :param switching_only: Whether to write only `Rvw_sat` and `Bg`, which the variable switching
        reads, because the other fields were not evaluated.
    :param fields: The cache arrays.
    """
    pressures = tables.pressures
    saturated_ratio_table = tables.saturated_ratio
    fractions = tables.fractions
    excess_fvf_table = tables.excess_inverse_fvf
    excess_fluidity_table = tables.excess_inverse_fvf_viscosity
    water_mass = tables.water_mass

    fvf = fields.fvf
    dfvf_dp = fields.dfvf_dp
    dfvf_drv = fields.dfvf_drv
    viscosity = fields.viscosity
    dviscosity_dp = fields.dviscosity_dp
    dviscosity_drv = fields.dviscosity_drv
    density = fields.density
    ddensity_dp = fields.ddensity_dp
    ddensity_drv = fields.ddensity_drv
    dfvf_drvw = fields.dfvf_drvw
    dviscosity_drvw = fields.dviscosity_drvw
    ddensity_drvw = fields.ddensity_drvw
    saturated_out = fields.saturated_ratio
    dsaturated_out = fields.dsaturated_ratio_dp
    has_state_derivatives = dfvf_drvw.shape[0] > 0

    count = fvf.shape[0] if every_cell else cells.shape[0]
    for index in numba.prange(count):
        cell = np.int64(index) if every_cell else np.int64(cells[index])
        rvw = np.nan
        if has_ratio:
            rvw = ratio[cell]
        (
            saturated,
            dsaturated_dp,
            excess,
            excess_dp,
            excess_dr,
            fluidity,
            fluidity_dp,
            fluidity_dr,
        ) = read_water_vapor(
            pressure=gas_pressure[cell],
            ratio=rvw,
            pressures=pressures,
            saturated_ratio=saturated_ratio_table,
            fractions=fractions,
            excess_inverse_fvf=excess_fvf_table,
            excess_inverse_fvf_viscosity=excess_fluidity_table,
        )
        saturated_out[cell] = saturated
        bg = fvf[cell]
        inverse_bg = 1.0 / bg
        new_inverse_bg = inverse_bg + excess
        new_bg = 1.0 / new_inverse_bg
        fvf[cell] = new_bg
        if switching_only:
            continue
        dsaturated_out[cell] = dsaturated_dp
        vapor_held = rvw >= 0.0 and rvw < saturated

        # Bg' from the change of 1/Bg
        inverse_dp = -dfvf_dp[cell] / (bg * bg)
        inverse_drv = -dfvf_drv[cell] / (bg * bg)
        new_dbg_dp = -new_bg * new_bg * (inverse_dp + excess_dp)
        new_dbg_drv = -new_bg * new_bg * inverse_drv
        new_dbg_dr = -new_bg * new_bg * excess_dr if vapor_held else np.nan

        # μg' from the change of 1/(μ·Bg), the quotient of the two
        mu = viscosity[cell]
        fluidity_core = inverse_bg / mu
        new_fluidity = fluidity_core + fluidity
        new_mu = new_inverse_bg / new_fluidity
        fluidity_core_dp = inverse_dp / mu - inverse_bg * dviscosity_dp[cell] / (mu * mu)
        fluidity_core_drv = inverse_drv / mu - inverse_bg * dviscosity_drv[cell] / (mu * mu)
        new_dmu_dp = (inverse_dp + excess_dp - new_mu * (fluidity_core_dp + fluidity_dp)) / (
            new_fluidity
        )
        new_dmu_drv = (inverse_drv - new_mu * fluidity_core_drv) / new_fluidity
        new_dmu_dr = (excess_dr - new_mu * fluidity_dr) / new_fluidity if vapor_held else np.nan

        # ρg' from the mass per standard volume of gas, `ρ·Bg`, and the vapor's
        rho = density[cell]
        mass = rho * bg
        mass_dp = ddensity_dp[cell] * bg + rho * dfvf_dp[cell]
        mass_drv = ddensity_drv[cell] * bg + rho * dfvf_drv[cell]
        if vapor_held:
            vapor_mass = water_mass * rvw
            vapor_mass_dp = 0.0
            vapor_mass_dr = water_mass
        else:
            vapor_mass = water_mass * saturated
            vapor_mass_dp = water_mass * dsaturated_dp
            vapor_mass_dr = np.nan

        new_rho = (mass + vapor_mass) / new_bg
        new_drho_dp = (mass_dp + vapor_mass_dp) / new_bg - new_rho * new_dbg_dp / new_bg
        new_drho_drv = mass_drv / new_bg - new_rho * new_dbg_drv / new_bg
        new_drho_dr = vapor_mass_dr / new_bg - new_rho * new_dbg_dr / new_bg

        dfvf_dp[cell] = new_dbg_dp
        dfvf_drv[cell] = new_dbg_drv
        viscosity[cell] = new_mu
        dviscosity_dp[cell] = new_dmu_dp
        dviscosity_drv[cell] = new_dmu_drv
        density[cell] = new_rho
        ddensity_dp[cell] = new_drho_dp
        ddensity_drv[cell] = new_drho_drv
        if has_state_derivatives:
            dfvf_drvw[cell] = new_dbg_dr
            dviscosity_drvw[cell] = new_dmu_dr
            ddensity_drvw[cell] = new_drho_dr


@numba.njit(cache=True)
def read_inverse_fvf_excess(
    tables: WaterVaporTables,
    pressure: FloatArray[OneDimension],
    ratio: FloatArray[OneDimension],
) -> FloatArray[OneDimension]:
    """
    Reads `E`, the change of `1/Bg` that the water vapor makes, of many gases.

    :param tables: The region's water vapor tables.
    :param pressure: Gas pressure of each gas.
    :param ratio: `Rvw` of each gas, `NaN` where it is saturated with water.
    :returns: `E` of each gas, zero where it is saturated with water.
    """
    excess = np.zeros(pressure.shape[0], dtype=np.float64)
    for index in range(pressure.shape[0]):
        excess[index] = read_water_vapor(
            pressure=pressure[index],
            ratio=ratio[index],
            pressures=tables.pressures,
            saturated_ratio=tables.saturated_ratio,
            fractions=tables.fractions,
            excess_inverse_fvf=tables.excess_inverse_fvf,
            excess_inverse_fvf_viscosity=tables.excess_inverse_fvf_viscosity,
        )[2]
    return excess
