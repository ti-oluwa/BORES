"""
PVT (pressure-volume-temperature) property cache for black-oil simulation.

`PVTTable.formation_volume_factor`/`.viscosity`/`.db_dp`/`.dμ_dp`/
`.density`/`.dρ_dp` all correctly switch between the saturated and
undersaturated correlations for oil, given `solution_gor`/
`bubble_point_pressure` (which `compute_pvt_cache` passes to all six).

`.density`/`.dρ_dp`'s undersaturated branch only activates when the table
was built with stock-tank densities available (`pvt=` at `PVTTable`
construction). Falls back to the raw (potentially wrong above the bubble
point) saturated-curve table otherwise, since there's no way to recompute
density live without them.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.blackoil.pressure import compute_phase_pressures
from bores.blackoil.pvt.fused import (
    FlatFields,
    FlatTables,
    GasWaterFields,
    LiveFields,
    LiveTables,
    evaluate_flat_phase,
    evaluate_gas_water,
    evaluate_live_phase,
)
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.pvt.tables import PVTTables
from bores.blackoil.pvt.water_vapor import WaterVaporFields, apply_water_vapor
from bores.constants import c
from bores.precision import get_compute_dtype
from bores.reservoir.regions import RegionGroups
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    FluidPhase,
    IntCellArray,
    Integer,
    Number,
)

__all__ = ["PVTCache", "compute_pvt_cache"]


class PVTCache(typing.NamedTuple):
    """
    Per-cell PVT properties and their pressure derivatives.

    Every field is shape `(n_cells,)`. Absent quantities (a phase not
    present in the model, or a table not provided for it, e.g. no `Rv`/wet-gas
    table) are `numpy.nan` - a stray `NaN` reaching arithmetic downstream fails fast and loud;
    a stray zero viscosity or formation volume factor is not.

    **Derivative convention.** Every `d<property>_dp` is the derivative with respect to the
    reference pressure, in the regime the cell is in:

    - A *saturated* cell moves along its saturation curve, so the derivative is the total one
      (`Rs = Rs_sat(P)`, `Rv = Rv_sat(P)`, `Rsw = Rsw_sat(P)` all change with `P`). The
      derivatives with respect to `Rs`, `Rv` or `Rsw` are `NaN` there: the ratio is not an
      independent variable.
    - An *undersaturated* cell holds its `Rs`, `Rv` or `Rsw` fixed, so the derivative is the partial
      one at constant ratio, and the derivatives with respect to the ratio are filled in.

    A solver that uses the ratio as a primary variable must therefore branch on the regime
    and never multiply a `NaN` derivative by zero.
    """

    # Formation volume factors
    oil_formation_volume_factor: CellArray
    """Oil formation volume factor, Bo."""
    dbo_dp: CellArray
    """Pressure derivative of oil formation volume factor, dBo/dP."""
    water_formation_volume_factor: CellArray
    """Water formation volume factor, Bw."""
    dbw_dp: CellArray
    """Pressure derivative of water formation volume factor, dBw/dP."""
    gas_formation_volume_factor: CellArray
    """Gas formation volume factor, Bg."""
    dbg_dp: CellArray
    """Pressure derivative of gas formation volume factor, dBg/dP."""

    # Viscosities
    oil_viscosity: CellArray
    """Oil viscosity, μo."""
    dμo_dp: CellArray
    """Pressure derivative of oil viscosity, dμo/dP."""
    water_viscosity: CellArray
    """Water viscosity, μw."""
    dμw_dp: CellArray
    """Pressure derivative of water viscosity, dμw/dP."""
    gas_viscosity: CellArray
    """Gas viscosity, μg."""
    dμg_dp: CellArray
    """Pressure derivative of gas viscosity, dμg/dP."""

    # Densities
    oil_density: CellArray
    """Oil density, ρo."""
    dρo_dp: CellArray
    """Pressure derivative of oil density, dρo/dP."""
    water_density: CellArray
    """Water density, ρw."""
    dρw_dp: CellArray
    """Pressure derivative of water density, dρw/dP."""
    gas_density: CellArray
    """Gas density, ρg."""
    dρg_dp: CellArray
    """Pressure derivative of gas density, dρg/dP."""

    # Derivatives w.r.t. the cell's own dissolved/vaporized state, at constant P. They are what
    # an undersaturated cell needs when its `Rs` (oil) or `Rv` (wet gas) is a primary variable.
    # `NaN` for saturated cells (the state is not independent), for absent phases, and when the
    # saturation pressure is frozen (the state is then not a variable).
    dbo_drs: CellArray
    """Derivative of oil formation volume factor w.r.t. `Rs`, dBo/dRs, at constant P."""
    dμo_drs: CellArray
    """Derivative of oil viscosity w.r.t. `Rs`, dμo/dRs, at constant P."""
    dρo_drs: CellArray
    """Derivative of oil density w.r.t. `Rs`, dρo/dRs, at constant P."""
    dbg_drv: CellArray
    """Derivative of gas formation volume factor w.r.t. `Rv`, dBg/dRv, at constant P."""
    dμg_drv: CellArray
    """Derivative of gas viscosity w.r.t. `Rv`, dμg/dRv, at constant P."""
    dρg_drv: CellArray
    """Derivative of gas density w.r.t. `Rv`, dρg/dRv, at constant P."""
    dbg_drvw: CellArray
    """
    Derivative of gas formation volume factor w.r.t. `Rvw`, dBg/dRvw, at constant P and `Rv`. Shape
    `(0,)` unless the model has oil and its gas carries water vapor (`PVTGW` with `VAPWAT`), and
    `NaN` there for a gas saturated with water.
    """
    dμg_drvw: CellArray
    """Derivative of gas viscosity w.r.t. `Rvw`, dμg/dRvw. As `dbg_drvw`."""
    dρg_drvw: CellArray
    """Derivative of gas density w.r.t. `Rvw`, dρg/dRvw. As `dbg_drvw`."""
    dbw_drsw: CellArray
    """
    Derivative of water formation volume factor w.r.t. `Rsw`, dBw/dRsw, at constant P. `NaN`
    unless the water table swells with its dissolved gas and the state of the dissolved gas is
    given.
    """
    dρw_drsw: CellArray
    """
    Derivative of water density w.r.t. `Rsw`, dρw/dRsw, at constant P. `NaN` unless the water table
    swells with its dissolved gas and the state of the dissolved gas is given.
    """

    # Compressibilities (value only - c = -(1/B)(dB/dP) for oil/water,
    # 1/P - (1/z)(dz/dP) for gas; already what dB/dP-based Jacobian entries
    # would derive from, kept here mainly for output/diagnostics and timestep
    # heuristics rather than as a required Jacobian input)
    oil_compressibility: CellArray | None
    """Oil compressibility, co."""
    water_compressibility: CellArray | None
    """Water compressibility, cw."""
    gas_compressibility: CellArray | None
    """Gas compressibility, cg."""

    # Dissolved/vaporized composition
    solution_gas_oil_ratio: CellArray
    """
    `Rs`. For saturated cells (`is_saturated[i] == True`), this is the
    thermodynamically consistent value read off the bubble curve at the
    cell's current pressure - `PVTTable.solution_gas_to_oil_ratio` - not
    whatever raw estimate was passed in. For undersaturated cells, `Rs` is a
    genuine primary variable and this is that value, passed through as-is.
    """
    saturated_solution_gas_oil_ratio: CellArray
    """
    `Rs_sat(P, T)`, the solution gas-oil ratio on the bubble curve at the cell's pressure, whatever
    its regime. An undersaturated cell whose `Rs` has grown to this value is at its bubble point,
    which is how a solver decides to switch its variable. Zero for inert oil, `NaN` for dead oil.
    """
    drs_dp: CellArray
    """
    Pressure derivative of solution gas-oil ratio, dRs/dP. Along the bubble curve for a saturated
    cell, where `Rs = Rs_sat(P)`. Zero for an undersaturated cell: its `Rs` is a primary variable
    that does not change with pressure.
    """
    vaporized_oil_gas_ratio: CellArray
    """
    Vaporized oil-gas ratio, Rv. The effective `Rv` of each cell's gas
    (`PVTTable.vaporized_oil_gas_ratio`): `Rv_sat(P, T)` on the dew curve when
    no `vaporized_oil_ratio` state was passed to `compute_pvt_cache`; otherwise
    `min(Rv, Rv_sat(P, T))`, the cell's own `Rv` while its gas is undersaturated.
    `NaN` for dry-gas models with no `Rv` table.
    """
    saturated_vaporized_oil_gas_ratio: CellArray
    """
    `Rv_sat(P, T)`, the vaporized oil-gas ratio on the dew curve at the gas pressure, whatever the
    regime. Zero for inert gas, `NaN` for dry gas.
    """
    drv_dp: CellArray
    """
    Pressure derivative of vaporized oil-gas ratio, dRv/dP. Along the dew curve for a saturated
    cell, zero for an undersaturated one.
    """
    water_gas_solubility_ratio: CellArray
    """
    `Rsw_sat(P_w, T)` - the gas solubility in water, read from the gas table at the water pressure.
    It is the solubility limit, not the cell's own `Rsw`. `NaN` unless the deck models it.
    """
    drsw_dp: CellArray
    """Pressure derivative of water-gas solubility ratio, dRsw/dP."""
    vaporized_water_gas_ratio: CellArray
    """
    `Rvw_sat(P, T)`, the water the gas carries as vapor when it is in contact with water, read from
    the gas table at the gas pressure. `NaN` unless the deck models vaporized water.
    """
    drvw_dp: CellArray
    """Pressure derivative of the saturated vaporized water ratio, dRvw/dP."""

    # Bubble/dew point
    bubble_point_pressure: CellArray | None
    """
    Bubble-point pressure, Pb. `Pb`, evaluated at each cell's current `Rs`
    (`solution_gor=`, not the reported `solution_gas_oil_ratio` output - see
    `compute_pvt_cache`). For a saturated cell this equals the cell's own
    pressure; for an undersaturated one it's below it.
    """
    dpb_drs: CellArray | None
    """
    Derivative of bubble-point pressure w.r.t. solution gas-oil ratio,
    dPb/dRs. `dPb/dRs`. Only defined for a 2-D (`Rs`-dependent)
    bubble-point table - `NaN` for a 1-D `Pb(T)` table or non-oil cells.
    """
    dew_point_pressure: CellArray | None
    """
    Dew-point pressure, Pdew, of each cell's gas: `Pdew(Rv, T)` for a wet-gas
    table (at the cell's `Rv`, or at `Rv_sat(P, T)`, i.e. `Pdew = P`, when no
    `vaporized_oil_ratio` was passed), `Pdew(T)` for a 1-D table. `NaN` for dry-gas models.
    """

    # Gas compressibility factor
    gas_compressibility_factor: CellArray | None
    """Gas compressibility factor, z."""
    dz_dp: CellArray | None
    """Pressure derivative of gas compressibility factor, dz/dP."""

    # Regime / bookkeeping
    is_saturated: BooleanCellArray
    """
    Per-cell oil regime: `True` = saturated (free gas present, `Sg` is the
    natural primary variable, `Rs` is bubble-curve-determined), `False` =
    undersaturated (`Rs` is itself a primary variable). This is the
    primary-variable switching indicator - computed from `PVTTable.is_saturated`.
    """
    pvt_region: IntCellArray
    """The 1-based PVTNUM each cell was evaluated against."""


DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "oil_compressibility",
    "water_compressibility",
    "gas_compressibility",
    "bubble_point_pressure",
    "dpb_drs",
    "dew_point_pressure",
    "gas_compressibility_factor",
    "dz_dp",
)
"""
The fields the solver never reads, which are for reporting. A cache built without `diagnostics`
(`make_new_cache`) holds `None` for them, and `compute_pvt_cache` then neither evaluates nor
stores them. Its `diagnostics` argument turns them off for a cache that has them.
"""

WATER_VAPOR_FIELDS: tuple[str, ...] = ("dbg_drvw", "dμg_drvw", "dρg_drvw")
"""
The derivatives with respect to `Rvw`. Their arrays have no cells unless the model has oil and its
gas carries water vapor, so other runs use no more memory, and `CACHE_NAN_FIELDS` leaves them out.
"""

CACHE_NAN_FIELDS: tuple[str, ...] = tuple(
    name
    for name in PVTCache._fields
    if name not in ("is_saturated", "pvt_region", *WATER_VAPOR_FIELDS)
)


INERT_WATER: dict[str, Number] = {
    "water_formation_volume_factor": 1.0,
    "water_viscosity": 1.0,
    "water_density": 0.0,
    "water_compressibility": 0.0,
    "dbw_dp": 0.0,
    "dμw_dp": 0.0,
    "dρw_dp": 0.0,
    "dbw_drsw": 0.0,
    "dρw_drsw": 0.0,
}
"""Properties of the water in a region with no water table."""

INERT_GAS: dict[str, Number] = {
    "gas_formation_volume_factor": 1.0,
    "gas_viscosity": 1.0,
    "gas_density": 0.0,
    "gas_compressibility": 0.0,
    "gas_compressibility_factor": 1.0,
    "vaporized_oil_gas_ratio": 0.0,
    "saturated_vaporized_oil_gas_ratio": 0.0,
    "water_gas_solubility_ratio": 0.0,
    "dbg_dp": 0.0,
    "dμg_dp": 0.0,
    "dρg_dp": 0.0,
    "dz_dp": 0.0,
    "drv_dp": 0.0,
    "drsw_dp": 0.0,
    "vaporized_water_gas_ratio": 0.0,
    "drvw_dp": 0.0,
    "dbg_drv": 0.0,
    "dμg_drv": 0.0,
    "dρg_drv": 0.0,
}
"""Properties of the gas in a region with no gas table."""


def has_water_vapor(pvt: PVT, regions: typing.Iterable[Integer]) -> Boolean:
    """
    Checks whether the gas of any of the regions carries water vapor beside oil (`PVTGW` with
    `VAPWAT`).

    :param pvt: The PVT regions.
    :param regions: The 1-based PVT region numbers to look at.
    :returns: Whether `compute_pvt_cache` runs the water vapor pass.
    """
    for number in regions:
        gas = pvt[int(number)].tables.gas
        if gas is not None and gas.water_vapor is not None:
            return True
    return False


def make_new_cache(
    n_cells: Integer,
    dtype: npt.DTypeLike,
    diagnostics: Boolean = True,
    water_vapor: Boolean = False,
) -> PVTCache:
    """
    Allocates a `PVTCache` of `NaN`.

    :param n_cells: Number of cells.
    :param dtype: Array dtype.
    :param diagnostics: Whether to hold the fields for reporting (`DIAGNOSTIC_FIELDS`).
    :param water_vapor: Whether to hold the derivatives with respect to `Rvw` (see
        `has_water_vapor`).
    :returns: The cache.
    """
    fields = {
        name: (
            None
            if not diagnostics and name in DIAGNOSTIC_FIELDS
            else np.full(n_cells, np.nan, dtype=dtype)
        )
        for name in CACHE_NAN_FIELDS
    }
    vapor_fields = {
        name: np.full(n_cells if water_vapor else 0, np.nan, dtype=dtype)
        for name in WATER_VAPOR_FIELDS
    }
    return PVTCache(
        **fields,  # type: ignore[arg-type]
        **vapor_fields,  # type: ignore[arg-type]
        is_saturated=np.zeros(n_cells, dtype=np.bool_),
        pvt_region=np.zeros(n_cells, dtype=np.int32),
    )


def is_contiguous_float64(*arrays: npt.NDArray | None) -> bool:
    """Whether every array given is double precision and contiguous, as the fused kernels read."""
    return all(
        array is not None and array.dtype == np.float64 and array.flags.c_contiguous
        for array in arrays
    )


def get_pvt_region_cells(
    cells: slice | npt.NDArray[np.integer] | npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.int64], bool]:
    """
    Reads a region's cells as the fused kernels take them.

    :param cells: A `slice(None)` for every cell, indices, or a boolean mask.
    :returns: The cell indices (empty for every cell) and whether every cell is meant.
    """
    if isinstance(cells, slice):
        return np.empty(0, dtype=np.int64), True
    if cells.dtype == np.bool_:
        return np.flatnonzero(cells).astype(np.int64, copy=False), False
    return np.asarray(cells, dtype=np.int64), False


def get_oil_cache_fields(cache: PVTCache) -> LiveFields:
    """The arrays of `cache` the oil's fused evaluation writes."""
    return LiveFields(
        fvf=cache.oil_formation_volume_factor,
        dfvf_dp=cache.dbo_dp,
        viscosity=cache.oil_viscosity,
        dviscosity_dp=cache.dμo_dp,
        density=cache.oil_density,
        ddensity_dp=cache.dρo_dp,
        dfvf_dstate=cache.dbo_drs,
        dviscosity_dstate=cache.dμo_drs,
        ddensity_dstate=cache.dρo_drs,
        ratio=cache.solution_gas_oil_ratio,
        saturated_ratio=cache.saturated_solution_gas_oil_ratio,
        dratio_dp=cache.drs_dp,
    )


def get_gas_cache_fields(cache: PVTCache) -> LiveFields:
    """The arrays of `cache` the gas's fused evaluation writes."""
    return LiveFields(
        fvf=cache.gas_formation_volume_factor,
        dfvf_dp=cache.dbg_dp,
        viscosity=cache.gas_viscosity,
        dviscosity_dp=cache.dμg_dp,
        density=cache.gas_density,
        ddensity_dp=cache.dρg_dp,
        dfvf_dstate=cache.dbg_drv,
        dviscosity_dstate=cache.dμg_drv,
        ddensity_dstate=cache.dρg_drv,
        ratio=cache.vaporized_oil_gas_ratio,
        saturated_ratio=cache.saturated_vaporized_oil_gas_ratio,
        dratio_dp=cache.drv_dp,
    )


def get_flat_cache_fields(fields: LiveFields, *, with_ratio: Boolean) -> FlatFields:
    """
    The arrays a phase with no dissolved state writes: a live phase's, less its ratios unless
    `with_ratio` (a deck's dead oil, whose `Rs` table of zeros fills them).
    """
    unused = np.empty(0, dtype=np.float64)
    return FlatFields(
        fvf=fields.fvf,
        dfvf_dp=fields.dfvf_dp,
        viscosity=fields.viscosity,
        dviscosity_dp=fields.dviscosity_dp,
        density=fields.density,
        ddensity_dp=fields.ddensity_dp,
        dfvf_dstate=fields.dfvf_dstate,
        dviscosity_dstate=fields.dviscosity_dstate,
        ddensity_dstate=fields.ddensity_dstate,
        ratio=fields.ratio if with_ratio else unused,
        saturated_ratio=fields.saturated_ratio if with_ratio else unused,
        dratio_dp=fields.dratio_dp if with_ratio else unused,
    )


def get_water_cache_fields(cache: PVTCache) -> FlatFields:
    """The arrays of `cache` the water's fused evaluation writes, which has no state variable."""
    unused = np.empty(0, dtype=np.float64)
    return FlatFields(
        fvf=cache.water_formation_volume_factor,
        dfvf_dp=cache.dbw_dp,
        viscosity=cache.water_viscosity,
        dviscosity_dp=cache.dμw_dp,
        density=cache.water_density,
        ddensity_dp=cache.dρw_dp,
        dfvf_dstate=unused,
        dviscosity_dstate=unused,
        ddensity_dstate=unused,
        ratio=unused,
        saturated_ratio=unused,
        dratio_dp=unused,
    )


def get_gas_water_cache_fields(cache: PVTCache) -> GasWaterFields:
    """The cache arrays a gas-water pair writes, in the order `GasWaterFields` has them."""
    return GasWaterFields(
        water_fvf=cache.water_formation_volume_factor,
        water_dfvf_dp=cache.dbw_dp,
        water_viscosity=cache.water_viscosity,
        water_dviscosity_dp=cache.dμw_dp,
        water_density=cache.water_density,
        water_ddensity_dp=cache.dρw_dp,
        water_dfvf_dsolubility=cache.dbw_drsw,
        water_ddensity_dsolubility=cache.dρw_drsw,
        solubility=cache.water_gas_solubility_ratio,
        dsolubility_dp=cache.drsw_dp,
        gas_fvf=cache.gas_formation_volume_factor,
        gas_dfvf_dp=cache.dbg_dp,
        gas_viscosity=cache.gas_viscosity,
        gas_dviscosity_dp=cache.dμg_dp,
        gas_density=cache.gas_density,
        gas_ddensity_dp=cache.dρg_dp,
        vaporized_water=cache.vaporized_water_gas_ratio,
        dvaporized_water_dp=cache.drvw_dp,
    )


def evaluate_fused_phases(
    *,
    cache: PVTCache,
    tables: PVTTables,
    cells: slice | npt.NDArray[np.integer] | npt.NDArray[np.bool_],
    pressure: CellArray,
    water_pressure: CellArray,
    gas_pressure: CellArray,
    temperature: CellArray,
    solution_gas_oil_ratio: CellArray,
    vaporized_oil_ratio: CellArray | None,
    oil_is_saturated: BooleanCellArray | None,
    gas_is_saturated: BooleanCellArray | None,
    solution_gor_ceiling: CellArray | None,
    vaporized_oil_ratio_ceiling: CellArray | None,
    gas_solubility_in_water: CellArray | None,
    water_is_saturated: BooleanCellArray | None,
    phases: tuple[bool, bool, bool],
    switching_only: Boolean,
    ceiling_tolerance: Number,
) -> frozenset[FluidPhase]:
    """
    Evaluates the phases of one region that have a fused form, in compiled passes over its cells.

    A phase has one when its tables do (`PVTTable.get_fused_tables`) and what its evaluation reads
    is given: the oil and gas regimes, and the `Rv` of a wet gas. The phases that do not are left
    for the general path, which gives the same values, only more slowly.

    :param cache: The cache written to.
    :param tables: The region's tables.
    :param cells: The region's cells.
    :param pressure: Oil pressure of every cell.
    :param water_pressure: Water pressure of every cell.
    :param gas_pressure: Gas pressure of every cell.
    :param temperature: Temperature of every cell.
    :param solution_gas_oil_ratio: `Rs` of every cell.
    :param vaporized_oil_ratio: `Rv` of every cell, if given.
    :param oil_is_saturated: Regime of the oil, if imposed.
    :param gas_is_saturated: Regime of the gas, if imposed.
    :param solution_gor_ceiling: The most `Rs` a cell may have, if limited.
    :param vaporized_oil_ratio_ceiling: The most `Rv` a cell may have, if limited.
    :param gas_solubility_in_water: `Rsw` of every cell, if given.
    :param water_is_saturated: Regime of the water, if imposed.
    :param phases: Whether to evaluate the oil, the water and the gas.
    :param switching_only: Whether to write only what the variable switching reads.
    :param ceiling_tolerance: How far a saturated ratio must be above its ceiling for the ceiling
        to bind.
    :returns: The phases evaluated.
    """
    run_oil, run_water, run_gas = phases
    done: set[FluidPhase] = set()
    region_cells, every_cell = get_pvt_region_cells(cells)
    no_ceiling = np.empty(0, dtype=np.float64)
    no_state = np.empty(0, dtype=np.float64)

    oil_table = tables.oil
    oil_tables = oil_table.get_fused_tables() if oil_table is not None else None
    if (
        run_oil
        and oil_table is not None
        and oil_tables is not None
        and oil_is_saturated is not None
    ):
        oil_fields = get_oil_cache_fields(cache)
        if isinstance(oil_tables, LiveTables):
            ceiling = solution_gor_ceiling if solution_gor_ceiling is not None else no_ceiling
            if is_contiguous_float64(
                pressure, temperature, solution_gas_oil_ratio, ceiling, *oil_fields
            ):
                outside = evaluate_live_phase(
                    cells=region_cells,  # type: ignore[arg-type]
                    every_cell=every_cell,
                    tables=oil_tables,
                    pressure=pressure,
                    temperature=temperature,
                    state=solution_gas_oil_ratio,
                    saturated=oil_is_saturated,  # type: ignore[arg-type]
                    ceiling=ceiling,
                    has_ceiling=solution_gor_ceiling is not None,
                    ceiling_tolerance=ceiling_tolerance,
                    is_oil=True,
                    switching_only=switching_only,
                    write_regime=True,
                    regime=cache.is_saturated,  # type: ignore[arg-type]
                    fields=oil_fields,
                )
                oil_table.warn_outside_pressure_range(outside)
                done.add(FluidPhase.OIL)
        elif is_contiguous_float64(
            pressure, temperature, solution_gas_oil_ratio, *oil_fields[:9]
        ) and (not oil_tables.zero_ratio or is_contiguous_float64(*oil_fields[9:])):
            # A dead oil holds no gas, so its regime is the one imposed
            where = slice(None) if every_cell else region_cells
            cache.is_saturated[where] = oil_is_saturated[where]
            outside = evaluate_flat_phase(
                cells=region_cells,  # type: ignore[arg-type]
                every_cell=every_cell,
                tables=oil_tables,
                pressure=pressure,
                temperature=temperature,
                state=solution_gas_oil_ratio,
                saturated=oil_is_saturated,  # type: ignore[arg-type]
                has_state=True,
                switching_only=switching_only,
                fields=get_flat_cache_fields(oil_fields, with_ratio=oil_tables.zero_ratio),
            )
            oil_table.warn_outside_pressure_range(outside)
            done.add(FluidPhase.OIL)

    # Water that holds gas swells, and the gas table says how much gas it holds
    water_table = tables.water
    gas_table = tables.gas
    gas_dissolves_in_water = gas_table is not None and gas_table.has_solubility_in_water
    # A dry gas and the water that holds it are read together, each from the other's table
    gas_water_tables = (
        gas_table.get_fused_gas_water_tables(water_table)
        if run_water
        and run_gas
        and water_table is not None
        and gas_table is not None
        and gas_solubility_in_water is not None
        and water_is_saturated is not None
        else None
    )
    if (
        gas_water_tables is not None
        and gas_table is not None
        and is_contiguous_float64(
            water_pressure, gas_pressure, temperature, gas_solubility_in_water
        )
    ):
        gas_water_fields = get_gas_water_cache_fields(cache)
        if is_contiguous_float64(*gas_water_fields):
            outside = evaluate_gas_water(
                cells=region_cells,  # type: ignore[arg-type]
                every_cell=every_cell,
                tables=gas_water_tables,
                water_pressure=water_pressure,
                gas_pressure=gas_pressure,
                temperature=temperature,
                held=gas_solubility_in_water,  # type: ignore[arg-type]
                water_saturated=water_is_saturated,  # type: ignore[arg-type]
                switching_only=switching_only,
                fields=gas_water_fields,
            )
            gas_table.warn_outside_pressure_range(outside)
            done.update((FluidPhase.WATER, FluidPhase.GAS))

    water_tables = (
        water_table.get_fused_tables()
        if water_table is not None and not gas_dissolves_in_water
        else None
    )
    if run_water and water_table is not None and isinstance(water_tables, FlatTables):
        water_fields = get_water_cache_fields(cache)
        if is_contiguous_float64(water_pressure, temperature, *water_fields[:6]):
            outside = evaluate_flat_phase(
                cells=region_cells,  # type: ignore[arg-type]
                every_cell=every_cell,
                tables=water_tables,
                pressure=water_pressure,
                temperature=temperature,
                state=no_state,
                saturated=cache.is_saturated,  # type: ignore[arg-type]
                has_state=False,
                switching_only=switching_only,
                fields=water_fields,
            )
            water_table.warn_outside_pressure_range(outside)
            done.add(FluidPhase.WATER)

    gas_tables = gas_table.get_fused_tables() if gas_table is not None else None
    if (
        run_gas
        and gas_table is not None
        and gas_tables is not None
        and gas_is_saturated is not None
    ):
        gas_fields = get_gas_cache_fields(cache)
        if isinstance(gas_tables, LiveTables):
            ceiling = (
                vaporized_oil_ratio_ceiling
                if vaporized_oil_ratio_ceiling is not None
                else no_ceiling
            )
            if vaporized_oil_ratio is not None and is_contiguous_float64(
                gas_pressure, temperature, vaporized_oil_ratio, ceiling, *gas_fields
            ):
                outside = evaluate_live_phase(
                    cells=region_cells,  # type: ignore[arg-type]
                    every_cell=every_cell,
                    tables=gas_tables,
                    pressure=gas_pressure,
                    temperature=temperature,
                    state=vaporized_oil_ratio,
                    saturated=gas_is_saturated,  # type: ignore[arg-type]
                    ceiling=ceiling,
                    has_ceiling=vaporized_oil_ratio_ceiling is not None,
                    ceiling_tolerance=ceiling_tolerance,
                    is_oil=False,
                    switching_only=switching_only,
                    write_regime=False,
                    regime=cache.is_saturated,  # type: ignore[arg-type]
                    fields=gas_fields,
                )
                gas_table.warn_outside_pressure_range(outside)
                done.add(FluidPhase.GAS)
        elif is_contiguous_float64(gas_pressure, temperature, *gas_fields[:9]) and (
            vaporized_oil_ratio is None or is_contiguous_float64(vaporized_oil_ratio)
        ):
            outside = evaluate_flat_phase(
                cells=region_cells,  # type: ignore[arg-type]
                every_cell=every_cell,
                tables=gas_tables,
                pressure=gas_pressure,
                temperature=temperature,
                state=vaporized_oil_ratio if vaporized_oil_ratio is not None else no_state,
                saturated=gas_is_saturated,  # type: ignore[arg-type]
                has_state=vaporized_oil_ratio is not None,
                switching_only=switching_only,
                fields=get_flat_cache_fields(gas_fields, with_ratio=False),
            )
            gas_table.warn_outside_pressure_range(outside)
            done.add(FluidPhase.GAS)
    return frozenset(done)


def apply_region_water_vapor(
    *,
    cache: PVTCache,
    tables: PVTTables,
    cells: slice | npt.NDArray[np.integer] | npt.NDArray[np.bool_],
    gas_pressure: CellArray,
    vaporized_water_ratio: CellArray | None,
    switching_only: Boolean,
) -> None:
    """
    Applies the water vapor pass to one region's cells, after its gas has been evaluated.

    Nothing happens for a region whose gas carries no water vapor tables. The pass adds the vapor
    to what the cache holds, so it must run once per evaluation of the region, after the gas's own
    fields and any ratio ceiling (which re-evaluates the capped gas) are final.

    :param cache: The cache, with the gas of the region evaluated.
    :param tables: The region's tables.
    :param cells: The region's cells.
    :param gas_pressure: Gas pressure of every cell.
    :param vaporized_water_ratio: `Rvw` of every cell, `NaN` where the gas is saturated with
        water. Every gas is saturated with water when it is not given.
    :param switching_only: Whether only `Rvw_sat` and `Bg` were evaluated.
    :raises ValueError: If the cache has no room for the derivatives with respect to `Rvw`.
    """
    gas = tables.gas
    vapor_tables = gas.get_water_vapor_tables() if gas is not None else None
    if vapor_tables is None:
        return
    if len(cache.dbg_drvw) != len(cache.gas_formation_volume_factor):
        raise ValueError(
            "The gas carries water vapor, so the cache needs room for its derivatives: build it "
            "with `make_new_cache(..., water_vapor=True)`."
        )
    region_cells, every_cell = get_pvt_region_cells(cells)
    has_ratio = vaporized_water_ratio is not None
    apply_water_vapor(
        cells=region_cells,  # type: ignore[arg-type]
        every_cell=every_cell,
        tables=vapor_tables,
        gas_pressure=gas_pressure,  # type: ignore[arg-type]
        ratio=vaporized_water_ratio if vaporized_water_ratio is not None else np.empty(0),  # type: ignore[arg-type]
        has_ratio=has_ratio,
        switching_only=switching_only,  # type: ignore[arg-type]
        fields=WaterVaporFields(
            fvf=cache.gas_formation_volume_factor,  # type: ignore[arg-type]
            dfvf_dp=cache.dbg_dp,  # type: ignore[arg-type]
            dfvf_drv=cache.dbg_drv,  # type: ignore[arg-type]
            viscosity=cache.gas_viscosity,  # type: ignore[arg-type]
            dviscosity_dp=cache.dμg_dp,  # type: ignore[arg-type]
            dviscosity_drv=cache.dμg_drv,  # type: ignore[arg-type]
            density=cache.gas_density,  # type: ignore[arg-type]
            ddensity_dp=cache.dρg_dp,  # type: ignore[arg-type]
            ddensity_drv=cache.dρg_drv,  # type: ignore[arg-type]
            dfvf_drvw=cache.dbg_drvw,  # type: ignore[arg-type]
            dviscosity_drvw=cache.dμg_drvw,  # type: ignore[arg-type]
            ddensity_drvw=cache.dρg_drvw,  # type: ignore[arg-type]
            saturated_ratio=cache.vaporized_water_gas_ratio,  # type: ignore[arg-type]
            dsaturated_ratio_dp=cache.drvw_dp,  # type: ignore[arg-type]
        ),
    )


def compute_pvt_cache(
    pressure: CellArray,
    temperature: CellArray,
    solution_gas_oil_ratio: CellArray,
    pvt_region: IntCellArray,
    pvt: PVT,
    salinity: CellArray | None = None,
    out: PVTCache | None = None,
    dtype: npt.DTypeLike = None,
    vaporized_oil_ratio: CellArray | None = None,
    freeze_saturation_pressure: Boolean = False,
    frozen_bubble_point_pressure: CellArray | None = None,
    frozen_dew_point_pressure: CellArray | None = None,
    gas_solubility_in_water: CellArray | None = None,
    reference_phase: FluidPhase | None = None,
    oil_water_capillary_pressure: CellArray | None = None,
    gas_oil_capillary_pressure: CellArray | None = None,
    gas_water_capillary_pressure: CellArray | None = None,
    capillary_effects_enabled: Boolean = True,
    oil_is_saturated: BooleanCellArray | None = None,
    gas_is_saturated: BooleanCellArray | None = None,
    water_is_saturated: BooleanCellArray | None = None,
    pvt_region_groups: RegionGroups | None = None,
    reset_cache: bool = True,
    phases: frozenset[FluidPhase] | None = None,
    solution_gor_ceiling: CellArray | None = None,
    vaporized_oil_ratio_ceiling: CellArray | None = None,
    diagnostics: Boolean | None = None,
    switching_only: Boolean = False,
    vaporized_water_ratio: CellArray | None = None,
    ceiling_tolerance: Number | None = None,
) -> PVTCache:
    """
    Builds (or refresh, in place) a `PVTCache` from the current cell state.

    Groups cells by `pvt_region` (typically a handful of regions, not
    `n_cells` of them) and evaluates each region's `PVTTable`s once per
    property, vectorised over that region's cells - never a per-cell Python
    loop. A phase whose tables are linear is evaluated in one compiled pass over the region's
    cells instead (`evaluate_fused_phases`), to the same bits, when the saturation pressures are
    not frozen, the cache holds no diagnostics and the regimes are imposed. Other phases take the
    per-property queries below. Derived, arithmetic-only quantities (mobility and its derivatives)
    belong in `caches.mobility`'s jitted kernel, consuming this cache's output as plain arrays.

    A region with no oil table holds inert oil properties instead of `NaN`: unit formation volume
    factor and viscosity, zero density, compressibility, solution gas-oil ratio and derivatives, a
    bubble point equal to the cell pressure, and saturated oil.

    **Phase pressures**: each phase's properties are evaluated at that phase's own pressure.
    `pressure` is the pressure of the reference phase (`Phases.reference_phase`), and the water and
    gas pressures follow from it and the capillary pressures (`compute_phase_pressures`), which are
    derived here from the capillary pressure arrays and never stored. Without them every phase is
    evaluated at `pressure`. The oil is evaluated at `pressure`. The gas dissolved in water
    (`Rsw`) is looked up at the water pressure. The pressure derivatives are taken with respect
    to the reference pressure, which moves every phase pressure equally because capillary pressure
    depends on saturation and not on pressure.

    **Reuse**: pass the `PVTCache` returned by a previous call as `out` to
    overwrite its arrays in place rather than allocate new ones - the
    returned object is `out` itself in that case. Omit `out` (or pass `None`)
    only when no cache exists yet; every field is reset (`NaN`/`False`/`0`
    for absent quantities) before being written, so a cell that had a
    `gas_formation_volume_factor` last call but has none this call (e.g. a
    region reassignment) won't carry a stale value forward.

    :param pressure: Shape `(n_cells,)` current cell pressure.
    :param temperature: Shape `(n_cells,)` current cell temperature.
    :param solution_gas_oil_ratio: Shape `(n_cells,)` current `Rs` estimate -
        authoritative for undersaturated cells (where it's a primary
        variable), advisory for saturated ones (where `PVTCache.
        solution_gas_oil_ratio` reports the bubble-curve value instead - see
        that field's docstring). Pass whatever the solver currently tracks
        for every cell regardless of regime; regime is determined here, not
        by the caller.
    :param pvt_region: Shape `(n_cells,)` 1-based PVTNUM per cell, e.g.
        `reservoir.regions.pvt_region` (falls back to all-ones there when
        the deck had no `PVTNUM` keyword - pass that fallback through
        yourself if calling this directly without going through `Regions`).
    :param pvt: `PVT` to evaluate against - `bores.blackoil.
        fluid.BlackOil.pvt`.
    :param salinity: Optional shape `(n_cells,)` water salinity (ppm NaCl).
        `None` uses each table's own default salinity throughout.
    :param out: Previous `PVTCache` to overwrite in place, or `None` to
        allocate a new one.
    :param dtype: Output array dtype for a newly allocated cache.
        `bores.precision.get_compute_dtype()` if not given.
    :param vaporized_oil_ratio: Optional shape `(n_cells,)` current `Rv`, the
        wet-gas counterpart of `solution_gas_oil_ratio`: authoritative for
        undersaturated gas, capped at `Rv_sat(P, T)` for saturated gas. Gas
        `Bg`, `mu_g`, density and their derivatives are evaluated at it. `None`
        treats all gas as saturated (the dew-curve values). Ignored by dry-gas tables.
    :param freeze_saturation_pressure: `False` (default): the saturation pressure follows the
        cell's own `Rs` (`Pb(Rs, T)`) and `Rv` (`Pdew(Rv, T)`), which are primary variables
        while undersaturated, so the `dBo/dRs`-style derivatives are filled in. `True`: the
        saturation pressures are held at `frozen_bubble_point_pressure` and
        `frozen_dew_point_pressure`; an undersaturated cell then keeps the `Rs`/`Rv` of its
        frozen saturation pressure, `solution_gas_oil_ratio` and `vaporized_oil_ratio` are
        ignored, and the `Rs`/`Rv` derivatives are `NaN` (they are not variables).
    :param frozen_bubble_point_pressure: Shape `(n_cells,)` bubble-point pressure to hold when
        `freeze_saturation_pressure`; required then if there is an oil table. See
        `compute_saturation_pressures`.
    :param frozen_dew_point_pressure: Shape `(n_cells,)` dew-point pressure to hold when
        `freeze_saturation_pressure`. Without it the gas is treated as saturated (or dry).
    :param gas_solubility_in_water: Shape `(n_cells,)` `Rsw` of the water, the gas dissolved in
        it. Water whose table swells with dissolved gas takes up more volume and is denser with
        it, and `dbw_drsw` and `dρw_drsw` are filled. Without it the water is gas-free.
    :param reference_phase: The phase `pressure` belongs to. Oil if any region has an oil table,
        and water otherwise, when not given.
    :param oil_water_capillary_pressure: Shape `(n_cells,)` `Pcow`, e.g.
        `SatFuncCache.oil_water_capillary_pressure`. Used with an oil reference.
    :param gas_oil_capillary_pressure: Shape `(n_cells,)` `Pcgo`. Used with an oil reference.
    :param gas_water_capillary_pressure: Shape `(n_cells,)` `Pcgw`. Used with a water reference.
    :param capillary_effects_enabled: Whether capillary pressure separates the phase pressures.
        If `False`, every phase is evaluated at `pressure`.
    :param oil_is_saturated: Shape `(n_cells,)` regime of the oil, `True` for saturated. By default
        the regime is decided here from `solution_gas_oil_ratio` and the pressure. A solver whose
        iterate may carry `Rs` above `Rs_sat(P)` before its variables are switched imposes it
        instead: saturated cells are evaluated on the bubble curve at `P` (their `Rs` is read
        only to be finite), undersaturated cells on their own branch at the `Rs` given, even past
        the curve, where the branch is extrapolated with its own slope.
    :param gas_is_saturated: The same for the gas and `vaporized_oil_ratio`, on the dew curve.
    :param water_is_saturated: The same for the water and `gas_solubility_in_water`. A saturated
        water cell dissolves `Rsw_sat(P_w)` from the gas table, so a gas table is needed in its
        region, and `gas_solubility_in_water` only for the undersaturated ones.
    :param reset_cache: Whether `out` is filled with `NaN` first. Turn it off to evaluate some
        cells again (those `pvt_region_groups` names) and keep the rest of `out` as it is.
    :param phases: The phases to evaluate, `None` for all. The fields of the others are left as
        they are, which is for evaluating some cells again with `reset_cache` off.
    :param solution_gor_ceiling: Shape `(n_cells,)` the most `Rs` a cell may have, infinite for no
        limit. Needs `oil_is_saturated`. A saturated cell whose saturated `Rs` is above its ceiling
        is evaluated as an undersaturated oil at the ceiling, with no `Rs` change with pressure,
        which is what a limit on the rise of `Rs` (`DRSDT`) makes of it.
    :param vaporized_oil_ratio_ceiling: The same for `Rv` (`DRVDT`) and the gas. Needs
        `gas_is_saturated` and `vaporized_oil_ratio`.
    :param diagnostics: Whether to evaluate and store the fields of `DIAGNOSTIC_FIELDS`, which the
        solver does not read (compressibilities, `z`, bubble and dew points). `None`, the default,
        follows the cache: a new cache has them, and `out` is filled as it was built. `False` with
        an `out` that holds them leaves them as they are, and `True` needs an `out` that has them.
    :param switching_only: Evaluate only what the variable switching reads: the saturated `Rs`, `Rv`,
        `Rsw` and `Rvw` curves and the formation volume factors, in the same regime and under the same
        ceilings as a full evaluation. Everything else (viscosities, densities, derivatives,
        diagnostics) is left `NaN`, so a read of it by mistake shows.
    :param pvt_region_groups: The cells grouped by `pvt_region` (as `group_cells_by_region` builds
        it with `saturation_region=pvt_region`), built once per run. Without it the regions are
        searched for on every call.
    :param vaporized_water_ratio: Optional shape `(n_cells,)` `Rvw`, the water the gas carries as
        vapor, `NaN` where the gas is saturated with water. Read by the water vapor pass of a
        region whose gas has `PVTGW` tables beside oil; every gas is saturated with water without
        it.
    :param ceiling_tolerance: How far a saturated ratio must be above its ceiling for the ceiling
        to bind. A ratio that has exactly reached the curve is still on the curve, whose properties
        are those of the saturated tables, which differ a little from the undersaturated tables at
        the same ratio. Defaults to `c.PVT_CEILING_TOLERANCE`.
    :return: The populated `PVTCache` - `out` itself if given, otherwise a
        newly allocated one. Always returned, never `None`.
    :raises ValueError: If `out` is given but sized for a different cell
        count than `pressure`, if `freeze_saturation_pressure` is set without
        `frozen_bubble_point_pressure` for a region with an oil table, if a regime is imposed
        together with `freeze_saturation_pressure`, or if an undersaturated water cell has no
        `gas_solubility_in_water`.
    """
    if ceiling_tolerance is None:
        ceiling_tolerance = c.PVT_CEILING_TOLERANCE
    imposed_regime = any(
        regime is not None for regime in (oil_is_saturated, gas_is_saturated, water_is_saturated)
    )
    if imposed_regime and freeze_saturation_pressure:
        raise ValueError(
            "A regime cannot be imposed with `freeze_saturation_pressure`: the frozen "
            "saturation pressures already decide it."
        )
    n_cells = len(pressure)
    if out is not None:
        if len(out.oil_formation_volume_factor) != n_cells:
            raise ValueError(
                f"`out` was allocated for "
                f"{len(out.oil_formation_volume_factor)} cells; "
                f"`pressure` has {n_cells}."
            )
        cache = out
        if reset_cache:
            for name in CACHE_NAN_FIELDS:
                array = getattr(cache, name)
                if array is not None:
                    array.fill(np.nan)
            cache.is_saturated.fill(False)
            for name in WATER_VAPOR_FIELDS:
                getattr(cache, name).fill(np.nan)
    else:
        dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
        cache = make_new_cache(
            n_cells,
            dtype=dtype,
            water_vapor=has_water_vapor(pvt=pvt, regions=np.unique(pvt_region)),
        )

    # The fields for reporting are evaluated only if asked for, and the cache holds them
    holds_diagnostics = cache.oil_compressibility is not None
    if diagnostics and not holds_diagnostics:
        raise ValueError(
            "`diagnostics` needs a cache built with them: `make_new_cache(..., diagnostics=True)`."
        )

    diagnostics = holds_diagnostics if diagnostics is None else diagnostics
    if switching_only:
        diagnostics = False
    has_capillary_pressure = capillary_effects_enabled and any(
        array is not None
        for array in (
            oil_water_capillary_pressure,
            gas_oil_capillary_pressure,
            gas_water_capillary_pressure,
        )
    )
    if has_capillary_pressure and reference_phase is None:
        reference_phase = FluidPhase.OIL if pvt.has_oil else FluidPhase.WATER

    cache.pvt_region[:] = pvt_region
    if pvt_region_groups is None:
        groups = [(region, pvt_region == region) for region in np.unique(pvt_region)]
    else:
        # A single group holds every cell, and `slice(None)` then reads and writes whole arrays
        groups = [
            (region, slice(None) if cells is None else cells)
            for region, cells in zip(
                pvt_region_groups.saturation_regions, pvt_region_groups.cell_indices, strict=True
            )
        ]

    run_oil = phases is None or FluidPhase.OIL in phases
    run_water = phases is None or FluidPhase.WATER in phases
    run_gas = phases is None or FluidPhase.GAS in phases

    # The compiled passes read what the solver imposes (regimes) and write the cache directly, so
    # they stand in for the general path wherever the saturation pressures are not frozen and no
    # diagnostic is asked for
    fuse = not freeze_saturation_pressure and not diagnostics
    water_pressure_all = gas_pressure_all = pressure
    vapor_pass = run_gas and has_water_vapor(pvt=pvt, regions=(region for region, _ in groups))
    if (fuse or vapor_pass) and has_capillary_pressure:
        water_pressure_all, _, gas_pressure_all = compute_phase_pressures(
            pressure=pressure,  # type: ignore[arg-type]
            reference_phase=typing.cast("FluidPhase", reference_phase),
            oil_water_capillary_pressure=oil_water_capillary_pressure,  # type: ignore[arg-type]
            gas_oil_capillary_pressure=gas_oil_capillary_pressure,  # type: ignore[arg-type]
            gas_water_capillary_pressure=gas_water_capillary_pressure,  # type: ignore[arg-type]
        )

    for region, mask in groups:
        tables = pvt[int(region)].tables
        fused = (
            evaluate_fused_phases(
                cache=cache,
                tables=tables,
                cells=mask,
                pressure=pressure,
                water_pressure=water_pressure_all,
                gas_pressure=gas_pressure_all,
                temperature=temperature,
                solution_gas_oil_ratio=solution_gas_oil_ratio,
                vaporized_oil_ratio=vaporized_oil_ratio,
                oil_is_saturated=oil_is_saturated,
                gas_is_saturated=gas_is_saturated,
                gas_solubility_in_water=gas_solubility_in_water,
                water_is_saturated=water_is_saturated,
                solution_gor_ceiling=solution_gor_ceiling,
                vaporized_oil_ratio_ceiling=vaporized_oil_ratio_ceiling,
                phases=(run_oil, run_water, run_gas),
                switching_only=switching_only,
                ceiling_tolerance=ceiling_tolerance,  # type: ignore[arg-type]
            )
            if fuse
            else frozenset()
        )
        evaluate_oil = run_oil and FluidPhase.OIL not in fused
        evaluate_water = run_water and FluidPhase.WATER not in fused
        evaluate_gas = run_gas and FluidPhase.GAS not in fused
        if not (evaluate_oil or evaluate_water or evaluate_gas):
            if vapor_pass:
                apply_region_water_vapor(
                    cache=cache,
                    tables=tables,
                    cells=mask,
                    gas_pressure=gas_pressure_all,
                    vaporized_water_ratio=vaporized_water_ratio,
                    switching_only=switching_only,
                )
            continue

        p = pressure[mask]
        p_water = p_gas = p
        if has_capillary_pressure:
            p_water, _, p_gas = compute_phase_pressures(
                pressure=p,  # type: ignore[arg-type]
                reference_phase=typing.cast("FluidPhase", reference_phase),
                oil_water_capillary_pressure=(  # type: ignore[arg-type]
                    oil_water_capillary_pressure[mask]
                    if oil_water_capillary_pressure is not None
                    else None
                ),
                gas_oil_capillary_pressure=(  # type: ignore[arg-type]
                    gas_oil_capillary_pressure[mask]
                    if gas_oil_capillary_pressure is not None
                    else None
                ),
                gas_water_capillary_pressure=(  # type: ignore[arg-type]
                    gas_water_capillary_pressure[mask]
                    if gas_water_capillary_pressure is not None
                    else None
                ),
            )
        t = temperature[mask]
        solution_gor_estimate = solution_gas_oil_ratio[mask]
        s = salinity[mask] if salinity is not None else None

        oil = tables.oil
        if evaluate_oil and oil is not None:
            oil_regime = None
            capped_oil = None
            saturated_solution_gor = None
            if freeze_saturation_pressure:
                if frozen_bubble_point_pressure is None:
                    raise ValueError(
                        "`frozen_bubble_point_pressure` is required when "
                        "`freeze_saturation_pressure` is set."
                    )
                # The oil keeps the `Rs` of its frozen bubble point while undersaturated, which
                # the tables derive from the bubble point when no `Rs` is given.
                bubble_point = frozen_bubble_point_pressure[mask]
                solution_gor_estimate = None  # type: ignore[assignment]
                cache.is_saturated[mask] = p <= bubble_point
            else:
                if oil_is_saturated is not None:
                    oil_regime = oil_is_saturated[mask]
                    if solution_gor_ceiling is not None:
                        saturated_solution_gor = oil.query("solution_gor", p, t)
                        if saturated_solution_gor is not None:
                            ceiling = solution_gor_ceiling[mask]
                            capped_oil = oil_regime & (
                                saturated_solution_gor
                                > ceiling * (1.0 + ceiling_tolerance) + ceiling_tolerance  # type: ignore[operator]
                            )
                            if capped_oil.any():
                                oil_regime = oil_regime & ~capped_oil
                                solution_gor_estimate = np.where(
                                    capped_oil, ceiling, solution_gor_estimate
                                )
                            else:
                                capped_oil = None
                    cache.is_saturated[mask] = oil_regime
                else:
                    is_saturated = oil.is_saturated(p, t, solution_gor=solution_gor_estimate)
                    if is_saturated is not None:
                        cache.is_saturated[mask] = np.atleast_1d(is_saturated)

                bubble_point = oil.bubble_point_pressure(
                    temperature=t, solution_gor=solution_gor_estimate
                )

            cache.oil_formation_volume_factor[mask] = oil.formation_volume_factor(  # type: ignore[arg-type]
                p,
                t,
                solution_gor=solution_gor_estimate,
                bubble_point_pressure=bubble_point,
                saturated=oil_regime,
            )
            if not switching_only:
                cache.dbo_dp[mask] = oil.db_dp(  # type: ignore[arg-type]
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )
                cache.oil_viscosity[mask] = oil.viscosity(  # type: ignore[arg-type]
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )
                cache.dμo_dp[mask] = oil.dμ_dp(  # type: ignore[arg-type]
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )
                cache.oil_density[mask] = oil.density(  # type: ignore[arg-type]
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )
                cache.dρo_dp[mask] = oil.dρ_dp(  # type: ignore[arg-type]
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )

            if diagnostics:
                compressibility = oil.compressibility(
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )
                if compressibility is not None:
                    cache.oil_compressibility[mask] = compressibility  # type: ignore[index]

            if not switching_only:
                solution_gor = oil.solution_gas_to_oil_ratio(
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )
                if solution_gor is not None:
                    if oil_regime is not None:
                        # An undersaturated cell keeps the `Rs` it was given, not a re-read of it
                        solution_gor = np.where(oil_regime, solution_gor, solution_gor_estimate)  # type: ignore[arg-type]
                    cache.solution_gas_oil_ratio[mask] = solution_gor

            if saturated_solution_gor is None:
                saturated_solution_gor = oil.query("solution_gor", p, t)
            if saturated_solution_gor is not None:
                cache.saturated_solution_gas_oil_ratio[mask] = saturated_solution_gor

            if not switching_only:
                solution_gor_dp = oil.drs_dp(
                    p,
                    t,
                    solution_gor=solution_gor_estimate,
                    bubble_point_pressure=bubble_point,
                    saturated=oil_regime,
                )
                if solution_gor_dp is not None:
                    cache.drs_dp[mask] = solution_gor_dp
                if capped_oil is not None:
                    # A capped cell's `Rs` does not move with pressure
                    cache.drs_dp[mask] = np.where(capped_oil, 0.0, cache.drs_dp[mask])

            if diagnostics and bubble_point is not None:
                if oil_regime is not None:
                    # The bubble point of a saturated cell is its own pressure
                    bubble_point = np.where(oil_regime, p, bubble_point)
                cache.bubble_point_pressure[mask] = bubble_point  # type: ignore[index]

            if not freeze_saturation_pressure and not switching_only:
                assert solution_gor_estimate is not None
                bubble_point_drs = oil.dpb_drs(solution_gor_estimate, t) if diagnostics else None
                if bubble_point_drs is not None:
                    cache.dpb_drs[mask] = bubble_point_drs  # type: ignore[index]
                # Undersaturated cells carry `Rs` as a primary variable: `NaN` for saturated ones
                for field, derivative in (
                    (cache.dbo_drs, oil.db_drs),
                    (cache.dμo_drs, oil.dμ_drs),
                    (cache.dρo_drs, oil.dρ_drs),
                ):
                    state_derivative = derivative(  # type: ignore[var-annotated]
                        p,
                        t,
                        solution_gor_estimate,  # type: ignore[arg-type]
                        saturated=oil_regime,
                    )
                    if state_derivative is not None:
                        field[mask] = state_derivative
        elif evaluate_oil:
            # A region with no oil holds inert oil properties, so that nothing built from them
            # (mobility, transmissibility) turns a zero oil saturation into `NaN`. The oil has no
            # volume (`Bo = 1`), no mass (`ρo = 0`) and no flow (`μo = 1` with a zero relative
            # permeability), and it is saturated by convention, so the bubble point is the pressure.
            cache.oil_formation_volume_factor[mask] = 1.0
            cache.oil_viscosity[mask] = 1.0
            cache.oil_density[mask] = 0.0
            if diagnostics:
                cache.bubble_point_pressure[mask] = p  # type: ignore[index]
            cache.is_saturated[mask] = True
            cache.dbo_dp[mask] = 0.0
            cache.dμo_dp[mask] = 0.0
            cache.dρo_dp[mask] = 0.0
            cache.dbo_drs[mask] = 0.0
            cache.dμo_drs[mask] = 0.0
            cache.dρo_drs[mask] = 0.0
            cache.solution_gas_oil_ratio[mask] = 0.0
            cache.saturated_solution_gas_oil_ratio[mask] = 0.0
            cache.drs_dp[mask] = 0.0
            if diagnostics:
                cache.oil_compressibility[mask] = 0.0  # type: ignore[index]
                cache.dpb_drs[mask] = 0.0  # type: ignore[index]

        water = tables.water
        if evaluate_water and water is not None:
            # Water holding dissolved gas swells, when its table says by how much
            dissolved_gas = (
                typing.cast(CellArray, gas_solubility_in_water[mask])
                if gas_solubility_in_water is not None
                else None
            )
            water_regime = water_is_saturated[mask] if water_is_saturated is not None else None
            water_solubility_dp = None
            if water_regime is not None and tables.gas is not None:
                # Saturated water holds the most gas it can, which the gas table gives
                solubility_limit = tables.gas.solubility_in_water(p_water, t, salinity=s)
                if solubility_limit is not None:
                    if dissolved_gas is None:
                        if not np.all(water_regime):
                            raise ValueError(
                                "`gas_solubility_in_water` is required for undersaturated water."
                            )
                        dissolved_gas = np.asarray(solubility_limit)
                    else:
                        dissolved_gas = np.where(water_regime, solubility_limit, dissolved_gas)
                    water_solubility_dp = (
                        None if switching_only else tables.gas.drsw_dp(p_water, t, salinity=s)
                    )

            cache.water_formation_volume_factor[mask] = water.formation_volume_factor(  # type: ignore[arg-type]
                p_water, t, salinity=s, dissolved_gas_ratio=dissolved_gas
            )
            if not switching_only:
                cache.dbw_dp[mask] = water.db_dp(  # type: ignore[arg-type]
                    p_water, t, salinity=s, dissolved_gas_ratio=dissolved_gas
                )
                cache.water_viscosity[mask] = water.viscosity(p_water, t, salinity=s)  # type: ignore[arg-type]
                cache.dμw_dp[mask] = water.dμ_dp(p_water, t, salinity=s)  # type: ignore[arg-type]
                cache.water_density[mask] = water.density(  # type: ignore[arg-type]
                    p_water, t, salinity=s, dissolved_gas_ratio=dissolved_gas
                )
                cache.dρw_dp[mask] = water.dρ_dp(  # type: ignore[arg-type]
                    p_water, t, salinity=s, dissolved_gas_ratio=dissolved_gas
                )
                compressibility = (
                    water.compressibility(p_water, t, salinity=s) if diagnostics else None
                )
                if compressibility is not None:
                    cache.water_compressibility[mask] = compressibility  # type: ignore[index]
            if dissolved_gas is not None and not switching_only:
                water_fvf_drsw = water.db_drsw(p_water, t)
                if water_fvf_drsw is not None:
                    cache.dbw_drsw[mask] = water_fvf_drsw

                water_density_drsw = water.dρ_drsw(  # type: ignore[arg-type]
                    p_water, t, salinity=s, dissolved_gas_ratio=dissolved_gas
                )
                if water_density_drsw is not None:
                    cache.dρw_drsw[mask] = water_density_drsw
                if water_regime is not None:
                    # A saturated cell moves along the solubility curve: add the change of the
                    # dissolved gas to the derivatives at constant `Rsw`, and leave no `Rsw`
                    # derivative, because `Rsw` is not independent there
                    if water_solubility_dp is not None:
                        for pressure_derivative, state_derivative in (
                            (cache.dbw_dp, water_fvf_drsw),
                            (cache.dρw_dp, water_density_drsw),
                        ):
                            if state_derivative is not None:
                                pressure_derivative[mask] += np.where(
                                    water_regime,
                                    np.asarray(state_derivative) * np.asarray(water_solubility_dp),
                                    0.0,
                                )
                    cache.dbw_drsw[mask] = np.where(water_regime, np.nan, cache.dbw_drsw[mask])
                    cache.dρw_drsw[mask] = np.where(water_regime, np.nan, cache.dρw_drsw[mask])
        elif evaluate_water:
            # A region with no water table holds inert water, as one with no oil table holds inert
            # oil: no volume (`Bw = 1`), no mass (`ρw = 0`) and no flow (`μw = 1` with a zero
            # relative permeability), so a zero water saturation does not turn into `NaN`.
            for name, value in INERT_WATER.items():
                if diagnostics or name not in DIAGNOSTIC_FIELDS:
                    getattr(cache, name)[mask] = value

        gas = tables.gas
        if evaluate_gas and gas is not None:
            rv_state: CellArray | None
            if freeze_saturation_pressure:
                # An undersaturated gas keeps the `Rv` of its frozen dew point
                rv_state = (
                    gas.vaporized_oil_gas_ratio(frozen_dew_point_pressure[mask], t)  # type: ignore[assignment]
                    if frozen_dew_point_pressure is not None
                    else None
                )
            else:
                rv_state = (
                    typing.cast(CellArray, vaporized_oil_ratio[mask])
                    if vaporized_oil_ratio is not None
                    else None
                )

            gas_regime = gas_is_saturated[mask] if gas_is_saturated is not None else None
            saturated_rv = gas.vaporized_oil_gas_ratio(p_gas, t)
            capped_gas = None
            if (
                gas_regime is not None
                and vaporized_oil_ratio_ceiling is not None
                and rv_state is not None
                and saturated_rv is not None
            ):
                ceiling = vaporized_oil_ratio_ceiling[mask]
                capped_gas = gas_regime & (
                    saturated_rv > ceiling * (1.0 + ceiling_tolerance) + ceiling_tolerance  # type: ignore[operator]
                )
                if capped_gas.any():
                    gas_regime = gas_regime & ~capped_gas
                    rv_state = np.where(capped_gas, ceiling, rv_state)  # type: ignore[assignment]
                else:
                    capped_gas = None
            if (
                gas_regime is not None
                and rv_state is None
                and not np.all(gas_regime)
                and gas.has("undersaturated_formation_volume_factor")
            ):
                raise ValueError("`vaporized_oil_ratio` is required for undersaturated gas.")
            cache.gas_formation_volume_factor[mask] = gas.formation_volume_factor(  # type: ignore[arg-type]
                p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime
            )
            if not switching_only:
                cache.dbg_dp[mask] = gas.db_dp(  # type: ignore[arg-type]
                    p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime
                )
                cache.gas_viscosity[mask] = gas.viscosity(  # type: ignore[arg-type]
                    p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime
                )
                cache.dμg_dp[mask] = gas.dμ_dp(  # type: ignore[arg-type]
                    p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime
                )
                cache.gas_density[mask] = gas.density(  # type: ignore[arg-type]
                    p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime
                )
                cache.dρg_dp[mask] = gas.dρ_dp(  # type: ignore[arg-type]
                    p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime
                )

            if diagnostics:
                compressibility = gas.compressibility(
                    p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime
                )
                if compressibility is not None:
                    cache.gas_compressibility[mask] = compressibility  # type: ignore[index]

                z = gas.compressibility_factor(p_gas, t)
                if z is not None:
                    cache.gas_compressibility_factor[mask] = z  # type: ignore[index]
                z_dp = gas.dz_dp(p_gas, t)
                if z_dp is not None:
                    cache.dz_dp[mask] = z_dp  # type: ignore[index]

            if saturated_rv is not None:
                cache.saturated_vaporized_oil_gas_ratio[mask] = saturated_rv

            if not switching_only:
                if gas_regime is not None and rv_state is not None and saturated_rv is not None:
                    # An undersaturated cell keeps the `Rv` it was given, even past the curve
                    vaporized_oil_gas_ratio = np.where(gas_regime, saturated_rv, rv_state)  # type: ignore[arg-type]
                else:
                    vaporized_oil_gas_ratio = (
                        gas.vaporized_oil_gas_ratio(p_gas, t, vaporized_oil_ratio=rv_state)
                        if rv_state is not None
                        else saturated_rv
                    )
                if vaporized_oil_gas_ratio is not None:
                    cache.vaporized_oil_gas_ratio[mask] = vaporized_oil_gas_ratio

                drv_dp = gas.drv_dp(p_gas, t, vaporized_oil_ratio=rv_state, saturated=gas_regime)
                if drv_dp is not None:
                    cache.drv_dp[mask] = drv_dp
                if capped_gas is not None:
                    # A capped cell's `Rv` does not move with pressure
                    cache.drv_dp[mask] = np.where(capped_gas, 0.0, cache.drv_dp[mask])

            if diagnostics:
                # A 2-D `Pdew(Rv, T)` table needs the gas's Rv: its own when given, else the
                # saturated Rv at (P, T), whose dew point is the cell's pressure.
                dew_point = gas.dew_point_pressure(
                    t, vaporized_oil_ratio=rv_state if rv_state is not None else saturated_rv
                )
                if dew_point is not None:
                    if gas_regime is not None:
                        # The dew point of a saturated cell is its own pressure
                        dew_point = np.where(gas_regime, p_gas, dew_point)
                    cache.dew_point_pressure[mask] = dew_point  # type: ignore[index]

            if not freeze_saturation_pressure and rv_state is not None and not switching_only:
                for gas_field, gas_derivative in (
                    (cache.dbg_drv, gas.db_drv),
                    (cache.dμg_drv, gas.dμ_drv),
                    (cache.dρg_drv, gas.dρ_drv),
                ):
                    gas_state_derivative = gas_derivative(  # type: ignore[var-annotated]
                        p_gas,
                        t,
                        rv_state,  # type: ignore[arg-type]
                        saturated=gas_regime,
                    )
                    if gas_state_derivative is not None:
                        gas_field[mask] = gas_state_derivative

            solubility = gas.solubility_in_water(p_water, t, salinity=s)
            if solubility is not None:
                cache.water_gas_solubility_ratio[mask] = solubility

            vaporized_water = gas.vaporized_water_gas_ratio(p_gas, t)
            if vaporized_water is not None:
                cache.vaporized_water_gas_ratio[mask] = vaporized_water

            if not switching_only:
                solubility_dp = gas.drsw_dp(p_water, t, salinity=s)
                if solubility_dp is not None:
                    cache.drsw_dp[mask] = solubility_dp

                if vaporized_water is not None:
                    cache.drvw_dp[mask] = gas.drvw_dp(p_gas, t)  # type: ignore[assignment]
        elif evaluate_gas:
            # A region with no gas table holds inert gas: no volume (`Bg = 1`), no mass
            # (`ρg = 0`), no flow (`μg = 1` with a zero relative permeability) and no vaporized
            # oil. Its dew point is the pressure, as the saturation pressure of the inert oil is.
            for name, value in INERT_GAS.items():
                if diagnostics or name not in DIAGNOSTIC_FIELDS:
                    getattr(cache, name)[mask] = value
            if diagnostics:
                cache.dew_point_pressure[mask] = p_gas  # type: ignore[index]

        if vapor_pass:
            apply_region_water_vapor(
                cache=cache,
                tables=tables,
                cells=mask,
                gas_pressure=gas_pressure_all,
                vaporized_water_ratio=vaporized_water_ratio,
                switching_only=switching_only,
            )

    return cache


def compute_saturation_pressures(
    temperature: CellArray,
    solution_gas_oil_ratio: CellArray,
    pvt_region: npt.NDArray[np.integer],
    pvt: PVT,
    vaporized_oil_ratio: CellArray | None = None,
    dtype: npt.DTypeLike | None = None,
) -> tuple[CellArray, CellArray]:
    """
    Returns bubble-point and dew-point pressure of every cell at the given state, for use as the
    frozen saturation pressures of `compute_pvt_cache(freeze_saturation_pressure=True)`.

    Evaluate it once at the initial state. The bubble point is `Pb(Rs, T)` from the cell's
    own `Rs`; the dew point is `Pdew(Rv, T)` from its own `Rv`.

    :param temperature: Shape `(n_cells,)` cell temperature.
    :param solution_gas_oil_ratio: Shape `(n_cells,)` `Rs`.
    :param pvt_region: Shape `(n_cells,)` 1-based PVTNUM per cell.
    :param pvt: `PVT` to evaluate against.
    :param vaporized_oil_ratio: Optional shape `(n_cells,)` `Rv`. Without it there is no dew
        point (`NaN`).
    :param dtype: Output dtype. `bores.precision.get_compute_dtype()` if not given.
    :return: Two-tuple of the bubble-point and dew-point pressure arrays, `NaN` where a cell
        has no such pressure (no oil or gas table, or no saturation-pressure table).
    """
    dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
    n_cells = len(temperature)
    bubble_point = np.full(n_cells, np.nan, dtype=dtype)
    dew_point = np.full(n_cells, np.nan, dtype=dtype)
    for region in np.unique(pvt_region):
        mask = pvt_region == region
        tables = pvt.region(region).tables
        t = temperature[mask]
        if tables.oil is not None:
            pb = tables.oil.bubble_point_pressure(  # type: ignore[var-annotated]
                temperature=t, solution_gor=solution_gas_oil_ratio[mask]
            )
            if pb is not None:
                bubble_point[mask] = pb

        if tables.gas is not None and vaporized_oil_ratio is not None:
            pdew = tables.gas.dew_point_pressure(  # type: ignore[var-annotated]
                t, vaporized_oil_ratio=vaporized_oil_ratio[mask]
            )
            if pdew is not None:
                dew_point[mask] = pdew
    return bubble_point, dew_point
