"""
Composed physics property cache for black-oil simulation.

Bundles `PVTCache`, `SatFuncCache`, and `MobilityCache`.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.blackoil.caches.mobility import MobilityCache, compute_mobility_cache
from bores.blackoil.caches.pvt import (
    PVTCache,
    compute_pvt_cache,
    has_water_vapor,
    make_new_cache,
)
from bores.blackoil.caches.satfunc import SatFuncCache, compute_satfunc_cache
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.satfunc.scaling.endpoints import GroupedEndpoints
from bores.precision import get_compute_dtype
from bores.reservoir.regions import RegionGroups
from bores.reservoir.state import Hysteresis
from bores.reservoir.workspace import HysteresisWorkspace
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    FluidPhase,
    IntCellArray,
    NumberArray,
    OneDimension,
)

__all__ = ["PhysicsCache", "compute_physics_cache"]


class PhysicsCache(typing.NamedTuple):
    """
    Every per-cell physics property a black-oil cell update needs, for one
    point in the simulation: PVT properties, saturation-function properties,
    and the phase mobilities/fractional-flows derived from both.
    """

    pvt: PVTCache
    """This cell state's PVT properties."""

    satfunc: SatFuncCache
    """This cell state's saturation-function properties."""

    mobility: MobilityCache | None
    """
    Phase mobilities/fractional-flows derived from `pvt` and `satfunc`. `None` unless the cache
    was built with `diagnostics`: the solver builds its own and never reads this.
    """


def compute_physics_cache(
    pressure: CellArray,
    temperature: CellArray,
    solution_gas_oil_ratio: CellArray,
    water_saturation: CellArray,
    oil_saturation: CellArray,
    gas_saturation: CellArray,
    pvt_region: IntCellArray,
    saturation_region: IntCellArray,
    fluid: BlackOil,
    salinity: CellArray | None = None,
    vaporized_oil_ratio: CellArray | None = None,
    hysteresis: Hysteresis | HysteresisWorkspace | None = None,
    region_groups: RegionGroups | None = None,
    imbibition_region: IntCellArray | None = None,
    endpoints: GroupedEndpoints | None = None,
    leverett_rock: tuple[dict[str, NumberArray[OneDimension]] | None, ...] | None = None,
    freeze_saturation_pressure: Boolean = False,
    frozen_bubble_point_pressure: CellArray | None = None,
    frozen_dew_point_pressure: CellArray | None = None,
    gas_solubility_in_water: CellArray | None = None,
    reference_phase: FluidPhase | None = None,
    capillary_effects_enabled: Boolean = True,
    oil_is_saturated: BooleanCellArray | None = None,
    gas_is_saturated: BooleanCellArray | None = None,
    water_is_saturated: BooleanCellArray | None = None,
    pvt_region_groups: RegionGroups | None = None,
    vaporized_water_ratio: CellArray | None = None,
    out: PhysicsCache | None = None,
    dtype: npt.DTypeLike = None,
    diagnostics: Boolean = False,
) -> PhysicsCache:
    """
    Builds (or refresh, in place) a `PhysicsCache` from the current cell
    state: `compute_satfunc_cache` and then `compute_pvt_cache`, which uses the capillary
    pressures of the first to find each phase's own pressure, then
    `compute_mobility_cache` from their two outputs - one call in place of
    wiring all three yourself.

    **Reuse**: pass a previous call's returned `PhysicsCache` as `out` to
    overwrite its three sub-caches' arrays in place - each sub-cache is
    forwarded to its own compute function as that function's own `out`, so
    no sub-cache is ever reallocated across calls. The return value is
    `out` itself in that case, same convention as every other cache in this
    package.

    :param pressure: Shape `(n_cells,)` current cell pressure.
    :param temperature: Shape `(n_cells,)` current cell temperature.
    :param solution_gas_oil_ratio: Shape `(n_cells,)` current `Rs`
        estimate. Forwarded to `compute_pvt_cache` - see that function's
        docstring for the saturated/undersaturated distinction.
    :param water_saturation: Shape `(n_cells,)` current `Sw`.
    :param oil_saturation: Shape `(n_cells,)` current `So`.
    :param gas_saturation: Shape `(n_cells,)` current `Sg`.
    :param pvt_region: Shape `(n_cells,)` 1-based PVTNUM per cell.
    :param saturation_region: Shape `(n_cells,)` 1-based SATNUM per cell.
    :param fluid: `BlackOil` supplying both `pvt` and `satfunc` region tables.
    :param salinity: Optional shape `(n_cells,)` water salinity (ppm NaCl).
        Forwarded to `compute_pvt_cache`.
    :param hysteresis: Optional current `ReservoirState.hysteresis`. If
        given, its six tracked fields are unpacked and forwarded to
        `compute_satfunc_cache`, enabling Killough/Land scanning-curve
        hysteresis for any saturation-function table that supports it.
        Tables that don't fall back to their normal drainage curves, same
        as when this isn't given at all.
    :param region_groups: Cells grouped by saturation region, built once for the run with
        `Regions.group_saturation_cells` and forwarded to `compute_satfunc_cache`. Built on
        every call from `saturation_region` when not given.
    :param leverett_rock: Each group's porosity and permeability where its capillary pressure
        depends on them, forwarded to `compute_satfunc_cache`.
    :param endpoints: End-points that scale each group's saturation functions, grouped as
        `region_groups` is. Forwarded to `compute_satfunc_cache`.
    :param imbibition_region: Per-cell `IMBNUM`, read only when `region_groups` is not given and
        `satfunc` has hysteresis. Forwarded to `compute_satfunc_cache`.
    :param diagnostics: Whether to build the mobility cache too, and the fields of the PVT cache
        that are for reporting (`DIAGNOSTIC_FIELDS`). The solver reads none of them.
    :param out: Previous `PhysicsCache` to overwrite in place, or `None` to
        allocate a new one.
    :param dtype: Output array dtype for any newly allocated sub-cache.
        `bores.precision.get_compute_dtype()` if not given. Ignored for a sub-cache
        supplied via `out` - that sub-cache keeps its existing dtype.
    :param vaporized_oil_ratio: Optional shape `(n_cells,)` current `Rv` of the
        gas (wet gas only). Forwarded to `compute_pvt_cache`.
    :param freeze_saturation_pressure: Hold the bubble and dew points at the frozen values
        rather than following the cell's own `Rs`/`Rv`. Forwarded to `compute_pvt_cache`,
        which describes both modes.
    :param frozen_bubble_point_pressure: Shape `(n_cells,)` bubble point to hold. Forwarded to
        `compute_pvt_cache`.
    :param frozen_dew_point_pressure: Shape `(n_cells,)` dew point to hold. Forwarded to
        `compute_pvt_cache`.
    :param gas_solubility_in_water: Shape `(n_cells,)` `Rsw` of the water, the gas dissolved in
        it. Forwarded to `compute_pvt_cache`.
    :param reference_phase: The phase `pressure` belongs to, `Phases.reference_phase`. Oil if the
        PVT tables have an oil table, and water otherwise, when not given.
    :param capillary_effects_enabled: Whether capillary pressure separates the phase pressures,
        which then set the pressure each phase's properties are evaluated at. If `False`, every
        phase is evaluated at `pressure`.
    :param oil_is_saturated: Imposed oil regime, `True` for saturated. See `compute_pvt_cache`.
    :param gas_is_saturated: Imposed gas regime. See `compute_pvt_cache`.
    :param water_is_saturated: Imposed water regime. See `compute_pvt_cache`.
    :param pvt_region_groups: Cells grouped by PVT region, built once. See `compute_pvt_cache`.
    :param vaporized_water_ratio: Shape `(n_cells,)` `Rvw` of the gas, `NaN` where it is saturated
        with water. See `compute_pvt_cache`.
    :return: The populated `PhysicsCache`. `out` itself if given, otherwise
        a newly allocated one. Always returned, never `None`.
    :raises ValueError: If `pressure`/`water_saturation` disagree on cell
        count, or a sub-cache inside `out` is sized for a different cell
        count - raised by that sub-cache's own compute function.
    """
    n_cells = len(pressure)
    if len(water_saturation) != n_cells:
        raise ValueError(
            f"`pressure` has {n_cells} cells; `water_saturation` has {len(water_saturation)}."
        )

    # The saturation functions come first because the capillary pressures they give set the
    # pressure of each phase, which the PVT properties are evaluated at.
    satfunc_cache = compute_satfunc_cache(
        water_saturation=water_saturation,
        oil_saturation=oil_saturation,
        gas_saturation=gas_saturation,
        saturation_region=saturation_region,
        satfunc=fluid.satfunc,
        max_water_saturation=hysteresis.max_water_saturation if hysteresis is not None else None,
        max_gas_saturation=hysteresis.max_gas_saturation if hysteresis is not None else None,
        min_water_saturation=hysteresis.min_water_saturation if hysteresis is not None else None,
        min_gas_saturation=hysteresis.min_gas_saturation if hysteresis is not None else None,
        water_imbibition_flag=(
            hysteresis.water_imbibition_flag if hysteresis is not None else None
        ),
        gas_imbibition_flag=hysteresis.gas_imbibition_flag if hysteresis is not None else None,
        water_reversal_saturation=(
            hysteresis.water_reversal_saturation if hysteresis is not None else None
        ),
        gas_reversal_saturation=(
            hysteresis.gas_reversal_saturation if hysteresis is not None else None
        ),
        region_groups=region_groups,
        imbibition_region=imbibition_region,
        endpoints=endpoints,
        leverett_rock=leverett_rock,
        out=out.satfunc if out is not None else None,
        dtype=dtype,
    )
    pvt_cache = compute_pvt_cache(
        pressure=pressure,
        temperature=temperature,
        solution_gas_oil_ratio=solution_gas_oil_ratio,
        pvt_region=pvt_region,
        pvt=fluid.pvt,
        salinity=salinity,
        out=(
            out.pvt
            if out is not None
            else make_new_cache(
                n_cells,
                dtype=np.dtype(dtype) if dtype is not None else get_compute_dtype(),
                diagnostics=diagnostics,
                water_vapor=has_water_vapor(pvt=fluid.pvt, regions=np.unique(pvt_region)),
            )
        ),
        dtype=dtype,
        vaporized_oil_ratio=vaporized_oil_ratio,
        vaporized_water_ratio=vaporized_water_ratio,
        freeze_saturation_pressure=freeze_saturation_pressure,
        frozen_bubble_point_pressure=frozen_bubble_point_pressure,
        frozen_dew_point_pressure=frozen_dew_point_pressure,
        gas_solubility_in_water=gas_solubility_in_water,
        reference_phase=reference_phase,
        oil_water_capillary_pressure=satfunc_cache.oil_water_capillary_pressure,
        gas_oil_capillary_pressure=satfunc_cache.gas_oil_capillary_pressure,
        gas_water_capillary_pressure=satfunc_cache.gas_water_capillary_pressure,
        capillary_effects_enabled=capillary_effects_enabled,
        oil_is_saturated=oil_is_saturated,
        gas_is_saturated=gas_is_saturated,
        water_is_saturated=water_is_saturated,
        pvt_region_groups=pvt_region_groups,
        diagnostics=diagnostics
        if out is None or out.pvt.oil_compressibility is not None
        else False,
    )
    mobility_cache = (
        compute_mobility_cache(
            pvt_cache=pvt_cache,
            satfunc_cache=satfunc_cache,
            out=out.mobility if out is not None else None,
            dtype=dtype,
        )
        if diagnostics
        else None
    )

    if out is not None:
        return (
            out
            if out.mobility is not None or mobility_cache is None
            else out._replace(mobility=mobility_cache)
        )
    return PhysicsCache(pvt=pvt_cache, satfunc=satfunc_cache, mobility=mobility_cache)
