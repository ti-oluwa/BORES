"""
Saturation-function (relative permeability / capillary pressure) property
cache for black-oil simulation.
"""

import typing

import numpy as np
import numpy.typing as npt

from bores.blackoil.satfunc.capillary_pressure.hysteresis.base import (
    HysteresisCapillaryPressureTable,
)
from bores.blackoil.satfunc.capillary_pressure.tables import CapillaryPressureTable
from bores.blackoil.satfunc.fused import FusedRequest
from bores.blackoil.satfunc.fused import evaluate as evaluate_fused
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.hysteresis.base import HysteresisRelPermTable
from bores.blackoil.satfunc.relperm.tables import RelativePermeabilityTable
from bores.blackoil.satfunc.scaling.endpoints import GroupedEndpoints
from bores.blackoil.satfunc.scaling.factories import is_scalable
from bores.precision import get_compute_dtype
from bores.reservoir.regions import RegionGroups, group_cells_by_region
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    IntCellArray,
    NumberArray,
    OneDimension,
)

__all__ = ["SatFuncCache", "compute_satfunc_cache"]


class SatFuncCache(typing.NamedTuple):
    """
    Per-cell relative permeabilities, capillary pressures, and their
    saturation derivatives. Every field is shape `(n_cells,)`.

    Relative permeability derivatives are the full nine-way cross set, e.g.
    `dkro_dsw` (`dkro/dsw`) is
    generally nonzero in a three-phase mixing-rule model, not just the three
    "own-saturation" diagonal terms so it's kept in full rather than reduced to
    whatever two-saturation primary-variable convention a solver ends up
    using, since that reduction is a solver-side decision this cache
    shouldn't presume.

    Capillary pressure derivatives are only the four combinations the
    underlying tables actually define (`Pcow` depends on `Sw`/`So`, `Pcgo` on
    `So`/`Sg`, not a full cross set like relative permeability).

    Capillary-pressure fields are zero for any region with no capillary
    pressure table (`SatFuncTables.capillary_pressure is None`): the phases of such a region
    share one pressure, which is also how the initial state treats it. They are not `NaN`,
    because the phase pressures, and with them every phase's PVT properties and potentials,
    are derived from them.
    """

    # Relative permeabilities
    water_relative_permeability: CellArray
    """Water relative permeability, krw."""
    oil_relative_permeability: CellArray
    """Oil relative permeability, kro."""
    gas_relative_permeability: CellArray
    """Gas relative permeability, krg."""

    # Relative permeability derivatives w.r.t. water saturation
    dkrw_dsw: CellArray
    """Derivative of water relative permeability w.r.t. water saturation, dkrw/dsw."""
    dkro_dsw: CellArray
    """Derivative of oil relative permeability w.r.t. water saturation, dkro/dsw."""
    dkrg_dsw: CellArray
    """Derivative of gas relative permeability w.r.t. water saturation, dkrg/dsw."""

    # ... w.r.t. oil saturation
    dkrw_dso: CellArray
    """Derivative of water relative permeability w.r.t. oil saturation, dkrw/dso."""
    dkro_dso: CellArray
    """Derivative of oil relative permeability w.r.t. oil saturation, dkro/dso."""
    dkrg_dso: CellArray
    """Derivative of gas relative permeability w.r.t. oil saturation, dkrg/dso."""

    # ... w.r.t. gas saturation
    dkrw_dsg: CellArray
    """Derivative of water relative permeability w.r.t. gas saturation, dkrw/dsg."""
    dkro_dsg: CellArray
    """Derivative of oil relative permeability w.r.t. gas saturation, dkro/dsg."""
    dkrg_dsg: CellArray
    """Derivative of gas relative permeability w.r.t. gas saturation, dkrg/dsg."""

    # Capillary pressures: Pcow = Po - Pw, Pcgo = Pg - Po, Pcgw = Pg - Pw
    oil_water_capillary_pressure: CellArray
    """Oil-water capillary pressure, Pcow = Po - Pw."""
    gas_oil_capillary_pressure: CellArray
    """Gas-oil capillary pressure, Pcgo = Pg - Po."""
    gas_water_capillary_pressure: CellArray
    """Gas-water capillary pressure, Pcgw = Pg - Pw, for a model with no oil. Zero otherwise."""

    # Capillary pressure derivatives
    dpcow_dsw: CellArray
    """Derivative of oil-water capillary pressure w.r.t. water saturation, dPcow/dsw."""
    dpcow_dso: CellArray
    """Derivative of oil-water capillary pressure w.r.t. oil saturation, dPcow/dso."""
    dpcgo_dso: CellArray
    """Derivative of gas-oil capillary pressure w.r.t. oil saturation, dPcgo/dso."""
    dpcgo_dsg: CellArray
    """Derivative of gas-oil capillary pressure w.r.t. gas saturation, dPcgo/dsg."""
    dpcgw_dsg: CellArray
    """Derivative of gas-water capillary pressure w.r.t. gas saturation, dPcgw/dsg."""

    saturation_region: IntCellArray
    """The 1-based SATNUM each cell was evaluated against."""


CACHE_NAN_FIELDS: tuple[str, ...] = tuple(
    name for name in SatFuncCache._fields if name != "saturation_region"
)

CAPILLARY_PRESSURE_FIELDS: tuple[str, ...] = (
    "oil_water_capillary_pressure",
    "gas_oil_capillary_pressure",
    "gas_water_capillary_pressure",
    "dpcow_dsw",
    "dpcow_dso",
    "dpcgo_dso",
    "dpcgo_dsg",
    "dpcgw_dsg",
)


def make_new_cache(n_cells: int, dtype: npt.DTypeLike) -> SatFuncCache:
    fields = {name: np.full(n_cells, np.nan, dtype=dtype) for name in CACHE_NAN_FIELDS}
    return SatFuncCache(
        **fields,
        saturation_region=np.zeros(n_cells, dtype=np.int32),
    )


def get_scaling_kwargs(
    *,
    table: RelativePermeabilityTable | CapillaryPressureTable,
    scaling_kwargs: dict[str, typing.Any],
    hysteresis_kwargs: dict[str, typing.Any],
) -> dict[str, typing.Any]:
    """
    Returns the keywords that scale a table to its cells' end-points: none for a table that is
    not scaled that way, the drainage end-points for a drainage table, and the imbibition ones
    too for a hysteresis table.

    :param table: The relative permeability or capillary pressure table about to be evaluated.
    :param scaling_kwargs: The drainage end-points and the axis buffers, or nothing.
    :param hysteresis_kwargs: The same with the imbibition end-points, or nothing.
    :returns: The keywords to evaluate `table` with.
    """
    if not scaling_kwargs or not is_scalable(table):
        return {}
    if isinstance(table, (HysteresisRelPermTable, HysteresisCapillaryPressureTable)):
        return hysteresis_kwargs
    return scaling_kwargs


def compute_satfunc_cache(
    water_saturation: CellArray,
    oil_saturation: CellArray,
    gas_saturation: CellArray,
    saturation_region: IntCellArray,
    satfunc: SatFunc,
    max_water_saturation: CellArray | None = None,
    max_gas_saturation: CellArray | None = None,
    min_water_saturation: CellArray | None = None,
    min_gas_saturation: CellArray | None = None,
    water_imbibition_flag: BooleanCellArray | None = None,
    gas_imbibition_flag: BooleanCellArray | None = None,
    water_reversal_saturation: CellArray | None = None,
    gas_reversal_saturation: CellArray | None = None,
    region_groups: RegionGroups | None = None,
    imbibition_region: IntCellArray | None = None,
    endpoints: GroupedEndpoints | None = None,
    leverett_rock: tuple[dict[str, NumberArray[OneDimension]] | None, ...] | None = None,
    capillary_effects_enabled: Boolean = True,
    out: SatFuncCache | None = None,
    dtype: npt.DTypeLike = None,
) -> SatFuncCache:
    """
    Builds (or refresh, in place) a `SatFuncCache` from current
    cell saturations.

    Evaluates each region's `SatFuncTables` once per property, vectorised over that
    region's cells. The cells of each region come from `region_groups`, which is built
    once for the run, so a timestep does no region search and builds no boolean masks. The relative permeabilities and their derivatives are
    computed together, which analytical models do in a single pass.

    **Reuse**: pass a previous call's returned `SatFuncCache` as
    `out` to overwrite its arrays in place; the return value is `out` itself
    in that case. Every field is reset before being written on each call, so
    a region change between calls can't leave a stale value behind.

    :param water_saturation: Shape `(n_cells,)` current `Sw`.
    :param oil_saturation: Shape `(n_cells,)` current `So`.
    :param gas_saturation: Shape `(n_cells,)` current `Sg`.
    :param saturation_region: Shape `(n_cells,)` 1-based SATNUM per
        cell, e.g. `reservoir.regions.saturation_region` (falls back to
        all-ones there when the deck had no `SATNUM` keyword - pass that
        fallback through yourself if calling this directly without going
        through `Regions`).
    :param satfunc: `SatFunc` to
        evaluate against usually `BlackOil.satfunc`.
    :param max_water_saturation: Shape `(n_cells,)` historical maximum
        water saturation reached in each cell, for Killough/Land scanning-curve
        hysteresis. Comes from `ReservoirState.hysteresis`, not
        anything this cache computes. Same fallback behaviour: omitted
        entirely if not given, so a hysteresis-aware table falls back to
        primary drainage curves.
    :param min_water_saturation: Shape `(n_cells,)` historical minimum water saturation, which
        a Carlson table reads the oil peak from.
    :param min_gas_saturation: Shape `(n_cells,)` historical minimum gas saturation, which
        the gas scanning curves of the capillary pressure curvature model run down to.
    :param max_gas_saturation: Shape `(n_cells,)` historical maximum gas
        saturation reached in each cell. Same fallback behaviour.
    :param water_imbibition_flag: Shape `(n_cells,)` whether water
        saturation is currently increasing in each cell. Same fallback behaviour.
    :param gas_imbibition_flag: Shape `(n_cells,)` whether gas saturation
        is currently increasing in each cell. Same fallback behaviour.
    :param water_reversal_saturation: Shape `(n_cells,)` water saturation
        at each cell's most recent drainage/imbibition reversal. Same
        fallback behaviour.
    :param gas_reversal_saturation: Shape `(n_cells,)` gas saturation at
        each cell's most recent reversal. Same fallback behaviour.
    :param region_groups: Cells grouped by region, from `group_cells_by_region` or
        `Regions.group_saturation_cells`. Region numbers do not change during a run, so build it once and
        pass it on every call. Built here from `saturation_region` when not given, which
        repeats the grouping on every call.
    :param imbibition_region: Shape `(n_cells,)` 1-based IMBNUM per cell. Only read when
        `region_groups` is not given and `satfunc` has hysteresis, to group the cells by
        `(SATNUM, IMBNUM)`. Groups that are passed in carry their own imbibition regions.
    :param endpoints: The end-points that scale each region group's curves, from
        `EndpointScaling.for_groups` with the same `region_groups`. A group with `None` is read
        as its tables are. `None` scales nothing. A hysteresis group's imbibition curves are
        scaled to its imbibition end-points.
    :param capillary_effects_enabled: Whether the capillary pressures are evaluated. Without it
        they and their derivatives are left as they were, which is for a run that does not let
        capillary pressure separate the phase pressures, and so never reads them.
    :param leverett_rock: The porosity and permeability of each region group's cells, for a
        group whose capillary pressure depends on them (see `get_leverett_rock_arguments_by_group`).
    :param out: Previous `SatFuncCache` to overwrite in place, or
        `None` to allocate a new one.
    :return: The populated `SatFuncCache`. `out` itself if given,
        otherwise a newly allocated one. Always returned, never `None`.
    :raises ValueError: If `out` is given but sized for a different cell
        count than `water_saturation`.
    """
    n_cells = len(water_saturation)
    if out is not None:
        if len(out.water_relative_permeability) != n_cells:
            raise ValueError(
                f"`out` was allocated for {len(out.water_relative_permeability)} "
                f"cells; `water_saturation` has {n_cells}."
            )
        cache = out
    else:
        dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
        cache = make_new_cache(n_cells, dtype=dtype)

    cache.saturation_region[:] = saturation_region
    if region_groups is None:
        region_groups = group_cells_by_region(
            saturation_region=saturation_region,
            imbibition_region=imbibition_region if satfunc.hysteresis is not None else None,
        )

    # With hysteresis a group's tables are its drainage tables paired with its imbibition tables,
    # which `resolve` assembles once per pair, so this is a lookup after the first step.
    group_tables = [
        satfunc.resolve(region, imbibition)
        for region, imbibition in zip(
            region_groups.saturation_regions, region_groups.imbibition_regions, strict=True
        )
    ]

    # Every cell belongs to exactly one group, so each relative permeability field is fully
    # rewritten below. Only the capillary pressure fields can keep an old value, and only when
    # some region has no capillary pressure table, so only then do they need resetting. A region
    # without one has no capillary pressure, which is zero and not unknown: the phase pressures
    # are derived from these fields, so a `NaN` would spread to every property that depends on one.
    if any(tables.capillary_pressure is None for tables in group_tables):
        for name in CAPILLARY_PRESSURE_FIELDS:
            getattr(cache, name).fill(0.0)

    for group, tables in enumerate(group_tables):
        # `None` means the group holds every cell, so views of the inputs and whole-array
        # assignment replace the gather and scatter that several regions need.
        cells = region_groups.cell_indices[group]
        mask = slice(None) if cells is None else cells
        group_endpoints = endpoints.drainage[group] if endpoints is not None else None
        relperm_overrides = endpoints.relperm_overrides[group] if endpoints is not None else None
        capillary_overrides = (
            endpoints.capillary_overrides[group] if endpoints is not None else None
        )
        wants_capillary_pressure = (
            tables.capillary_pressure is not None and capillary_effects_enabled
        )

        # Each half of the tables is read by a compiled backend where there is one, and by the
        # tables themselves where there is not.
        fused = evaluate_fused(
            FusedRequest(
                tables=tables,
                cells=cells,
                water_saturation=water_saturation,
                oil_saturation=oil_saturation,
                gas_saturation=gas_saturation,
                fields=cache,
                capillary_effects_enabled=capillary_effects_enabled,
                endpoints=group_endpoints,
                imbibition_endpoints=endpoints.imbibition[group]
                if endpoints is not None
                else None,
                axis_buffers=endpoints.axis_buffers if endpoints is not None else None,
                history={
                    "max_water_saturation": max_water_saturation,
                    "min_water_saturation": min_water_saturation,
                    "water_imbibition_flag": water_imbibition_flag,
                    "max_gas_saturation": max_gas_saturation,
                    "gas_imbibition_flag": gas_imbibition_flag,
                    "water_reversal_saturation": water_reversal_saturation,
                    "gas_reversal_saturation": gas_reversal_saturation,
                },
                relperm_overrides=relperm_overrides,
                capillary_pressure_overrides=capillary_overrides,
                capillary_pressure_rock=leverett_rock[group]
                if leverett_rock is not None
                else None,
            )
        )
        if fused.relperm and (fused.capillary_pressure or not wants_capillary_pressure):
            continue

        sw = water_saturation[mask]
        so = oil_saturation[mask]
        sg = gas_saturation[mask]

        # Dynamic per-cell saturation-state kwargs (hysteresis, if tracked).
        # Values come from the caller's reservoir state, not this cache.
        # Only included when the caller actually supplied that array, so a
        # table's own fallback applies otherwise.
        state_kwargs = {}
        if max_water_saturation is not None:
            state_kwargs["max_water_saturation"] = max_water_saturation[mask]
        if max_gas_saturation is not None:
            state_kwargs["max_gas_saturation"] = max_gas_saturation[mask]
        if min_water_saturation is not None:
            state_kwargs["min_water_saturation"] = min_water_saturation[mask]
        if min_gas_saturation is not None:
            state_kwargs["min_gas_saturation"] = min_gas_saturation[mask]
        if water_imbibition_flag is not None:
            state_kwargs["water_imbibition_flag"] = water_imbibition_flag[mask]
        if gas_imbibition_flag is not None:
            state_kwargs["gas_imbibition_flag"] = gas_imbibition_flag[mask]
        if water_reversal_saturation is not None:
            state_kwargs["water_reversal_saturation"] = water_reversal_saturation[mask]
        if gas_reversal_saturation is not None:
            state_kwargs["gas_reversal_saturation"] = gas_reversal_saturation[mask]

        # Only tabular curves are scaled this way, a hysteresis table's included, whose
        # imbibition curves take their own end-points. A parametric model is scaled through the
        # end-point arrays of `state_kwargs`.
        scaling_kwargs: dict[str, typing.Any] = {}
        hysteresis_kwargs: dict[str, typing.Any] = {}
        if group_endpoints is not None and endpoints is not None:
            scaling_kwargs = {"endpoints": group_endpoints, "axis_buffers": endpoints.axis_buffers}
            hysteresis_kwargs = {
                **scaling_kwargs,
                "imbibition_endpoints": endpoints.imbibition[group],
            }

        if not fused.relperm:
            imbibition_overrides = (
                endpoints.imbibition_overrides[group] if endpoints is not None else None
            )
            imbibition_kwargs = (
                {}
                if imbibition_overrides is None
                else {"imbibition_overrides": imbibition_overrides}
            )
            relperm_table = tables.relative_permeability
            relperm, relperm_derivatives = relperm_table.evaluate_with_derivatives(
                water_saturation=sw,
                oil_saturation=so,
                gas_saturation=sg,
                **state_kwargs,
                **(relperm_overrides or {}),
                **imbibition_kwargs,
                **get_scaling_kwargs(
                    table=relperm_table,
                    scaling_kwargs=scaling_kwargs,
                    hysteresis_kwargs=hysteresis_kwargs,
                ),
            )
            cache.water_relative_permeability[mask] = relperm["water"]
            cache.oil_relative_permeability[mask] = relperm["oil"]
            cache.gas_relative_permeability[mask] = relperm["gas"]

            cache.dkrw_dsw[mask] = relperm_derivatives["dkrw_dsw"]
            cache.dkro_dsw[mask] = relperm_derivatives["dkro_dsw"]
            cache.dkrg_dsw[mask] = relperm_derivatives["dkrg_dsw"]
            cache.dkrw_dso[mask] = relperm_derivatives["dkrw_dso"]
            cache.dkro_dso[mask] = relperm_derivatives["dkro_dso"]
            cache.dkrg_dso[mask] = relperm_derivatives["dkrg_dso"]
            cache.dkrw_dsg[mask] = relperm_derivatives["dkrw_dsg"]
            cache.dkro_dsg[mask] = relperm_derivatives["dkro_dsg"]
            cache.dkrg_dsg[mask] = relperm_derivatives["dkrg_dsg"]

        capillary_pressure_table = tables.capillary_pressure
        if wants_capillary_pressure and not fused.capillary_pressure:
            assert capillary_pressure_table is not None
            capillary_pressure, capillary_pressure_derivatives = (
                capillary_pressure_table.evaluate_with_derivatives(
                    water_saturation=sw,
                    oil_saturation=so,
                    gas_saturation=sg,
                    **state_kwargs,
                    **(capillary_overrides or {}),
                    **(leverett_rock[group] or {} if leverett_rock is not None else {}),
                    **get_scaling_kwargs(
                        table=capillary_pressure_table,
                        scaling_kwargs=scaling_kwargs,
                        hysteresis_kwargs=hysteresis_kwargs,
                    ),
                )
            )
            cache.oil_water_capillary_pressure[mask] = capillary_pressure["oil_water"]
            cache.gas_oil_capillary_pressure[mask] = capillary_pressure["gas_oil"]
            cache.gas_water_capillary_pressure[mask] = capillary_pressure["gas_water"]
            cache.dpcow_dsw[mask] = capillary_pressure_derivatives["dpcow_dsw"]
            cache.dpcow_dso[mask] = capillary_pressure_derivatives["dpcow_dso"]
            cache.dpcgo_dso[mask] = capillary_pressure_derivatives["dpcgo_dso"]
            cache.dpcgo_dsg[mask] = capillary_pressure_derivatives["dpcgo_dsg"]
            cache.dpcgw_dsg[mask] = capillary_pressure_derivatives["dpcgw_dsg"]

    return cache
