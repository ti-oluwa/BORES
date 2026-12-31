"""Reusable workspace for one simulation run."""

import typing

import numpy as np
import numpy.typing as npt

from bores.blackoil.caches.physics import PhysicsCache, compute_physics_cache
from bores.blackoil.caches.pvt import compute_saturation_pressures
from bores.blackoil.caches.transmissibility import (
    TransmissibilityCache,
    compute_transmissibility_cache,
)
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.pvt.data import get_stb_to_volume_factor
from bores.blackoil.pvt.regions import PVT
from bores.blackoil.satfunc.scaling.endpoints import GroupedEndpoints
from bores.blackoil.satfunc.scaling.factories import (
    build_endpoint_scaling,
    get_leverett_rock_arguments_by_group,
)
from bores.precision import get_compute_dtype
from bores.reservoir.boundary.compile import CompiledBoundaryConditions
from bores.reservoir.boundary.workspace import AquiferWorkspace, build_aquifer_workspace
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import RegionGroups, Regions, group_cells_by_region
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.reservoir.workspace import HysteresisWorkspace, ReservoirWorkspace
from bores.simulation.runspec.base import RunSpec
from bores.types import (
    Boolean,
    CellArray,
    FluidPhase,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    UnitSystem,
)
from bores.wells.runtime.workspace import WellsWorkspace, build_wells_workspace

__all__ = ["SimulationWorkspace", "build_simulation_workspace"]


class SimulationWorkspace(typing.NamedTuple):
    """
    Reusable scratch buffer and precomputed cache for a simulation run.

    Allocated once per `SimulationCase`, mutated in place at every time step.
    """

    reservoir: ReservoirWorkspace
    """This run's reservoir primary unknowns. Refreshed in place every timestep."""

    physics: PhysicsCache
    """
    PVT/satfunc/mobility at the current cell state. Refreshed in place every timestep.
    """

    transmissibilities: TransmissibilityCache | None
    """
    Per-interior-connection upwinding, gravity, and transmissibility at the current cell state.
    `None` unless the workspace was built with `diagnostics`: the solver does not read it.
    """

    wells: WellsWorkspace
    """This run's well control-resolution workspace. Refreshed in place every timestep."""

    hysteresis: HysteresisWorkspace | None
    """Optional mutable hysteresis history for the run."""

    aquifers: AquiferWorkspace | None
    """Optional mutable analytic aquifer state for the run."""

    salinity: CellArray | None
    """Optional cell-wise salinity field for salinity-dependent calculations."""

    frozen_bubble_point_pressure: CellArray | None = None
    """
    Bubble-point pressure held for the run when `RunSpec.freeze_saturation_pressure` is set,
    taken from the initial state. `None` when the saturation pressure follows the cell's `Rs`.
    """

    frozen_dew_point_pressure: CellArray | None = None
    """
    Dew-point pressure held for the run when `RunSpec.freeze_saturation_pressure` is set,
    taken from the initial state (`NaN` for cells with no dew point). `None` when the
    saturation pressure follows the cell's `Rv`.
    """

    pvt_region: IntCellArray | None = None
    """`PVTNUM` of every cell (all ones when the case has none)."""

    saturation_region: IntCellArray | None = None
    """`SATNUM` of every cell (all ones when the case has none)."""

    region_groups: RegionGroups | None = None
    """Cells grouped by saturation (and imbibition) region, built once for the run."""

    endpoints: GroupedEndpoints | None = None
    """End-points that scale each group's saturation functions, `None` when nothing is scaled."""

    leverett_rock: tuple[dict[str, NumberArray[OneDimension]] | None, ...] | None = None
    """Each group's porosity and permeability for the capillary pressures that use them."""


def get_water_vapor_volume_ratios(
    *, pvt: PVT, pvt_region: IntCellArray, unit_system: UnitSystem
) -> NumberArray[OneDimension]:
    """
    Gives each cell the volume that a unit of its gas's vaporized water ratio adds to the gas.

    :param pvt: The fluid model's PVT regions.
    :param pvt_region: Shape `(n_cells,)` 1-based PVT region number of each cell.
    :param unit_system: The model's unit system.
    :returns: Shape `(n_cells,)` of `f * rho_w / rho_g`, zero where the gas carries no water.
    """
    ratios = np.zeros(len(pvt_region), dtype=np.float64)
    volume_factor = get_stb_to_volume_factor(unit_system)
    for number in np.unique(pvt_region):
        region = pvt.region(int(number))
        gas = region.tables.gas
        water_density = region.static.stock_tank_water_density
        gas_density = region.static.stock_tank_gas_density
        if gas is None or not gas.has_vaporized_water or water_density is None or not gas_density:
            continue
        if gas.water_vapor is not None:
            # The gas of a model with oil has the vapor's volume in its cached `Bg` already
            continue
        ratios[pvt_region == number] = volume_factor * water_density / gas_density
    return typing.cast("NumberArray[OneDimension]", ratios)


def build_simulation_workspace(
    *,
    reservoir: Reservoir,
    regions: Regions,
    fluid: BlackOil,
    initial_state: ReservoirState,
    n_wells: Integer,
    n_connections: Integer,
    runspec: RunSpec,
    well_offsets: IntArray[OneDimension] | None = None,
    boundary_conditions: CompiledBoundaryConditions | None = None,
    hysteresis: Hysteresis | HysteresisWorkspace | None = None,
    salinity: CellArray | None = None,
    start_time: Number = 0.0,
    dtype: npt.DTypeLike = None,
    diagnostics: Boolean = False,
) -> SimulationWorkspace:
    """
    Builds a `SimulationWorkspace` from a case's own reservoir, fluid,
    and initial state. Call once at the start of a run.

    :param reservoir: The run's reservoir (grid + rock + regions).
    :param regions: The run's `PVTNUM`/`SATNUM` region arrays.
    :param fluid: The run's fluid model (PVT + saturation functions).
    :param initial_state: The reservoir's state at the start of the run.
    :param n_wells: Number of wells.
    :param n_connections: Total active connections across every well.
    :param runspec: Simulation run settings controlling enabled physics terms such as gravity and capillary effects.
    :param well_offsets: Where each well's connections start, as `CompiledPerforations.well_offsets`
        gives it. Gives the wells' workspace room for their derivatives. Without it none can be stored.
    :param boundary_conditions: The run's compiled boundary conditions, if any.
    :param start_time: Simulation time the run starts at. Aquifers start responding then.
    :param dtype: Output array dtype for every buffer. `bores.precision.get_compute_dtype()` if not given.
    :param diagnostics: Whether to build the mobility and transmissibility caches, which are for
        inspecting the initial state and are not read by the solver. They are `None` without it.
    :returns: The assembled `SimulationWorkspace`.
    """
    dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
    if isinstance(hysteresis, Hysteresis):
        hysteresis = HysteresisWorkspace.from_state(hysteresis, dtype=dtype)

    n_cells = reservoir.grid.n_cells
    pvt_region = (
        regions.pvt_region if regions.pvt_region is not None else np.ones(n_cells, dtype=np.int32)
    )
    saturation_region = (
        regions.saturation_region
        if regions.saturation_region is not None
        else np.ones(n_cells, dtype=np.int32)
    )
    rock = reservoir.rock
    frozen_bubble_point_pressure = None
    frozen_dew_point_pressure = None
    if runspec.physics_options.freeze_saturation_pressure:
        frozen_bubble_point_pressure, frozen_dew_point_pressure = compute_saturation_pressures(
            temperature=initial_state.temperature,
            solution_gas_oil_ratio=initial_state.solution_gor,
            pvt_region=pvt_region,
            pvt=fluid.pvt,
            vaporized_oil_ratio=initial_state.vaporized_oil_gas_ratio,
            dtype=dtype,
        )

    # The curves of every cell are scaled to its own end-points, or read as they are when none
    # differs from its table. The groups hold the cells of each region, so a step does no search.
    imbibition_region = regions.imbibition_region if fluid.satfunc.hysteresis is not None else None
    region_groups = group_cells_by_region(
        saturation_region=saturation_region, imbibition_region=imbibition_region
    )
    endpoint_scaling = build_endpoint_scaling(
        rock=rock,
        satfunc=fluid.satfunc,
        saturation_region=saturation_region,
        imbibition_region=imbibition_region,
    )
    grouped_endpoints = (
        endpoint_scaling.for_groups(region_groups=region_groups, satfunc=fluid.satfunc)
        if endpoint_scaling is not None
        else None
    )

    leverett_rock = get_leverett_rock_arguments_by_group(
        rock=rock, satfunc=fluid.satfunc, region_groups=region_groups
    )

    has_oil = runspec.phases.oil if runspec.phases is not None else fluid.pvt.has_oil
    reference_phase = FluidPhase.OIL if has_oil else FluidPhase.WATER
    capillary_effects_enabled = runspec.physics_options.capillary_effects_enabled
    physics_cache = compute_physics_cache(
        pressure=np.require(initial_state.pressure, requirements=["C", "W"]),
        temperature=np.require(initial_state.temperature, requirements=["C", "W"]),
        solution_gas_oil_ratio=np.require(initial_state.solution_gor, requirements=["C", "W"]),
        vaporized_oil_ratio=np.require(
            initial_state.vaporized_oil_gas_ratio, requirements=["C", "W"]
        ),
        water_saturation=np.require(initial_state.water_saturation, requirements=["C", "W"]),
        oil_saturation=np.require(initial_state.oil_saturation, requirements=["C", "W"]),
        gas_saturation=np.require(initial_state.gas_saturation, requirements=["C", "W"]),
        pvt_region=pvt_region,
        saturation_region=saturation_region,
        fluid=fluid,
        hysteresis=hysteresis,
        region_groups=region_groups,
        endpoints=grouped_endpoints,
        leverett_rock=leverett_rock,
        salinity=salinity,
        freeze_saturation_pressure=runspec.physics_options.freeze_saturation_pressure,
        frozen_bubble_point_pressure=frozen_bubble_point_pressure,
        frozen_dew_point_pressure=frozen_dew_point_pressure,
        gas_solubility_in_water=np.require(
            initial_state.gas_solubility_in_water, requirements=["C", "W"]
        ),
        reference_phase=reference_phase,
        capillary_effects_enabled=capillary_effects_enabled,
        dtype=dtype,
        diagnostics=diagnostics,
    )
    transmissibility_cache = (
        compute_transmissibility_cache(
            reservoir=reservoir,
            pvt_cache=physics_cache.pvt,
            mobility_cache=physics_cache.mobility,
            pressure=initial_state.pressure,
            reference_phase=reference_phase,
            oil_water_capillary_pressure=physics_cache.satfunc.oil_water_capillary_pressure,
            gas_oil_capillary_pressure=physics_cache.satfunc.gas_oil_capillary_pressure,
            gas_water_capillary_pressure=physics_cache.satfunc.gas_water_capillary_pressure,
            gravity_enabled=runspec.physics_options.gravity_enabled,
            capillary_effects_enabled=capillary_effects_enabled,
            dtype=dtype,
        )
        if diagnostics and physics_cache.mobility is not None
        else None
    )
    reservoir_workspace = ReservoirWorkspace.from_state(
        initial_state,
        water_vapor_volume_ratio=get_water_vapor_volume_ratios(
            pvt=fluid.pvt, pvt_region=pvt_region, unit_system=reservoir.unit_system
        ),
        dtype=dtype,
    )
    wells_workspace = build_wells_workspace(
        n_wells=n_wells,
        n_connections=n_connections,
        well_offsets=well_offsets,
        dtype=dtype,
    )
    aquifer_workspace = (
        build_aquifer_workspace(
            compiled=boundary_conditions.aquifers,
            dtype=dtype,
            start_time=start_time,
        )
        if boundary_conditions is not None
        else None
    )
    return SimulationWorkspace(
        physics=physics_cache,
        transmissibilities=transmissibility_cache,
        wells=wells_workspace,
        reservoir=reservoir_workspace,
        hysteresis=hysteresis,
        aquifers=aquifer_workspace,
        salinity=salinity,
        frozen_bubble_point_pressure=frozen_bubble_point_pressure,
        frozen_dew_point_pressure=frozen_dew_point_pressure,
        pvt_region=pvt_region,
        saturation_region=saturation_region,
        region_groups=region_groups,
        endpoints=grouped_endpoints,
        leverett_rock=leverett_rock,
    )
