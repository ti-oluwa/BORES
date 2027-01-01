"""
Everything the implicit solver keeps for a run, allocated once.

A `SolverWorkspace` is built from a `SimulationCase` and its `SimulationWorkspace`. The physical
state stays full-grid in the simulation's own workspace. What lives here is per active row: the
unknowns and their tags, the per-cell properties and derivatives a residual is built from, the
block Jacobian, and the topology that says which rows are connected. Every float is double
precision, whatever the run's working precision, because Newton's convergence is measured against
residuals that single precision cannot resolve.

Later phases add their own fields. None is pre-created here as a placeholder.
"""

import logging
import typing
import warnings

import numba
import numpy as np

from bores.blackoil.caches.pvt import PVTCache
from bores.blackoil.caches.satfunc import SatFuncCache
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.pvt.data import get_stb_to_volume_factor
from bores.blackoil.satfunc.scaling.endpoints import GroupedEndpoints
from bores.blackoil.satfunc.scaling.factories import (
    build_endpoint_scaling,
    get_leverett_rock_arguments_by_group,
)
from bores.constants import c
from bores.errors import ValidationError
from bores.logs import log_event
from bores.reservoir.boundary.compile import get_unconstrained_face_mask, restrict_to_faces
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import RegionGroups, group_cells_by_region
from bores.reservoir.rock.compressibility import RegionCells
from bores.reservoir.schedule import SetCellSources, SetRegionMultipliers
from bores.reservoir.workspace import HysteresisWorkspace, ReservoirWorkspace
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.workspace import SimulationWorkspace
from bores.solvers.assembly.boundary import (
    BoundaryTerms,
    build_boundary_terms,
    check_boundary_phases,
)
from bores.solvers.assembly.bridging import build_bridges
from bores.solvers.assembly.flow_regions import (
    FlowRegions,
    build_flow_regions,
    get_requested_flow_regions,
)
from bores.solvers.assembly.thresholds import (
    build_threshold_pressures,
    resolve_default_threshold_pressures,
)
from bores.solvers.assembly.topology import (
    ActiveCells,
    BlockPattern,
    BoundaryFaces,
    Connections,
    RowBlocks,
    RowConnections,
    build_active_cell_map,
    build_active_mask,
    build_block_pattern,
    build_boundary_faces,
    build_connections,
    build_row_blocks,
    build_row_connections,
)
from bores.solvers.assembly.wells import (
    DEFAULT_GAS_LIQUID_SURFACE_TENSION,
    WellTerms,
    build_well_terms,
)
from bores.solvers.unknowns.formulation import (
    PhaseSystem,
    VariableTag,
    build_phase_system,
    regime_flags_from_tag,
)
from bores.solvers.unknowns.variables import pack_variables
from bores.types import (
    Boolean,
    BooleanArray,
    CellArray,
    FloatArray,
    FluidPhase,
    IntArray,
    IntCellArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
    UnitConversionFactors,
    UnitSystem,
)
from bores.units import (
    get_conversion_factors,
    get_darcy_flow_constant,
    get_hydrostatic_gradient_factor,
    get_minimum_valid_pressure,
)
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable, build_tubing_fluid_table

__all__ = [
    "PACKED_WIDTH",
    "PACKED_WIDTH_WITH_VAPORIZED_WATER",
    "CellProperties",
    "LinearSystem",
    "PackedRows",
    "PropertyInputs",
    "RegimeBuffers",
    "SolverWorkspace",
    "StaticTerms",
    "Topology",
    "VariableState",
    "assign_initial_tags",
    "build_solver_workspace",
]

SATURATED_VALUE_TOLERANCE = 1e-6
"""Relative distance from the saturated value below which a cell counts as undersaturated."""


FLOAT = np.float64
TAG_DTYPE = np.int8

logger = logging.getLogger(__name__)


class Topology(typing.NamedTuple):
    """Which rows exist and how they are connected."""

    active: ActiveCells
    """The active cells and the row each one is solved in."""

    connections: Connections
    """The faces between active cells, each with the rows on its two sides."""

    pattern: BlockPattern
    """Where the blocks of the Jacobian sit (compressed block rows)."""

    row_connections: RowConnections
    """The faces of each row, for assembling a row at a time."""

    boundary_faces: BoundaryFaces
    """The faces of active cells that touch the edge of the grid."""

    blocks: RowBlocks | None = None
    """The rows split into fixed blocks for `assemble_packed_rows`, `None` where it is not used."""


class StaticTerms(typing.NamedTuple):
    """What does not change during a run."""

    reference_pore_volumes: FloatArray[OneDimension]
    """Shape `(n_rows,)`. Pore volume at the rock's reference pressure."""

    surface_densities: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Stock-tank densities in oil, water, gas order, `NaN` where unknown."""

    reference_densities: FloatArray[OneDimension]
    """
    Shape `(n_components,)`. The density each component's mass is measured against. It is the
    pore-volume-weighted initial phase density of the component's own phase, a stand-in until the
    residual supplies the component molar densities.
    """

    inverse_reference_densities: FloatArray[OneDimension]
    """Shape `(n_components,)`. Each equation is multiplied by this, so that the three residuals
    are volumes and comparable."""

    critical_water_saturation: FloatArray[OneDimension]
    """Shape `(n_rows,)`. Critical or connate water saturation for the Appleyard rule, `NaN` = off."""

    critical_gas_saturation: FloatArray[OneDimension]
    """Shape `(n_rows,)`. Critical gas saturation for the Appleyard rule, `NaN` = off."""

    oil_presence_saturation: Number
    """Smallest oil saturation that counts as oil being present."""

    gas_presence_saturation: Number
    """Smallest gas saturation that counts as gas being present."""

    switching_saturation: Number
    """
    Smallest saturation that a phase's row can switch regime with. Below it the row of the
    undersaturated regime would be singular in its ratio.
    """

    darcy_constant: Number
    """Turns a geometric transmissibility into a flow transmissibility."""

    gravity_constant: Number
    """Pressure of a unit column of unit density."""

    stb_to_volume_factor: Number
    """Volume of one stock-tank barrel in the volume unit of reservoir rates."""

    minimum_pressure: Number
    """The lowest pressure a cell may be taken to, in the model's pressure unit."""

    to_field_units: UnitConversionFactors
    """Factors that turn a value in the model's unit system into FIELD units, for correlations
    that are only defined in them (the surface tension)."""

    oil_surface_density_sum: Number
    """The stock-tank oil densities of the rows added up in row order, for their mean."""

    temperature_sum: Number
    """The temperatures of the cells of the rows added up in row order, for their mean."""

    solution_gor_rate: Number = np.inf
    """The fastest `Rs` may rise (`DRSDT`), per time unit of the model. Infinite when the deck sets no limit."""

    solution_gor_limit_all_cells: Boolean = True
    """Whether the `Rs` limit holds in every cell (`ALL`) or only where free gas was at the step start."""

    vaporized_oil_ratio_rate: Number = np.inf
    """The fastest `Rv` may rise (`DRVDT`), per time unit of the model. Infinite when the deck sets no limit."""


class VariableState(typing.NamedTuple):
    """The unknowns, their tags and their values at the start of the step."""

    x: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`. The current Newton iterate."""

    tag: IntArray[OneDimension]
    """Shape `(n_rows,)`, int8. `VariableTag` of each row."""

    switch_count: IntArray[OneDimension]
    """Shape `(n_rows,)`, int8. How many times each row has switched in this step."""

    step_start_x: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`. `x` at the start of the step."""

    step_start_tag: IntArray[OneDimension]
    """Shape `(n_rows,)`, int8. `tag` at the start of the step."""

    step_start_mass: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_components)`. The accumulation at the start of the step."""

    earlier_x: NumberArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`. `x` at the start of the last accepted step, which an
    extrapolated initial guess reads."""

    earlier_tag: IntArray[OneDimension]
    """Shape `(n_rows,)`, int8. `tag` at the start of the last accepted step."""

    earlier_step: NumberArray[OneDimension]
    """Shape `(2,)`. The time the last accepted step ended and its size, `0` for the size where
    there is none to extrapolate from."""

    accepted_mass: FloatArray[TwoDimensions]
    """
    Shape `(n_rows, n_components)`. The accumulation the last accepted step ended with, which with
    saturation hysteresis is not what the same unknowns give once the history has moved on.
    """

    accepted_x: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`. The unknowns `accepted_mass` belongs to."""

    accepted_mass_valid: BooleanArray[OneDimension]
    """
    Shape `(1,)`. Whether `accepted_mass` is what a step starts from, if it starts from
    `accepted_x`. A schedule edit of the model clears it.
    """

    applied_update: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`. The change the last `update_variables` applied to `x`."""

    previous_tag: IntArray[OneDimension]
    """Shape `(n_rows,)`, int8. Scratch: the tags an update started from."""

    previous_x: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`. Scratch: the unknowns an update had before it switched."""

    previous_saturations: FloatArray[TwoDimensions]
    """Shape `(3, n_cells)`. Scratch: the clipped water, oil and gas saturations an update
    evaluated, to find the cells that another evaluation would leave different."""

    all_rows: IntArray[OneDimension]
    """Shape `(n_rows,)`. Every row, the rows of a full evaluation."""

    changed_rows: IntArray[OneDimension]
    """Shape `(n_rows,)`. Scratch: the rows an update changed after it evaluated them."""

    ratio_scale: FloatArray[OneDimension]
    """Shape `(n_rows,)`. Scratch: the saturated value of each row's ratio, scaling its chop."""

    step_start_solution_gor: FloatArray[OneDimension]
    """Shape `(n_rows,)`. `Rs` at the start of the step, for the limit on its increase."""

    step_start_vaporized_oil_ratio: FloatArray[OneDimension]
    """Shape `(n_rows,)`. `Rv` at the start of the step."""

    solution_gor_ceiling: FloatArray[OneDimension]
    """
    Shape `(n_rows,)`. The most `Rs` may be in this step, `Rs_n + DRSDT dt`, constant over the
    step. Infinite where there is no limit.
    """

    vaporized_oil_ratio_ceiling: FloatArray[OneDimension]
    """Shape `(n_rows,)`. The most `Rv` may be in this step, `Rv_n + DRVDT dt`, infinite for none."""

    effective_solution_gor_curve: FloatArray[OneDimension]
    """Shape `(n_cells,)`. Scratch: the saturated `Rs` curve held at the step's ceiling."""

    effective_vaporized_curve: FloatArray[OneDimension]
    """Shape `(n_cells,)`. Scratch: the saturated `Rv` curve held at the step's ceiling."""

    solution_gor_ceiling_cells: FloatArray[OneDimension]
    """Shape `(n_cells,)`. Scratch: each free-gas row's `Rs` ceiling at its cell, infinite elsewhere."""

    vaporized_ceiling_cells: FloatArray[OneDimension]
    """Shape `(n_cells,)`. Scratch: each free-gas row's `Rv` ceiling at its cell, infinite elsewhere."""

    last_update_reusable: BooleanArray[OneDimension]
    """
    Shape `(1,)`. Whether the last variable update left an iterate that the evaluation it made
    still described: no row switched or was clipped and every saturation was in band. If so the
    next update evaluates in full, which its assembly can then reuse. Otherwise the next update
    reads only the curves its switching tests need.
    """

    evaluated_x: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`. The `x` the properties were last evaluated at in full."""

    evaluated_tag: IntArray[OneDimension]
    """Shape `(n_rows,)`, int8. The `tag` the properties were last evaluated at in full."""

    evaluated: BooleanArray[OneDimension]
    """
    Shape `(1,)`. Whether `evaluated_x` and `evaluated_tag` describe what the caches and
    `CellProperties` hold: cleared when an evaluation starts, set when a full one ends.
    """

    properties_current: BooleanArray[OneDimension]
    """
    Shape `(1,)`. Whether the caches and `CellProperties` already hold the iterate `x`. The
    variable update sets it when the properties it evaluated for the switching tests were not
    changed by switching, and the next full evaluation clears it and skips its own work.
    """


class CellProperties(typing.NamedTuple):
    """
    Per-row properties and their derivatives with respect to the unknowns `x`, filled by
    `solvers.properties.build_cell_properties`. Phase arrays are in oil, water, gas order and
    hold zeros for a phase the system does not have. Every `*_derivatives` array has the shape of
    its value array plus a trailing axis of `n_variables`.
    """

    saturations: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Phase saturations in oil, water, gas order."""

    saturation_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    phase_pressures: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Pressure of the oil, water and gas phases."""

    phase_pressure_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    relative_permeabilities: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Phase relative permeabilities."""

    relative_permeability_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    volume_factors: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Phase formation volume factors at the phase's own pressure."""

    volume_factor_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    viscosities: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Phase viscosities."""

    viscosity_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    densities: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Phase densities, `sum_c partial_densities` over the phase's components."""

    density_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    ratios: FloatArray[TwoDimensions]
    """
    Shape `(n_rows, 4)`. The dissolved or vaporized ratio carried by each phase: `Rs` in oil,
    `Rsw` in water and `Rv` in gas (columns 0 to 2), and `Rvw` in gas, the water it carries, in
    column 3.
    """

    ratio_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 4, n_variables)`."""

    partial_densities: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_pairs)`. Mass of each (component, phase) pair per volume of the phase, `xi_ca`, in `PhaseSystem.pairs` order."""

    partial_density_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, n_pairs, n_variables)`."""

    mobilities: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_pairs)`. `xi_ca * kr_a / mu_a` of each pair."""

    mobility_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, n_pairs, n_variables)`."""

    mass: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_components)`. The accumulation `M_c = PV * sum_a xi_ca S_a` of each component."""

    mass_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, n_components, n_variables)`."""

    transmissibility_multipliers: FloatArray[OneDimension]
    """Shape `(n_rows,)`. The `ROCKTAB` multiplier of each cell's pressure, ones without one."""

    transmissibility_multiplier_derivatives: FloatArray[OneDimension]
    """Shape `(n_rows,)`. Its derivative with respect to the reference pressure."""


class PropertyInputs(typing.NamedTuple):
    """What evaluating the saturation function and PVT caches needs besides the unknowns."""

    reservoir: ReservoirWorkspace
    """The full-grid state `unpack_variables` writes and the caches read."""

    reservoir_model: Reservoir
    """Supplies the pore volume multiplier and its derivative."""

    fluid: BlackOil
    """The fluid model: PVT tables and correlations."""

    temperature: CellArray
    """Full-grid cell temperatures."""

    salinity: CellArray | None
    """Full-grid water salinity, `None` for a model without it."""

    hysteresis: HysteresisWorkspace | None
    """Saturation history of each cell, `None` without hysteresis."""

    pvt_region: IntCellArray
    """Full-grid PVT region number of each cell."""

    saturation_region: IntCellArray
    """Full-grid saturation-function region number of each cell."""

    region_groups: RegionGroups
    """The cells of each saturation region, imbibition region included."""

    pvt_region_groups: RegionGroups
    """The cells of each PVT region."""

    endpoints: GroupedEndpoints | None
    """End-point scaling of the saturation functions, `None` without scaling."""

    leverett_rock: tuple[dict[str, NumberArray[OneDimension]] | None, ...] | None
    """Rock properties for Leverett J-function capillary pressure, per region, `None` without it."""

    frozen_bubble_point_pressure: CellArray | None
    """Bubble-point pressure held fixed for the run, `None` unless `freeze_saturation_pressure`."""

    frozen_dew_point_pressure: CellArray | None
    """Dew-point pressure held fixed for the run, `None` unless `freeze_saturation_pressure`."""

    freeze_saturation_pressure: Boolean
    """Whether the saturation pressures are fixed instead of following the state."""

    capillary_effects_enabled: Boolean
    """Whether capillary pressure enters the phase pressures."""

    reference_phase: FluidPhase
    """The phase whose pressure the unknown `p` is."""

    reference_pore_volumes: CellArray
    """Full-grid pore volumes at the rock's reference pressure."""

    pore_volumes: CellArray
    """Full-grid buffer for `PV(p)`, refreshed by `evaluate_properties`."""

    pore_volume_derivatives: CellArray
    """Full-grid buffer for `dPV/dp`, refreshed by `evaluate_properties`."""

    transmissibility_multiplier_buffer: CellArray
    """Full-grid buffer for the `ROCKTAB` transmissibility multiplier."""

    transmissibility_multiplier_derivative_buffer: CellArray
    """Full-grid buffer for the derivative of the `ROCKTAB` multiplier."""

    rock_region_cells: RegionCells
    """The cells of each `ROCKNUM` region, found on the first evaluation."""

    step_start_saturations: tuple[CellArray, CellArray] | None = None
    """
    Full-grid water and gas saturations as the step started. The hysteresis history needs them to
    tell which way each phase moved, and the step's saturation change is measured against them.
    """

    hysteresis_roles: tuple[Boolean, Boolean] = (True, False)
    """
    `(water_imbibition_when_increasing, gas_imbibition_when_increasing)`, read from the wetting
    phases of the saturation tables: water imbibes as it rises when it wets the rock, and gas only
    when it is the wetting phase of the gas-oil system.
    """


class LinearSystem(typing.NamedTuple):
    """The block system `J dx = -r`."""

    block_values: FloatArray[ThreeDimensions]
    """Shape `(n_blocks, n_variables, n_variables)`, laid out as `Topology.pattern`."""

    residual: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_components)`."""

    update: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_variables)`."""


class RegimeBuffers(typing.NamedTuple):
    """Full-grid `is_saturated` flags, in the form `compute_pvt_cache` takes."""

    oil_is_saturated: BooleanArray[OneDimension]
    """Whether each cell's oil is at its bubble point."""

    gas_is_saturated: BooleanArray[OneDimension]
    """Whether each cell's gas is at its dew point."""

    water_is_saturated: BooleanArray[OneDimension]
    """Whether each cell's water holds all the gas it can dissolve."""


class UpwindState(typing.NamedTuple):
    """What a step remembers of the upwind direction of each connection and phase."""

    last: IntArray[TwoDimensions]
    """Shape `(n_connections, 3)`, int8. The direction of the last iterate: +1 the owner was upwind,
    -1 the neighbour, 0 not yet seen."""

    flips: IntArray[TwoDimensions]
    """Shape `(n_connections, 3)`, int8. How many times the direction changed in this step."""

    frozen: IntArray[TwoDimensions]
    """Shape `(n_connections, 3)`, int8. The direction held for the rest of the step (+1 owner,
    -1 neighbour), 0 while it is free."""


PACKED_WIDTH = 48
"""
Doubles in a packed row. Phase `a` starts at `8 * a`: its pressure, its density, the three
derivatives of the pressure and the three of the density.
"""

PACKED_WIDTH_WITH_VAPORIZED_WATER = 56
"""Doubles in a packed row of a model whose gas carries water: `PACKED_WIDTH` and the mobility of
the water in the gas with its three derivatives."""

OIL, WATER, GAS = 0, 1, 2

PACKED_MOBILITY_PLACES = {
    (OIL, OIL): 24,
    (WATER, WATER): 28,
    (GAS, GAS): 32,
    (GAS, OIL): 36,
    (OIL, GAS): 40,
    (WATER, GAS): 48,
}
"""
Where the mobility of a (component, phase) pair starts in a packed row, followed by its three
derivatives. The water in the gas lies past the multiplier, so a model without it has the narrower
row.
"""

PACKED_MULTIPLIER = 44
"""Where the transmissibility multiplier and its derivative are in a packed row."""


class PackedRows(typing.NamedTuple):
    """
    What the flux of a connection reads of its two cells, in one row of doubles per cell, written
    by `build_cell_properties` so that a connection reads two rows and not twenty arrays.
    """

    values: FloatArray[TwoDimensions]
    """Shape `(n_rows, PACKED_WIDTH)`."""

    places: IntArray[OneDimension]
    """Shape `(n_pairs,)` int64. Where the mobility of each pair starts in a row."""

    has_dissolved_gas: Boolean
    """Whether the model has gas dissolved in its oil."""

    has_vaporized_oil: Boolean
    """Whether the model has oil vaporized in its gas."""

    has_vaporized_water: Boolean
    """Whether the model has water vaporized in its gas."""


class SolverWorkspace(typing.NamedTuple):
    """Everything the implicit solver keeps for a run."""

    phase_system: PhaseSystem
    """The components and unknowns of the model."""

    topology: Topology
    """Rows, faces and the matrix pattern."""

    static: StaticTerms
    """What stays fixed for the run."""

    state: VariableState
    """The unknowns and what is kept about them."""

    properties: CellProperties
    """The properties of each row at the current iterate."""

    system: LinearSystem
    """The Jacobian, residual and update."""

    inputs: PropertyInputs
    """What evaluating the properties needs besides the unknowns."""

    satfunc_cache: SatFuncCache
    """Full-grid saturation functions, refreshed in place by `evaluate_properties`."""

    pvt_cache: PVTCache
    """Full-grid PVT properties, refreshed in place by `evaluate_properties`."""

    regime_buffers: RegimeBuffers
    """Full-grid oil, gas and water `is_saturated` flags, for `compute_pvt_cache`."""

    boundary: BoundaryTerms | None = None
    """The compiled boundary conditions and their buffers, `None` for a closed model."""

    wells: WellTerms | None = None
    """The compiled wells and their buffers, `None` for a model without wells."""

    upwind: UpwindState | None = None
    """The upwind directions of the step, `None` if the model has no connections."""

    quiescent_source: FloatArray[TwoDimensions] | None = None
    """
    Shape `(n_rows, n_components)`. The residual of the initial state's own flow, subtracted from
    every assembly so that the state starts at rest (`EQLOPTS QUIESC`). `None` unless asked for,
    zero until `compute_quiescent_source` fills it.
    """

    source_terms: NumberArray[TwoDimensions] | None = None
    """
    Shape `(n_rows, n_components)`. The sources and sinks of the cells (`SOURCE`), as the rate of
    mass each puts into the equation of its component, scaled as the equation is. Subtracted from
    the residual at every assembly. `None` unless the deck's schedule has one, zero until
    `SetCellSources` fills it.
    """

    packed_rows: PackedRows | None = None
    """The rows `assemble_packed_rows` reads, `None` for a model it does not take."""

    detailed_rows: BooleanArray[OneDimension] | None = None
    """
    Shape `(n_rows,)`. The rows whose intermediate properties `build_cell_properties` stores: the
    wells' and the boundary's. Refilled by `evaluate_properties`. `None` stores them for every row.
    """

    linear_cache: dict[str, typing.Any] | None = None
    """What the linear solves keep for the run (`bores.solvers.linear.system`): the linear
    workspace of the matrix pattern, which holds the preconditioners' arrays. `None` keeps
    nothing, and every solve then makes its own."""

    closure_residual: FloatArray[OneDimension] | None = None
    """
    Shape `(n_components,)`. The residual the Newton loop left at the end of every accepted step,
    summed over the cells and the steps, as a surface volume of each component in the wells' units
    (stb or standard cubic length). It is what the closure of the loop leaves unbalanced, and the
    ledger carries it: the material balance error is minus this sum, up to rounding.
    """

    flow_regions: FlowRegions | None = None
    """
    The flow between the fluid-in-place regions that the schedule's summary vectors ask for
    (`ROFR`, `RGFT`, ...), added up after every accepted step. `None` when no vector asks, and
    nothing is then evaluated.
    """


@numba.njit(cache=True)
def assign_initial_tags(
    gas_saturation: FloatArray[OneDimension],
    oil_saturation: FloatArray[OneDimension],
    solution_gor: FloatArray[OneDimension],
    vaporized_oil_ratio: FloatArray[OneDimension],
    gas_solubility_in_water: FloatArray[OneDimension],
    vaporized_water_ratio: FloatArray[OneDimension],
    water_saturation: FloatArray[OneDimension],
    saturated_solution_gor: FloatArray[OneDimension],
    saturated_vaporized_oil_ratio: FloatArray[OneDimension],
    saturated_gas_solubility_in_water: FloatArray[OneDimension],
    saturated_vaporized_water_ratio: FloatArray[OneDimension],
    has_oil_and_gas: Boolean,
    allow_undersaturated_oil: Boolean,
    allow_undersaturated_gas: Boolean,
    allow_undersaturated_water: Boolean,
    allow_dry_gas: Boolean,
    allow_dry_saturated: Boolean,
    oil_presence_saturation: Number,
    gas_presence_saturation: Number,
    out_tag: IntArray[OneDimension],
) -> None:
    """
    Gives each row the tag its initial state calls for.

    With oil and gas: a cell with no mobile oil, free gas, and room to vaporize more oil is
    `UNDERSATURATED_GAS`; one with free gas is otherwise `SATURATED`; one with oil and gas
    dissolved short of its saturated value is `UNDERSATURATED_OIL`; anything else is `SATURATED`
    (a water-zone cell has `X = Sg = 0`). Without oil or without gas: free gas, or no dissolved gas to track,
    is `SATURATED`; otherwise a cell short of its solubility limit is `UNDERSATURATED_WATER`.
    Where the gas holds water as vapor, a cell whose gas fills the pore space and holds less water
    than it could is `DRY_GAS`. With oil, a cell with free gas, no liquid water and gas that holds
    less water than it could is `DRY_UNDERSATURATED_GAS` when it would be `UNDERSATURATED_GAS`, and
    `DRY_SATURATED` otherwise. A tag the system does not allow is never given.

    All arrays are per row: the caller gathers the cell values through `row_to_cell`.
    """
    for row in range(out_tag.shape[0]):
        has_gas = gas_saturation[row] > gas_presence_saturation
        out_tag[row] = VariableTag.SATURATED
        if has_oil_and_gas:
            has_mobile_oil = oil_saturation[row] > oil_presence_saturation
            below_dew = vaporized_oil_ratio[row] < saturated_vaporized_oil_ratio[row] * (
                1.0 - SATURATED_VALUE_TOLERANCE
            )
            below_bubble = solution_gor[row] < saturated_solution_gor[row] * (
                1.0 - SATURATED_VALUE_TOLERANCE
            )
            if allow_undersaturated_gas and not has_mobile_oil and has_gas and below_dew:
                out_tag[row] = VariableTag.UNDERSATURATED_GAS
            elif has_gas:
                out_tag[row] = VariableTag.SATURATED
            elif allow_undersaturated_oil and has_mobile_oil and below_bubble:
                out_tag[row] = VariableTag.UNDERSATURATED_OIL

        elif allow_undersaturated_water and not has_gas:
            if gas_solubility_in_water[row] < saturated_gas_solubility_in_water[row] * (
                1.0 - SATURATED_VALUE_TOLERANCE
            ):
                out_tag[row] = VariableTag.UNDERSATURATED_WATER

        if (
            allow_dry_gas
            and not has_oil_and_gas
            and gas_saturation[row] > 1.0 - SATURATED_VALUE_TOLERANCE
            and vaporized_water_ratio[row]
            < saturated_vaporized_water_ratio[row] * (1.0 - SATURATED_VALUE_TOLERANCE)
        ):
            out_tag[row] = VariableTag.DRY_GAS

        if (
            allow_dry_saturated
            and has_oil_and_gas
            and has_gas
            and water_saturation[row] <= 0.0
            and vaporized_water_ratio[row]
            < saturated_vaporized_water_ratio[row] * (1.0 - SATURATED_VALUE_TOLERANCE)
        ):
            if out_tag[row] == VariableTag.UNDERSATURATED_GAS:
                out_tag[row] = VariableTag.DRY_UNDERSATURATED_GAS
            elif out_tag[row] == VariableTag.SATURATED:
                out_tag[row] = VariableTag.DRY_SATURATED


def warn_if_threading_layer_is_workqueue() -> None:
    """Warns when numba's fallback threading layer is in use, which is not safe for nested use."""
    try:
        layer = numba.threading_layer()
    except ValueError:
        return
    if layer == "workqueue":
        warnings.warn(
            "numba is using its `workqueue` threading layer, which is not thread-safe when "
            "kernels are called from several threads. Install TBB or OpenMP for the implicit "
            "solver.",
            UserWarning,
            stacklevel=3,
        )


def make_column_fluids_getter(
    *, inputs: PropertyInputs
) -> typing.Callable[[Integer], TubingFluidTable | None]:
    """
    Gives a function that finds the fluids against pressure with which the hydrostatic column of a
    well connected to a cell is weighed.

    The fluids are those of the PVT region of the cell at its temperature and salinity. A table is
    built the first time it is asked for and kept, so wells in the same region share one.

    :param inputs: The run's property inputs.
    :returns: Given a cell, its fluids, or `None` if its PVT region has no gas or no water table or
        cannot give a table. The column is then weighed with the fluids at the cells' pressure.
    """
    tables: dict[tuple[Integer, Number, Number | None], TubingFluidTable | None] = {}
    temperatures = np.asarray(inputs.temperature).ravel()
    salinities = None if inputs.salinity is None else np.asarray(inputs.salinity).ravel()

    def get_column_fluids(cell: Integer) -> TubingFluidTable | None:
        region = int(np.asarray(inputs.pvt_region).ravel()[cell])
        temperature = float(temperatures[cell])
        salinity = None if salinities is None else float(salinities[cell])
        key = (region, temperature, salinity)
        if key in tables:
            return tables[key]

        pvt_tables = inputs.fluid.pvt.region(region).tables
        table = None
        # Without gas the fluids hardly change between the cells and the wellbore
        if pvt_tables.gas is not None and pvt_tables.water is not None:
            try:
                table = build_tubing_fluid_table(
                    pvt_tables=pvt_tables,
                    temperature=temperature,
                    # Weighing a column does not read the surface tension
                    gas_liquid_surface_tension=DEFAULT_GAS_LIQUID_SURFACE_TENSION,
                    salinity=salinity,
                )
            except ValidationError as error:
                logger.warning(
                    "The columns of the wells in PVT region %d are weighed with the fluids at the "
                    "pressure of the cells: %s",
                    region,
                    error,
                )
        tables[key] = table
        return table

    return get_column_fluids


def build_solver_workspace(
    *,
    case: SimulationCase,
    simulation_workspace: SimulationWorkspace | None = None,
) -> SolverWorkspace:
    """
    Allocates everything the implicit solver needs and sets its initial unknowns and tags.

    :param case: The case, supplying the reservoir, phases and options.
    :param simulation_workspace: The run's workspace, whose state and PVT cache give the initial
        unknowns and the saturated ratios the tags are decided against. It must be in double
        precision. If not given, it is built from the case in double precision whatever the
        precision of the case, so a case in single precision is solved in double.
    :returns: The solver workspace, with `x` and `tag` set from the initial state.
    :raises ValidationError: If the case has options the solver does not support.
    """
    if simulation_workspace is None:
        simulation_workspace = case.build_workspace()

    runspec = case.runspec
    reservoir = case.model.reservoir
    grid = reservoir.grid
    physics_options = runspec.physics_options
    phases = runspec.phases
    if phases is None:
        raise ValidationError("The run spec has no `phases`; the implicit solver needs them.")

    phase_system = build_phase_system(phases=phases, physics_options=physics_options)
    unit_system = reservoir.unit_system
    active_mask = build_active_mask(
        grid=grid,
        reservoir=reservoir,
        minimum_pore_volume=physics_options.minimum_pore_volume,
    )
    active = build_active_cell_map(active_mask=active_mask)
    darcy_constant = get_darcy_flow_constant(unit_system)
    gravity_constant = (
        get_hydrostatic_gradient_factor(unit_system) if physics_options.gravity_enabled else 0.0
    )
    connections = build_connections(
        grid=grid,
        transmissibilities=reservoir.transmissibilities,
        active=active,
        darcy_constant=darcy_constant,
        gravity_constant=gravity_constant,
        # A schedule that changes the region multipliers may open a connection that has none
        keep_zero=any(
            isinstance(item.action, SetRegionMultipliers) for item in case.schedule.items
        ),
        bridges=build_bridges(grid=grid, reservoir=reservoir, active_mask=active_mask),
    )
    equilibrium_region = (
        reservoir.regions.equilibrium_region if reservoir.regions is not None else None
    )
    connections.threshold_pressure[:] = build_threshold_pressures(
        connections=connections,
        active=active,
        equilibrium_region=equilibrium_region,
        table=reservoir.regions.threshold_pressures if reservoir.regions is not None else None,
        unit_system=unit_system,
    )
    pattern = build_block_pattern(n_rows=active.n_rows, connections=connections)
    row_connections = build_row_connections(
        n_rows=active.n_rows,
        connections=connections,
        pattern=pattern,
    )
    compiled_boundary = case.model.boundary_conditions
    boundary_faces = build_boundary_faces(
        grid=grid,
        transmissibilities=reservoir.transmissibilities,
        active=active,
        darcy_constant=darcy_constant,
        gravity_constant=gravity_constant,
        needs_no_transmissibility=(
            None if compiled_boundary is None else get_unconstrained_face_mask(compiled_boundary)
        ),
        interior_faces=None if compiled_boundary is None else compiled_boundary.interior_faces,
        interior_owners=None if compiled_boundary is None else compiled_boundary.interior_owners,
    )
    if compiled_boundary is not None:
        # The faces without a row hand their share of an influx to the others
        has_row = np.zeros(compiled_boundary.n_faces, dtype=np.bool_)
        has_row[boundary_faces.position] = True
        compiled_boundary = restrict_to_faces(compiled_boundary, usable=has_row)
        check_boundary_phases(compiled=compiled_boundary, component_row=phase_system.component_row)

    centroids = getattr(grid, "cell_centroids", None)
    topology = Topology(
        active=active,
        connections=connections,
        pattern=pattern,
        row_connections=row_connections,
        boundary_faces=boundary_faces,
        blocks=build_row_blocks(
            n_rows=active.n_rows,
            connections=connections,
            row_connections=row_connections,
            centers=(  # type: ignore[arg-type]
                None
                if centroids is None
                else np.ascontiguousarray(np.asarray(centroids)[active.row_to_cell][:, :2])
            ),
        ),
    )

    n_rows = active.n_rows
    n_components = phase_system.n_components
    n_variables = phase_system.n_variables
    n_pairs = len(phase_system.pairs)
    row_to_cell = active.row_to_cell

    reference_pore_volumes = np.ascontiguousarray(reservoir.pore_volumes[row_to_cell], dtype=FLOAT)
    pvt_cache = simulation_workspace.physics.pvt
    state = simulation_workspace.reservoir

    def gather(array: FloatArray[OneDimension]) -> FloatArray[OneDimension]:
        return np.ascontiguousarray(np.asarray(array, dtype=FLOAT)[row_to_cell])  # type: ignore[return-value]

    reference_densities = get_reference_densities(
        phase_system=phase_system,
        pvt_cache=pvt_cache,
        reference_pore_volumes=reference_pore_volumes,  # type: ignore[arg-type]
        row_to_cell=row_to_cell,
    )
    surface_densities = get_surface_densities(case=case, row_to_cell=row_to_cell)
    # A running sum, as `np.sum` adds in pairs and rounds differently
    oil_surface_density_sum = np.cumsum(surface_densities[:, OIL], dtype=np.float64)[-1]
    temperatures = np.asarray(case.initial_state.temperature, dtype=FLOAT).reshape(-1)
    temperature_sum = np.cumsum(temperatures[row_to_cell], dtype=np.float64)[-1]
    static = StaticTerms(
        reference_pore_volumes=reference_pore_volumes,  # type: ignore[arg-type]
        surface_densities=surface_densities,
        reference_densities=reference_densities,
        inverse_reference_densities=1.0 / reference_densities,  # type: ignore[arg-type]
        critical_water_saturation=get_critical_saturation(
            end_points=case.model.reservoir.rock.irreducible_water_saturation,
            row_to_cell=row_to_cell,
        ),
        critical_gas_saturation=get_critical_saturation(
            end_points=case.model.reservoir.rock.residual_gas_saturation, row_to_cell=row_to_cell
        ),
        oil_presence_saturation=(
            c.OIL_PRESENCE_SATURATION
            if runspec.phase_options.oil_presence_saturation is None
            else runspec.phase_options.oil_presence_saturation
        ),
        gas_presence_saturation=(
            c.GAS_PRESENCE_SATURATION
            if runspec.phase_options.gas_presence_saturation is None
            else runspec.phase_options.gas_presence_saturation
        ),
        switching_saturation=c.PHASE_SWITCHING_SATURATION,
        darcy_constant=darcy_constant,
        gravity_constant=gravity_constant,
        stb_to_volume_factor=get_stb_to_volume_factor(unit_system),
        minimum_pressure=get_minimum_valid_pressure(unit_system),
        to_field_units=get_conversion_factors(unit_system, UnitSystem.FIELD),
        oil_surface_density_sum=float(oil_surface_density_sum),
        temperature_sum=float(temperature_sum),
        solution_gor_rate=(
            np.inf
            if physics_options.maximum_solution_gor_increase_rate is None
            else physics_options.maximum_solution_gor_increase_rate
        ),
        solution_gor_limit_all_cells=physics_options.solution_gor_limit_applies_to_all_cells,
        vaporized_oil_ratio_rate=(
            np.inf
            if physics_options.maximum_vaporized_oil_gas_ratio_increase_rate is None
            else physics_options.maximum_vaporized_oil_gas_ratio_increase_rate
        ),
    )

    tag = np.zeros(n_rows, dtype=TAG_DTYPE)
    options = runspec.phase_options
    assign_initial_tags(
        gas_saturation=gather(state.gas_saturation),  # type: ignore[arg-type]
        oil_saturation=gather(state.oil_saturation),  # type: ignore[arg-type]
        solution_gor=gather(state.solution_gor),  # type: ignore[arg-type]
        vaporized_oil_ratio=gather(state.vaporized_oil_gas_ratio),  # type: ignore[arg-type]
        gas_solubility_in_water=gather(state.gas_solubility_in_water),  # type: ignore[arg-type]
        vaporized_water_ratio=gather(state.vaporized_water_gas_ratio),  # type: ignore[arg-type]
        water_saturation=gather(state.water_saturation),  # type: ignore[arg-type]
        saturated_solution_gor=gather(pvt_cache.saturated_solution_gas_oil_ratio),  # type: ignore[arg-type]
        saturated_vaporized_oil_ratio=gather(pvt_cache.saturated_vaporized_oil_gas_ratio),  # type: ignore[arg-type]
        saturated_gas_solubility_in_water=gather(pvt_cache.water_gas_solubility_ratio),  # type: ignore[arg-type]
        saturated_vaporized_water_ratio=gather(pvt_cache.vaporized_water_gas_ratio),  # type: ignore[arg-type]
        has_oil_and_gas=phases.oil and phases.gas,
        allow_undersaturated_oil=VariableTag.UNDERSATURATED_OIL in phase_system.allowed_tags,
        allow_undersaturated_gas=VariableTag.UNDERSATURATED_GAS in phase_system.allowed_tags,
        allow_undersaturated_water=VariableTag.UNDERSATURATED_WATER in phase_system.allowed_tags,
        allow_dry_gas=VariableTag.DRY_GAS in phase_system.allowed_tags,
        allow_dry_saturated=VariableTag.DRY_SATURATED in phase_system.allowed_tags,
        oil_presence_saturation=(
            c.OIL_PRESENCE_SATURATION
            if options.oil_presence_saturation is None
            else options.oil_presence_saturation
        ),
        # A state read back has flowed, so whatever free gas it holds is real, however little
        gas_presence_saturation=(
            0.0
            if case.restart is not None
            else c.GAS_PRESENCE_SATURATION
            if options.gas_presence_saturation is None
            else options.gas_presence_saturation
        ),
        out_tag=tag,
    )

    x = np.empty((n_rows, n_variables), dtype=FLOAT)
    pack_variables(
        pressure=np.asarray(state.pressure, dtype=FLOAT),  # type: ignore[arg-type]
        water_saturation=np.asarray(state.water_saturation, dtype=FLOAT),  # type: ignore[arg-type]
        gas_saturation=np.asarray(state.gas_saturation, dtype=FLOAT),  # type: ignore[arg-type]
        solution_gor=np.asarray(state.solution_gor, dtype=FLOAT),  # type: ignore[arg-type]
        vaporized_oil_ratio=np.asarray(state.vaporized_oil_gas_ratio, dtype=FLOAT),  # type: ignore[arg-type]
        gas_solubility_in_water=np.asarray(state.gas_solubility_in_water, dtype=FLOAT),  # type: ignore[arg-type]
        vaporized_water_ratio=np.asarray(state.vaporized_water_gas_ratio, dtype=FLOAT),  # type: ignore[arg-type]
        tag=tag,
        row_to_cell=row_to_cell,
        water_column=phase_system.water_column,
        switch_column=phase_system.switch_column,
        out_x=x,  # type: ignore[arg-type]
    )
    warn_if_threading_layer_is_workqueue()

    regime_buffers = RegimeBuffers(
        oil_is_saturated=np.ones(grid.n_cells, dtype=np.bool_),
        gas_is_saturated=np.ones(grid.n_cells, dtype=np.bool_),
        water_is_saturated=np.ones(grid.n_cells, dtype=np.bool_),
    )
    regime_flags_from_tag(
        tag=tag,
        row_to_cell=row_to_cell,
        out_oil_is_saturated=regime_buffers.oil_is_saturated,
        out_gas_is_saturated=regime_buffers.gas_is_saturated,
        out_water_is_saturated=regime_buffers.water_is_saturated,
    )

    variable_state = VariableState(
        x=x,  # type: ignore[arg-type]
        tag=tag,
        switch_count=np.zeros(n_rows, dtype=TAG_DTYPE),
        applied_update=np.zeros_like(x),  # type: ignore[arg-type]
        previous_tag=np.zeros_like(tag),
        previous_x=np.zeros_like(x),  # type: ignore[arg-type]
        previous_saturations=np.zeros((3, grid.n_cells), dtype=FLOAT),  # type: ignore[arg-type]
        all_rows=np.arange(n_rows, dtype=np.int64),  # type: ignore[arg-type]
        changed_rows=np.zeros(n_rows, dtype=np.int64),  # type: ignore[arg-type]
        ratio_scale=np.zeros(n_rows, dtype=FLOAT),
        step_start_x=x.copy(),  # type: ignore[arg-type]
        step_start_tag=tag.copy(),
        step_start_mass=np.empty((n_rows, n_components), dtype=FLOAT),  # type: ignore[arg-type]
        earlier_x=x.copy(),  # type: ignore[arg-type]
        earlier_tag=tag.copy(),
        earlier_step=np.zeros(2, dtype=FLOAT),  # type: ignore[arg-type]
        accepted_mass=np.zeros((n_rows, n_components), dtype=FLOAT),  # type: ignore[arg-type]
        accepted_x=x.copy(),  # type: ignore[arg-type]
        accepted_mass_valid=np.zeros(1, dtype=np.bool_),  # type: ignore[arg-type]
        step_start_solution_gor=gather(state.solution_gor),  # type: ignore[arg-type]
        step_start_vaporized_oil_ratio=gather(state.vaporized_oil_gas_ratio),  # type: ignore[arg-type]
        solution_gor_ceiling=np.full(n_rows, np.inf, dtype=FLOAT),  # type: ignore[arg-type]
        vaporized_oil_ratio_ceiling=np.full(n_rows, np.inf, dtype=FLOAT),  # type: ignore[arg-type]
        effective_solution_gor_curve=np.zeros(grid.n_cells, dtype=FLOAT),  # type: ignore[arg-type]
        effective_vaporized_curve=np.zeros(grid.n_cells, dtype=FLOAT),  # type: ignore[arg-type]
        solution_gor_ceiling_cells=np.full(grid.n_cells, np.inf, dtype=FLOAT),  # type: ignore[arg-type]
        vaporized_ceiling_cells=np.full(grid.n_cells, np.inf, dtype=FLOAT),  # type: ignore[arg-type]
        last_update_reusable=np.ones(1, dtype=np.bool_),  # type: ignore[arg-type]
        evaluated_x=x.copy(),  # type: ignore[arg-type]
        evaluated_tag=tag.copy(),
        evaluated=np.zeros(1, dtype=np.bool_),  # type: ignore[arg-type]
        properties_current=np.zeros(1, dtype=np.bool_),  # type: ignore[arg-type]
    )
    properties = CellProperties(
        saturations=np.zeros((n_rows, 3), dtype=FLOAT),  # type: ignore[arg-type]
        saturation_derivatives=np.zeros((n_rows, 3, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        phase_pressures=np.zeros((n_rows, 3), dtype=FLOAT),  # type: ignore[arg-type]
        phase_pressure_derivatives=np.zeros((n_rows, 3, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        relative_permeabilities=np.zeros((n_rows, 3), dtype=FLOAT),  # type: ignore[arg-type]
        relative_permeability_derivatives=np.zeros((n_rows, 3, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        volume_factors=np.zeros((n_rows, 3), dtype=FLOAT),  # type: ignore[arg-type]
        volume_factor_derivatives=np.zeros((n_rows, 3, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        viscosities=np.zeros((n_rows, 3), dtype=FLOAT),  # type: ignore[arg-type]
        viscosity_derivatives=np.zeros((n_rows, 3, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        densities=np.zeros((n_rows, 3), dtype=FLOAT),  # type: ignore[arg-type]
        density_derivatives=np.zeros((n_rows, 3, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        ratios=np.zeros((n_rows, 4), dtype=FLOAT),  # type: ignore[arg-type]
        ratio_derivatives=np.zeros((n_rows, 4, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        partial_densities=np.zeros((n_rows, n_pairs), dtype=FLOAT),  # type: ignore[arg-type]
        partial_density_derivatives=np.zeros((n_rows, n_pairs, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        mobilities=np.zeros((n_rows, n_pairs), dtype=FLOAT),  # type: ignore[arg-type]
        mobility_derivatives=np.zeros((n_rows, n_pairs, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        mass=np.zeros((n_rows, n_components), dtype=FLOAT),  # type: ignore[arg-type]
        mass_derivatives=np.zeros((n_rows, n_components, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        transmissibility_multipliers=np.ones(n_rows, dtype=FLOAT),  # type: ignore[arg-type]
        transmissibility_multiplier_derivatives=np.zeros(n_rows, dtype=FLOAT),  # type: ignore[arg-type]
    )
    system = LinearSystem(
        block_values=np.zeros((pattern.indices.shape[0], n_variables, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
        residual=np.empty((n_rows, n_components), dtype=FLOAT),  # type: ignore[arg-type]
        update=np.empty((n_rows, n_variables), dtype=FLOAT),  # type: ignore[arg-type]
    )
    reservoir_state = simulation_workspace.reservoir
    for array in (reservoir_state.pressure, reservoir_state.water_saturation):
        if array.dtype != FLOAT:
            raise ValidationError(
                "The implicit solver needs a float64 simulation workspace; build it with "
                "`dtype=np.float64`."
            )

    n_cells = grid.n_cells
    minimum_inactive_fraction = (
        c.MINIMUM_INACTIVE_FRACTION
        if physics_options.minimum_inactive_fraction is None
        else physics_options.minimum_inactive_fraction
    )
    region_groups, endpoints, leverett_rock = restrict_satfunc_inputs(
        simulation_workspace=simulation_workspace,
        case=case,
        cell_to_row=active.cell_to_row,
        minimum_inactive_fraction=minimum_inactive_fraction,
    )
    inputs = PropertyInputs(
        reservoir=reservoir_state,
        reservoir_model=reservoir,
        fluid=case.model.fluid,
        temperature=np.require(
            case.initial_state.temperature, dtype=FLOAT, requirements=["C", "W"]
        ),  # type: ignore[arg-type]
        salinity=simulation_workspace.salinity,
        hysteresis=simulation_workspace.hysteresis,
        pvt_region=typing.cast("IntCellArray", simulation_workspace.pvt_region),
        saturation_region=typing.cast("IntCellArray", simulation_workspace.saturation_region),
        region_groups=region_groups,
        pvt_region_groups=restrict_groups_to_active(
            groups=group_cells_by_region(
                saturation_region=typing.cast("IntCellArray", simulation_workspace.pvt_region)
            ),
            cell_to_row=active.cell_to_row,
            minimum_inactive_fraction=minimum_inactive_fraction,
        ),
        endpoints=endpoints,
        leverett_rock=leverett_rock,
        rock_region_cells=RegionCells(),
        frozen_bubble_point_pressure=simulation_workspace.frozen_bubble_point_pressure,
        frozen_dew_point_pressure=simulation_workspace.frozen_dew_point_pressure,
        freeze_saturation_pressure=physics_options.freeze_saturation_pressure,
        capillary_effects_enabled=physics_options.capillary_effects_enabled,
        reference_phase=phase_system.reference_phase,
        reference_pore_volumes=np.asarray(reservoir.pore_volumes, dtype=FLOAT),  # type: ignore[arg-type]
        pore_volumes=np.zeros(n_cells, dtype=FLOAT),
        pore_volume_derivatives=np.zeros(n_cells, dtype=FLOAT),
        transmissibility_multiplier_buffer=np.ones(n_cells, dtype=FLOAT),
        transmissibility_multiplier_derivative_buffer=np.zeros(n_cells, dtype=FLOAT),
        hysteresis_roles=(
            case.model.fluid.satfunc.get_hysteresis_roles()
            if simulation_workspace.hysteresis is not None
            else (True, False)
        ),
        step_start_saturations=(
            np.zeros(n_cells, dtype=FLOAT),  # type: ignore[arg-type]
            np.zeros(n_cells, dtype=FLOAT),  # type: ignore[arg-type]
        ),
    )
    boundary = None
    if case.model.boundary_conditions is not None:
        if simulation_workspace.aquifers is None:
            raise ValidationError(
                "The simulation workspace was built without boundary conditions."
            )
        # A run that has not started yet takes the starting pressures of the faces that remain
        aquifer_state = simulation_workspace.aquifers
        fresh = (aquifer_state.previous_time == aquifer_state.origin_time) & (
            aquifer_state.previous_cumulative_influx == 0.0
        )
        assert compiled_boundary is not None
        starting_pressures = compiled_boundary.aquifers.initial_pressures[fresh]
        aquifer_state.previous_aquifer_pressure[fresh] = starting_pressures
        aquifer_state.previous_boundary_pressure[fresh] = starting_pressures
        boundary = build_boundary_terms(
            compiled=compiled_boundary,
            aquifer_workspace=simulation_workspace.aquifers,
            cell_pressures=np.asarray(state.pressure, dtype=FLOAT),  # type: ignore[arg-type]
        )
        log_event(
            logger,
            logging.DEBUG,
            "boundary_built",
            "Boundary terms: %d aquifer(s).",
            boundary.compiled.aquifers.kinds.shape[0],
            n_aquifers=int(boundary.compiled.aquifers.kinds.shape[0]),
        )

    wells = None
    compiled_wells = case.model.wells
    if compiled_wells is not None and simulation_workspace.wells.bhps.shape[0] == len(
        compiled_wells.names
    ):
        source_wells = case.source_model.wells if case.source_model is not None else None
        names = tuple(compiled_wells.names)
        wells = build_well_terms(
            compiled=compiled_wells,
            workspace=simulation_workspace.wells,
            options=runspec.well_solve,
            cell_center_depths=np.asarray(grid.cell_center_depths, dtype=FLOAT),  # type: ignore[arg-type]
            hydrostatic_scale=gravity_constant,
            cell_to_row=active.cell_to_row,
            get_tubing_performance=(
                (lambda well_row: source_wells.get_tubing_performance(names[well_row]))
                if source_wells is not None
                else None
            ),
            get_column_fluids=make_column_fluids_getter(inputs=inputs),
        )

    n_connections = topology.connections.rows.shape[0]
    logger.debug(
        "Solver workspace: %d unknowns per component set, %d connections, %d wells.",
        n_rows,
        n_connections,
        0 if wells is None else len(wells.compiled.names),
    )
    solver_workspace = SolverWorkspace(
        phase_system=phase_system,
        topology=topology,
        static=static,
        state=variable_state,
        properties=properties,
        system=system,
        inputs=inputs,
        # The solver refreshes the simulation's own caches, so reports read what it last evaluated
        satfunc_cache=simulation_workspace.physics.satfunc,
        pvt_cache=simulation_workspace.physics.pvt,
        regime_buffers=regime_buffers,
        boundary=boundary,
        wells=wells,
        quiescent_source=(
            np.zeros((n_rows, phase_system.n_components), dtype=np.float64)  # type: ignore[arg-type]
            if case.runspec.equilibration_options.quiescent_start
            else None
        ),
        source_terms=(
            np.zeros((n_rows, phase_system.n_components), dtype=np.float64)  # type: ignore[arg-type]
            if any(isinstance(item.action, SetCellSources) for item in case.schedule.items)
            else None
        ),
        upwind=UpwindState(
            last=np.zeros((n_connections, 3), dtype=np.int8),  # type: ignore[arg-type]
            flips=np.zeros((n_connections, 3), dtype=np.int8),  # type: ignore[arg-type]
            frozen=np.zeros((n_connections, 3), dtype=np.int8),  # type: ignore[arg-type]
        ),
        packed_rows=build_packed_rows(phase_system=phase_system, n_rows=n_rows),
        detailed_rows=np.ones(n_rows, dtype=np.bool_),  # type: ignore[arg-type]
        linear_cache={},
        closure_residual=np.zeros(phase_system.n_components, dtype=np.float64),  # type: ignore[arg-type]
        flow_regions=(
            None
            if reservoir.regions is None or reservoir.regions.fluid_in_place_region is None
            else build_flow_regions(
                requested=get_requested_flow_regions(items=case.schedule.items),
                regions=reservoir.regions.fluid_in_place_region,
                row_to_cell=row_to_cell,
                connections=connections,
                stb_to_volume_factor=static.stb_to_volume_factor,
            )
        ),
    )
    if equilibrium_region is not None and np.isnan(connections.threshold_pressure).any():
        resolve_default_threshold_pressures(
            workspace=solver_workspace, equilibrium_region=equilibrium_region
        )
    return solver_workspace


def build_packed_rows(*, phase_system: PhaseSystem, n_rows: Integer) -> PackedRows | None:
    """
    Allocates the packed rows of a model `assemble_packed_rows` takes: oil, water and gas, three
    unknowns, and no pair other than the component in its own phase, the gas dissolved in the oil,
    the oil vaporized in the gas and the water vaporized in the gas. A row is wider by the mobility
    of the last pair when the model has it.

    :param phase_system: The components and unknowns of the model.
    :param n_rows: Number of rows.
    :returns: The packed rows, or `None` for any other model.
    """
    pairs = [(int(component), int(phase)) for component, phase in phase_system.pairs]
    if (
        phase_system.n_components != 3
        or phase_system.n_variables != 3
        or any(component_row < 0 for component_row in phase_system.component_row)
        or not set(pairs) <= set(PACKED_MOBILITY_PLACES)
        or not {(OIL, OIL), (WATER, WATER), (GAS, GAS)} <= set(pairs)
    ):
        return None
    width = PACKED_WIDTH_WITH_VAPORIZED_WATER if (WATER, GAS) in pairs else PACKED_WIDTH
    return PackedRows(
        values=np.zeros((n_rows, width), dtype=np.float64),  # type: ignore[arg-type]
        places=np.array([PACKED_MOBILITY_PLACES[pair] for pair in pairs], dtype=np.int64),  # type: ignore[arg-type]
        has_dissolved_gas=(GAS, OIL) in pairs,
        has_vaporized_oil=(OIL, GAS) in pairs,
        has_vaporized_water=(WATER, GAS) in pairs,
    )


def restrict_groups_to_active(
    *,
    groups: RegionGroups,
    cell_to_row: IntArray[OneDimension],
    minimum_inactive_fraction: Number,
) -> RegionGroups:
    """
    Drops the inactive cells from the groups, so that they are not evaluated at every iteration.

    :param groups: The groups of every cell of the grid.
    :param cell_to_row: Shape `(n_cells,)` the row of each cell, `-1` for an inactive cell.
    :param minimum_inactive_fraction: Part of the grid that must be inactive for the groups to be
        restricted: a group that holds every cell is evaluated on the whole arrays, which is
        cheaper than a gather and a scatter when little would be saved.
    :returns: The groups of the active cells, `groups` itself if few cells are inactive.
    """
    active = cell_to_row >= 0
    if 1.0 - active.mean() < minimum_inactive_fraction:
        return groups

    kept: list[tuple[Integer, Integer, IntCellArray]] = []
    for saturation, imbibition, cells in zip(
        groups.saturation_regions, groups.imbibition_regions, groups.cell_indices, strict=True
    ):
        indices = np.arange(active.size, dtype=np.int64) if cells is None else cells
        indices = indices[active[indices]]
        if indices.size:
            kept.append((saturation, imbibition, typing.cast("IntCellArray", indices)))
    return RegionGroups(
        saturation_regions=tuple(item[0] for item in kept),
        imbibition_regions=tuple(item[1] for item in kept),
        cell_indices=tuple(item[2] for item in kept),
    )


def restrict_satfunc_inputs(
    *,
    simulation_workspace: SimulationWorkspace,
    case: SimulationCase,
    cell_to_row: IntArray[OneDimension],
    minimum_inactive_fraction: Number,
) -> tuple[
    RegionGroups,
    GroupedEndpoints | None,
    tuple[dict[str, NumberArray[OneDimension]] | None, ...] | None,
]:
    """
    The cells the saturation functions are evaluated at, the end-points that scale them and the
    rock arguments of the capillary pressure, for the active cells only: nothing reads the
    curves of a cell that has no row. The end-points and rock arguments line up with each group's
    cells, so they are built again from the restricted groups.

    :param simulation_workspace: The simulation workspace, which has them for every cell.
    :param case: The simulation case.
    :param cell_to_row: Shape `(n_cells,)` the row of each cell, `-1` for an inactive cell.
    :param minimum_inactive_fraction: Part of the grid that must be inactive for the groups to be
        restricted.
    :returns: The region groups, the grouped end-points and the rock arguments by group. The
        workspace's own, if too few cells are inactive for it to be worth it.
    """
    groups = typing.cast("RegionGroups", simulation_workspace.region_groups)
    restricted = restrict_groups_to_active(
        groups=groups,
        cell_to_row=cell_to_row,
        minimum_inactive_fraction=minimum_inactive_fraction,
    )
    if restricted is groups:
        return groups, simulation_workspace.endpoints, simulation_workspace.leverett_rock

    reservoir = case.model.reservoir
    satfunc = case.model.fluid.satfunc
    regions = reservoir.regions
    saturation_region = (
        regions.saturation_region
        if regions is not None and regions.saturation_region is not None
        else np.ones(cell_to_row.shape[0], dtype=np.int32)
    )
    imbibition_region = (
        regions.imbibition_region
        if regions is not None and satfunc.hysteresis is not None
        else None
    )
    endpoint_scaling = build_endpoint_scaling(
        rock=reservoir.rock,
        satfunc=satfunc,
        saturation_region=saturation_region,
        imbibition_region=imbibition_region,
    )
    endpoints = (
        endpoint_scaling.for_groups(region_groups=restricted, satfunc=satfunc)
        if endpoint_scaling is not None
        else None
    )
    leverett_rock = get_leverett_rock_arguments_by_group(
        rock=reservoir.rock, satfunc=satfunc, region_groups=restricted
    )
    return restricted, endpoints, leverett_rock


def get_critical_saturation(
    *, end_points: NumberArray[OneDimension], row_to_cell: IntArray[OneDimension]
) -> FloatArray[OneDimension]:
    """
    Gathers an end-point saturation of the rows for the Appleyard rule.

    :param end_points: The end point of every cell of the grid.
    :param row_to_cell: The grid cell of each row.
    :returns: Shape `(n_rows,)`, `NaN` where the end point is zero, because a saturation that
        reaches zero leaves its regime and the update must be allowed to take it there.
    """
    critical = np.asarray(end_points, dtype=FLOAT)[row_to_cell].copy()
    critical[critical <= 0.0] = np.nan
    return typing.cast("FloatArray[OneDimension]", critical)


def get_surface_densities(
    *, case: SimulationCase, row_to_cell: IntArray[OneDimension]
) -> FloatArray[TwoDimensions]:
    """Gathers each row's stock-tank oil, water and gas densities from its PVT region."""
    regions = case.model.reservoir.regions
    pvt = case.model.fluid.pvt
    pvt_region = (
        regions.pvt_region
        if regions is not None and regions.pvt_region is not None
        else np.ones(case.model.reservoir.grid.n_cells, dtype=np.int32)
    )
    by_region: dict[Integer, tuple[Number, Number, Number]] = {}
    for number in np.unique(pvt_region[row_to_cell]):
        static = pvt.region(int(number)).static
        by_region[int(number)] = tuple(  # type: ignore[assignment]
            np.nan if value is None else value
            for value in (
                static.stock_tank_oil_density,
                static.stock_tank_water_density,
                static.stock_tank_gas_density,
            )
        )
    densities = np.empty((len(row_to_cell), 3), dtype=FLOAT)
    for number, values in by_region.items():
        for index, name in ((0, "oil"), (1, "water"), (2, "gas")):
            if getattr(case.runspec.phases, name) and np.isnan(values[index]):
                raise ValidationError(
                    f"PVT region {number} has no stock-tank {name} density, which the implicit "
                    "solver needs."
                )
        densities[pvt_region[row_to_cell] == number] = values
    return densities


def get_reference_densities(
    *,
    phase_system: PhaseSystem,
    pvt_cache: typing.Any,
    reference_pore_volumes: FloatArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
) -> FloatArray[OneDimension]:
    """Pore-volume-weighted initial density of each component's own phase."""
    fields = {
        "oil": pvt_cache.oil_density,
        "water": pvt_cache.water_density,
        "gas": pvt_cache.gas_density,
    }
    result = np.empty(phase_system.n_components, dtype=FLOAT)
    for index, component in enumerate(phase_system.components):
        density = np.asarray(fields[component.value], dtype=FLOAT)[row_to_cell]
        usable = np.isfinite(density) & (density > 0.0)
        result[index] = (
            np.average(density[usable], weights=reference_pore_volumes[usable])
            if usable.any()
            else np.nan
        )
    return result
