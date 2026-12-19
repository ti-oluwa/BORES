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

import typing
import warnings

import numba
import numpy as np

from bores.blackoil.pvt.data import get_stb_to_volume_factor
from bores.constants import c
from bores.errors import ValidationError
from bores.simulation.case import SimulationCase
from bores.simulation.workspace import SimulationWorkspace
from bores.solvers.formulation import (
    Formulation,
    PhaseSystem,
    VariableTag,
    build_phase_system,
    regime_flags_from_tag,
)
from bores.solvers.topology import (
    ActiveCells,
    BlockPattern,
    Connections,
    RowConnections,
    build_active_cell_map,
    build_active_mask,
    build_block_pattern,
    build_connections,
    build_row_connections,
)
from bores.solvers.variables import pack_variables
from bores.types import (
    Boolean,
    BooleanArray,
    FloatArray,
    IntArray,
    Integer,
    Number,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)
from bores.utils import get_darcy_flow_constant, get_hydrostatic_gradient_factor

__all__ = [
    "CellProperties",
    "LinearSystem",
    "RegimeBuffers",
    "SolverWorkspace",
    "StaticTerms",
    "Topology",
    "VariableState",
    "assign_initial_tags",
    "build_solver_workspace",
]

SATURATION_EPSILON = 1e-6
"""Relative distance from the saturated value below which a cell counts as undersaturated."""

FLOAT = np.float64
TAG_DTYPE = np.int8


class Topology(typing.NamedTuple):
    """Which rows exist and how they are connected."""

    active: ActiveCells
    connections: Connections
    pattern: BlockPattern
    row_connections: RowConnections


class StaticTerms(typing.NamedTuple):
    """What does not change during a run."""

    reference_pore_volumes: FloatArray[OneDimension]
    """Shape `(n_rows,)`. Pore volume at the rock's reference pressure."""

    inverse_reference_pore_volumes: FloatArray[OneDimension]
    """Shape `(n_rows,)`. `1 / reference_pore_volumes`, so that a division is a multiplication."""

    surface_densities: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Stock-tank densities in oil, water, gas order, `NaN` where unknown."""

    reference_densities: FloatArray[OneDimension]
    """
    Shape `(n_components,)`. The density each component's mass is measured against. It is the
    pore-volume-weighted initial phase density of the component's own phase, a stand-in until the
    residual supplies the component molar densities.
    """

    darcy_constant: Number
    """Turns a geometric transmissibility into a flow transmissibility."""

    gravity_constant: Number
    """Pressure of a unit column of unit density."""

    stb_to_volume_factor: Number
    """Volume of one stock-tank barrel in the volume unit of reservoir rates."""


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

    step_start_solution_gor: FloatArray[OneDimension]
    """Shape `(n_rows,)`. `Rs` at the start of the step, for the limit on its increase."""

    step_start_vaporized_oil_ratio: FloatArray[OneDimension]
    """Shape `(n_rows,)`. `Rv` at the start of the step."""


class CellProperties(typing.NamedTuple):
    """Per-row properties and their derivatives with respect to the unknowns. Filled by the residual."""

    phase_pressures: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Pressure of the oil, water and gas phases."""

    phase_pressure_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    densities: FloatArray[TwoDimensions]
    """Shape `(n_rows, 3)`. Phase densities."""

    density_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, 3, n_variables)`."""

    mobilities: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_pairs)`. One mobility `xi * kr / mu` per (component, phase) pair."""

    mobility_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, n_pairs, n_variables)`."""

    mass: FloatArray[TwoDimensions]
    """Shape `(n_rows, n_components)`. The accumulation of each component."""

    mass_derivatives: FloatArray[ThreeDimensions]
    """Shape `(n_rows, n_components, n_variables)`."""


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
    gas_is_saturated: BooleanArray[OneDimension]
    water_is_saturated: BooleanArray[OneDimension]


class SolverWorkspace(typing.NamedTuple):
    """Everything the implicit solver keeps for a run."""

    phase_system: PhaseSystem
    formulation: Formulation
    topology: Topology
    static: StaticTerms
    state: VariableState
    properties: CellProperties
    system: LinearSystem

    regime_buffers: RegimeBuffers
    """Full-grid oil, gas and water `is_saturated` flags, for `compute_pvt_cache`."""


@numba.njit(cache=True)
def assign_initial_tags(
    gas_saturation: FloatArray[OneDimension],
    oil_saturation: FloatArray[OneDimension],
    solution_gor: FloatArray[OneDimension],
    vaporized_oil_ratio: FloatArray[OneDimension],
    gas_solubility_in_water: FloatArray[OneDimension],
    saturated_solution_gor: FloatArray[OneDimension],
    saturated_vaporized_oil_ratio: FloatArray[OneDimension],
    saturated_gas_solubility_in_water: FloatArray[OneDimension],
    has_oil_and_gas: Boolean,
    allow_undersaturated_oil: bool,
    allow_undersaturated_gas: bool,
    allow_undersaturated_water: bool,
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
    A tag the system does not allow is never given.

    All arrays are per row: the caller gathers the cell values through `row_to_cell`.
    """
    for row in range(out_tag.shape[0]):
        has_gas = gas_saturation[row] > gas_presence_saturation
        out_tag[row] = VariableTag.SATURATED
        if has_oil_and_gas:
            has_mobile_oil = oil_saturation[row] > oil_presence_saturation
            below_dew = vaporized_oil_ratio[row] < saturated_vaporized_oil_ratio[row] * (
                1.0 - SATURATION_EPSILON
            )
            below_bubble = solution_gor[row] < saturated_solution_gor[row] * (
                1.0 - SATURATION_EPSILON
            )
            if allow_undersaturated_gas and not has_mobile_oil and has_gas and below_dew:
                out_tag[row] = VariableTag.UNDERSATURATED_GAS
            elif has_gas:
                out_tag[row] = VariableTag.SATURATED
            elif allow_undersaturated_oil and has_mobile_oil and below_bubble:
                out_tag[row] = VariableTag.UNDERSATURATED_OIL
        elif allow_undersaturated_water and not has_gas:
            if gas_solubility_in_water[row] < saturated_gas_solubility_in_water[row] * (
                1.0 - SATURATION_EPSILON
            ):
                out_tag[row] = VariableTag.UNDERSATURATED_WATER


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


def build_solver_workspace(
    *,
    case: SimulationCase,
    simulation_workspace: SimulationWorkspace,
    formulation: Formulation = Formulation.FULLY_IMPLICIT,
) -> SolverWorkspace:
    """
    Allocates everything the implicit solver needs and sets its initial unknowns and tags.

    :param case: The case, supplying the reservoir, phases and options.
    :param simulation_workspace: The run's workspace, whose state and PVT cache give the initial
        unknowns and the saturated ratios the tags are decided against.
    :param formulation: How the equations are discretized in time. Only `FULLY_IMPLICIT` exists.
    :returns: The solver workspace, with `x` and `tag` set from the initial state.
    :raises NotImplementedError: For any formulation but `FULLY_IMPLICIT`.
    :raises ValidationError: If the case has options the solver does not support.
    """
    if formulation is not Formulation.FULLY_IMPLICIT:
        raise NotImplementedError(f"The {formulation.value!r} formulation is not implemented.")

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
        grid=grid, reservoir=reservoir, minimum_pore_volume=physics_options.minimum_pore_volume
    )
    active = build_active_cell_map(active_mask=active_mask)
    darcy_constant = get_darcy_flow_constant(unit_system)
    gravity_constant = get_hydrostatic_gradient_factor(unit_system)
    connections = build_connections(
        grid=grid,
        transmissibilities=reservoir.transmissibilities,
        active=active,
        darcy_constant=darcy_constant,
        gravity_constant=gravity_constant,
    )
    pattern = build_block_pattern(n_rows=active.n_rows, connections=connections)
    row_connections = build_row_connections(
        n_rows=active.n_rows, connections=connections, pattern=pattern
    )
    topology = Topology(
        active=active, connections=connections, pattern=pattern, row_connections=row_connections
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
        return np.ascontiguousarray(np.asarray(array, dtype=FLOAT)[row_to_cell])

    static = StaticTerms(
        reference_pore_volumes=reference_pore_volumes,
        inverse_reference_pore_volumes=1.0 / reference_pore_volumes,
        surface_densities=get_surface_densities(case=case, row_to_cell=row_to_cell),
        reference_densities=get_reference_densities(
            phase_system=phase_system,
            pvt_cache=pvt_cache,
            reference_pore_volumes=reference_pore_volumes,
            row_to_cell=row_to_cell,
        ),
        darcy_constant=darcy_constant,
        gravity_constant=gravity_constant,
        stb_to_volume_factor=get_stb_to_volume_factor(unit_system),
    )

    tag = np.zeros(n_rows, dtype=TAG_DTYPE)
    options = runspec.phase_options
    assign_initial_tags(
        gas_saturation=gather(state.gas_saturation),
        oil_saturation=gather(state.oil_saturation),
        solution_gor=gather(state.solution_gor),
        vaporized_oil_ratio=gather(state.vaporized_oil_gas_ratio),
        gas_solubility_in_water=gather(state.gas_solubility_in_water),
        saturated_solution_gor=gather(pvt_cache.saturated_solution_gas_oil_ratio),
        saturated_vaporized_oil_ratio=gather(pvt_cache.saturated_vaporized_oil_gas_ratio),
        saturated_gas_solubility_in_water=gather(pvt_cache.water_gas_solubility_ratio),
        has_oil_and_gas=phases.oil and phases.gas,
        allow_undersaturated_oil=VariableTag.UNDERSATURATED_OIL in phase_system.allowed_tags,
        allow_undersaturated_gas=VariableTag.UNDERSATURATED_GAS in phase_system.allowed_tags,
        allow_undersaturated_water=VariableTag.UNDERSATURATED_WATER in phase_system.allowed_tags,
        oil_presence_saturation=(
            c.OIL_PRESENCE_SATURATION
            if options.oil_presence_saturation is None
            else options.oil_presence_saturation
        ),
        gas_presence_saturation=(
            c.GAS_PRESENCE_SATURATION
            if options.gas_presence_saturation is None
            else options.gas_presence_saturation
        ),
        out_tag=tag,
    )

    x = np.empty((n_rows, n_variables), dtype=FLOAT)
    pack_variables(
        pressure=np.asarray(state.pressure, dtype=FLOAT),
        water_saturation=np.asarray(state.water_saturation, dtype=FLOAT),
        gas_saturation=np.asarray(state.gas_saturation, dtype=FLOAT),
        solution_gor=np.asarray(state.solution_gor, dtype=FLOAT),
        vaporized_oil_ratio=np.asarray(state.vaporized_oil_gas_ratio, dtype=FLOAT),
        gas_solubility_in_water=np.asarray(state.gas_solubility_in_water, dtype=FLOAT),
        tag=tag,
        row_to_cell=row_to_cell,
        water_column=phase_system.water_column,
        switch_column=phase_system.switch_column,
        out_x=x,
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
        x=x,
        tag=tag,
        switch_count=np.zeros(n_rows, dtype=TAG_DTYPE),
        step_start_x=x.copy(),
        step_start_tag=tag.copy(),
        step_start_mass=np.empty((n_rows, n_components), dtype=FLOAT),
        step_start_solution_gor=gather(state.solution_gor),
        step_start_vaporized_oil_ratio=gather(state.vaporized_oil_gas_ratio),
    )
    properties = CellProperties(
        phase_pressures=np.empty((n_rows, 3), dtype=FLOAT),
        phase_pressure_derivatives=np.empty((n_rows, 3, n_variables), dtype=FLOAT),
        densities=np.empty((n_rows, 3), dtype=FLOAT),
        density_derivatives=np.empty((n_rows, 3, n_variables), dtype=FLOAT),
        mobilities=np.empty((n_rows, n_pairs), dtype=FLOAT),
        mobility_derivatives=np.empty((n_rows, n_pairs, n_variables), dtype=FLOAT),
        mass=np.empty((n_rows, n_components), dtype=FLOAT),
        mass_derivatives=np.empty((n_rows, n_components, n_variables), dtype=FLOAT),
    )
    system = LinearSystem(
        block_values=np.zeros((pattern.indices.shape[0], n_variables, n_variables), dtype=FLOAT),
        residual=np.empty((n_rows, n_components), dtype=FLOAT),
        update=np.empty((n_rows, n_variables), dtype=FLOAT),
    )
    return SolverWorkspace(
        phase_system=phase_system,
        formulation=formulation,
        topology=topology,
        static=static,
        state=variable_state,
        properties=properties,
        system=system,
        regime_buffers=regime_buffers,
    )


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
