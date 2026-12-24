"""
The residual and the block Jacobian of the implicit system, wells aside. The boundary terms are
added by `solvers.boundary` after the rows are filled.

For row `i` and component `c`, with `M` the accumulation and `F` the flux across a connection
(positive from its owner to its neighbour):

    R[i, c] = (M[i, c] - M_n[i, c]) / dt + sum over connections of  sign * F[c]
    F[c]    = T * m * sum over phases a of  Lambda[c, a][upwind] * dPhi[a]
    dPhi[a] = (p_a,owner - p_a,neighbour) - 0.5 * (rho_a,owner + rho_a,neighbour) * depth_difference

`T` is the connection transmissibility, `m` the mean of the two cells' `ROCKTAB` multipliers, and
the upwind cell of a phase is the owner when `dPhi >= 0` and the neighbour otherwise. Every
equation is multiplied by the inverse reference density of its component, so the three residuals
are volumes and comparable.

**One kernel, parallel over rows.** A row visits each of its connections and computes the flux in
the connection's own orientation (owner first), whichever side the row is on. The two rows of a
connection therefore compute bitwise the same flux, and each writes only its own residual row and
its own block row, so no atomics are needed. The Jacobian block `[c, j]` is
`d R[c] / d x[j]`.
"""

import typing

import numba
import numpy as np

from bores.solvers.wells import record_wells_step_start, set_history_targets
from bores.solvers.workspace import CellProperties, SolverWorkspace, VariableState
from bores.types import (
    Boolean,
    FloatArray,
    IntArray,
    Integer,
    Number,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)

__all__ = [
    "assemble_interior",
    "assemble_rows",
    "assemble_system",
    "begin_step",
    "freeze_upwind_directions",
    "update_upwind_directions",
]

OIL, WATER, GAS = 0, 1, 2


def begin_step(*, workspace: SolverWorkspace, time_step_size: Number | None = None) -> Boolean:
    """
    Records the state a step starts from: the unknowns, the tags and the accumulation `M_n`.

    Call it once per step attempt, with `workspace.state.x` and `tag` at the step's start. If the
    case limits the rise of `Rs` or `Rv` (`DRSDT`, `DRVDT`), the start is evaluated with each ratio
    held at what the last accepted step left it, and then the step's ceilings are set.

    :param workspace: The solver workspace.
    :param time_step_size: The step size, which the ceilings of the ratio limits need. Without it
        the limits are not applied.
    :returns: Whether what was evaluated at the start holds for the first assembly of the step,
        which is at the same iterate: it does unless the step's ceilings differ from the ones the
        evaluation was capped by. Nothing may change the iterate before that assembly if it is
        relied on.
    """
    from bores.solvers.properties import evaluate_properties
    from bores.solvers.ratio_limits import limits_active, set_ceilings, start_step_ceilings

    limited = time_step_size is not None and limits_active(workspace=workspace)
    if limited:
        start_step_ceilings(workspace=workspace)

    state = workspace.state
    if not limited and workspace.inputs.hysteresis is None and holds_evaluation(state=state):
        # The converged iterate of the last step was evaluated in full and nothing that enters
        # the properties has changed since: its caches and properties are this start's
        state.properties_current[0] = False
    else:
        # The iterate a failed step left is not this step's start
        state.properties_current[0] = False
        evaluate_properties(workspace=workspace)

    start_ceilings = (
        (state.solution_gor_ceiling.copy(), state.vaporized_oil_ratio_ceiling.copy())
        if limited
        else None
    )
    np.copyto(state.step_start_x, state.x)
    np.copyto(state.step_start_tag, state.tag)
    np.copyto(state.step_start_mass, workspace.properties.mass)
    record_wells_step_start(terms=workspace.wells)
    set_history_targets(workspace=workspace)
    previous = workspace.inputs.step_start_saturations
    if previous is not None:
        reservoir = workspace.inputs.reservoir
        np.copyto(previous[0], reservoir.water_saturation)
        np.copyto(previous[1], reservoir.gas_saturation)

    state.switch_count[:] = 0
    if workspace.upwind is not None:
        for array in workspace.upwind:
            array[:] = 0

    if limited:
        set_ceilings(workspace=workspace, time_step_size=typing.cast("Number", time_step_size))

    # The first assembly of the step is at this same iterate, so what was evaluated above serves
    # it, unless the step's ceilings differ from the ones the evaluation was capped by
    assert start_ceilings is not None or not limited
    return start_ceilings is None or (
        np.array_equal(start_ceilings[0], state.solution_gor_ceiling)
        and np.array_equal(start_ceilings[1], state.vaporized_oil_ratio_ceiling)
    )


def holds_evaluation(*, state: VariableState) -> Boolean:
    """
    Whether the caches and properties were last evaluated in full at the current iterate.

    :param state: The solver state.
    :returns: `True` if they were, for exactly this `x` and `tag`.
    """
    return bool(
        state.evaluated[0]
        and np.array_equal(state.evaluated_x, state.x)
        and np.array_equal(state.evaluated_tag, state.tag)
    )


UPWIND_FLIP_LIMIT = 2
"""How many times a connection's upwind direction may change in a step before it is held."""


def freeze_upwind_directions(*, workspace: SolverWorkspace) -> None:
    """
    Holds the upwind direction of a connection and phase that keeps flipping between iterates.

    A flux that changes upwind cell between iterates jumps between two mobilities, and Newton can
    oscillate across the flip. After a direction changes more than `UPWIND_FLIP_LIMIT` times in a
    step it is held for the rest of the step. The counters start again each step.

    :param workspace: The solver workspace, with its properties evaluated at the iterate.
    """
    state = workspace.upwind
    connections = workspace.topology.connections
    if state is None or connections.rows.shape[0] == 0:
        return
    update_upwind_directions(
        connection_rows=connections.rows,
        depth_difference=connections.depth_difference,
        phase_pressures=workspace.properties.phase_pressures,
        densities=workspace.properties.densities,
        flip_limit=UPWIND_FLIP_LIMIT,
        out_last=state.last,
        out_flips=state.flips,
        out_frozen=state.frozen,
    )


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def update_upwind_directions(
    *,
    connection_rows: IntArray[TwoDimensions],
    depth_difference: FloatArray[OneDimension],
    phase_pressures: FloatArray[TwoDimensions],
    densities: FloatArray[TwoDimensions],
    flip_limit: Integer,
    out_last: IntArray[TwoDimensions],
    out_flips: IntArray[TwoDimensions],
    out_frozen: IntArray[TwoDimensions],
) -> None:
    """
    Counts the changes of upwind direction of every connection and phase, and freezes a direction
    that changed more than `flip_limit` times.

    :param connection_rows: Shape `(n_connections, 2)` owner and neighbour row.
    :param depth_difference: Shape `(n_connections,)` `gamma * (depth_owner - depth_neighbour)`.
    :param phase_pressures: Shape `(n_rows, 3)` phase pressures at the iterate.
    :param densities: Shape `(n_rows, 3)` phase densities at the iterate.
    :param flip_limit: The most changes allowed before the direction is held.
    :param out_last: `UpwindState.last`, updated.
    :param out_flips: `UpwindState.flips`, updated.
    :param out_frozen: `UpwindState.frozen`, updated.
    """
    for connection in numba.prange(connection_rows.shape[0]):
        owner = connection_rows[connection, 0]
        neighbour = connection_rows[connection, 1]
        for phase in range(3):
            if out_frozen[connection, phase] != 0:
                continue

            potential = (
                phase_pressures[owner, phase]
                - phase_pressures[neighbour, phase]
                - 0.5
                * (densities[owner, phase] + densities[neighbour, phase])
                * depth_difference[connection]
            )
            direction = 1 if potential >= 0.0 else -1
            previous = out_last[connection, phase]
            if previous != 0 and previous != direction:
                out_flips[connection, phase] += 1
                if out_flips[connection, phase] > flip_limit:
                    out_frozen[connection, phase] = direction
            out_last[connection, phase] = direction


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def release_upwind_directions(
    *,
    connection_rows: IntArray[TwoDimensions],
    depth_difference: FloatArray[OneDimension],
    phase_pressures: FloatArray[TwoDimensions],
    densities: FloatArray[TwoDimensions],
    out_last: IntArray[TwoDimensions],
    out_flips: IntArray[TwoDimensions],
    out_frozen: IntArray[TwoDimensions],
) -> Integer:
    """
    Frees every held direction that is not the one the iterate's potential gives.

    :param connection_rows: Shape `(n_connections, 2)` owner and neighbour row.
    :param depth_difference: Shape `(n_connections,)` `gamma * (depth_owner - depth_neighbour)`.
    :param phase_pressures: Shape `(n_rows, 3)` phase pressures at the iterate.
    :param densities: Shape `(n_rows, 3)` phase densities at the iterate.
    :param out_last: `UpwindState.last`, set to the free direction of a released entry.
    :param out_flips: `UpwindState.flips`, zeroed for a released entry.
    :param out_frozen: `UpwindState.frozen`, zeroed for a released entry.
    :returns: How many directions were released.
    """
    released = 0
    for connection in numba.prange(connection_rows.shape[0]):
        owner = connection_rows[connection, 0]
        neighbour = connection_rows[connection, 1]
        for phase in range(3):
            held = out_frozen[connection, phase]
            if held == 0:
                continue

            potential = (
                phase_pressures[owner, phase]
                - phase_pressures[neighbour, phase]
                - 0.5
                * (densities[owner, phase] + densities[neighbour, phase])
                * depth_difference[connection]
            )
            direction = 1 if potential >= 0.0 else -1
            if direction != held:
                out_frozen[connection, phase] = 0
                out_flips[connection, phase] = 0
                out_last[connection, phase] = direction
                released += 1
    return released


def release_misaligned_upwind(*, workspace: SolverWorkspace) -> Integer:
    """
    Frees the held upwind directions that disagree with the potentials of the iterate.

    A direction is held to stop Newton oscillating across a flip, but a converged state whose
    held direction is against its own potential is not the upwind solution. The caller iterates
    on once after freeing them.

    :param workspace: The solver workspace, with its properties evaluated at the iterate.
    :returns: How many directions were freed.
    """
    state = workspace.upwind
    connections = workspace.topology.connections
    if state is None or connections.rows.shape[0] == 0:
        return 0
    return int(
        release_upwind_directions(
            connection_rows=connections.rows,
            depth_difference=connections.depth_difference,
            phase_pressures=workspace.properties.phase_pressures,
            densities=workspace.properties.densities,
            out_last=state.last,
            out_flips=state.flips,
            out_frozen=state.frozen,
        )
    )


def assemble_interior(*, workspace: SolverWorkspace, time_step_size: Number) -> None:
    """
    Evaluates the properties and assembles the accumulation and the flux between cells, without the
    boundary, the wells or the quiescent source.

    :param workspace: The solver workspace. Its `system.residual` and `system.block_values` are
        overwritten.
    :param time_step_size: The step size `dt`.
    """
    from bores.solvers.properties import evaluate_properties

    evaluate_properties(workspace=workspace)
    system = workspace.phase_system
    topology = workspace.topology
    freeze_upwind_directions(workspace=workspace)
    assemble_rows(
        pairs=system.pairs,
        component_row=system.component_row,
        has_oil=system.component_row[OIL] >= 0,
        has_water=system.component_row[WATER] >= 0,
        has_gas=system.component_row[GAS] >= 0,
        time_step_size=time_step_size,
        step_start_mass=workspace.state.step_start_mass,
        inverse_reference_densities=workspace.static.inverse_reference_densities,
        connection_rows=topology.connections.rows,
        transmissibility=topology.connections.transmissibility,
        depth_difference=topology.connections.depth_difference,
        row_indptr=topology.row_connections.indptr,
        row_connection=topology.row_connections.connection,
        row_sign=topology.row_connections.sign,
        row_slot=topology.row_connections.slot,
        pattern_indptr=topology.pattern.indptr,
        diagonal_slot=topology.pattern.diagonal_slot,
        frozen_upwind=workspace.upwind.frozen,  # type: ignore[union-attr]
        properties=workspace.properties,
        out_residual=workspace.system.residual,
        out_blocks=workspace.system.block_values,
    )


def assemble_system(
    *,
    workspace: SolverWorkspace,
    time_step_size: Number,
    time: Number = 0.0,
    relax_wells: Boolean = False,
) -> None:
    """
    Evaluates the properties at `workspace.state.x` and assembles the residual and Jacobian.

    :param workspace: The solver workspace. Its `system.residual` and `system.block_values` are
        overwritten.
    :param time_step_size: The step size `dt`.
    :param time: The time at the end of the step. Only an aquifer reads it.
    :param relax_wells: Whether the wells are solved to the relaxed tolerance of their spec rather
        than the strict one, which a Newton loop asks for after its first few iterations.
    """
    from bores.solvers.boundary import assemble_boundary
    from bores.solvers.wells import couple_wells

    assemble_interior(workspace=workspace, time_step_size=time_step_size)
    if workspace.quiescent_source is not None:
        workspace.system.residual[:] -= workspace.quiescent_source

    assemble_boundary(workspace=workspace, time=time)
    couple_wells(workspace=workspace, relax_wells=relax_wells)


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def assemble_rows(
    *,
    pairs: IntArray[TwoDimensions],
    component_row: IntArray[OneDimension],
    has_oil: Boolean,
    has_water: Boolean,
    has_gas: Boolean,
    time_step_size: Number,
    step_start_mass: FloatArray[TwoDimensions],
    inverse_reference_densities: FloatArray[OneDimension],
    connection_rows: IntArray[TwoDimensions],
    transmissibility: FloatArray[OneDimension],
    depth_difference: FloatArray[OneDimension],
    row_indptr: IntArray[OneDimension],
    row_connection: IntArray[OneDimension],
    row_sign: IntArray[OneDimension],
    row_slot: IntArray[OneDimension],
    pattern_indptr: IntArray[OneDimension],
    diagonal_slot: IntArray[OneDimension],
    frozen_upwind: IntArray[TwoDimensions],
    properties: CellProperties,
    out_residual: FloatArray[TwoDimensions],
    out_blocks: FloatArray[ThreeDimensions],
) -> None:
    """
    Fills the residual and the block Jacobian of every row.

    :param pairs: Shape `(n_pairs, 2)` (component, phase) pairs, `PhaseSystem.pairs`.
    :param component_row: Shape `(3,)` equation of oil, water and gas, -1 if absent.
    :param has_oil: Whether the system has oil.
    :param has_water: Whether the system has water.
    :param has_gas: Whether the system has gas.
    :param time_step_size: The step size.
    :param step_start_mass: Shape `(n_rows, n_components)` accumulation at the step's start.
    :param inverse_reference_densities: Shape `(n_components,)` equation scale.
    :param connection_rows: Shape `(n_connections, 2)` owner and neighbour row.
    :param transmissibility: Shape `(n_connections,)` flow transmissibility.
    :param depth_difference: Shape `(n_connections,)` `gamma * (depth_owner - depth_neighbour)`.
    :param row_indptr: `RowConnections.indptr`.
    :param row_connection: `RowConnections.connection`.
    :param row_sign: `RowConnections.sign`.
    :param row_slot: `RowConnections.slot`.
    :param pattern_indptr: `BlockPattern.indptr`.
    :param diagonal_slot: `BlockPattern.diagonal_slot`.
    :param frozen_upwind: `UpwindState.frozen`, the direction held for a connection and phase, 0 if
        it follows the sign of the potential.
    :param properties: The cell properties evaluated at the current iterate.
    :param out_residual: Shape `(n_rows, n_components)`, written.
    :param out_blocks: Shape `(n_blocks, n_variables, n_variables)`, written.
    """
    residual = out_residual
    blocks = out_blocks
    n_rows = residual.shape[0]
    n_variables = blocks.shape[1]
    n_pairs = pairs.shape[0]
    n_components = residual.shape[1]
    mass = properties.mass
    mass_derivatives = properties.mass_derivatives
    pressures = properties.phase_pressures
    pressure_derivatives = properties.phase_pressure_derivatives
    densities = properties.densities
    density_derivatives = properties.density_derivatives
    mobilities = properties.mobilities
    mobility_derivatives = properties.mobility_derivatives
    multipliers = properties.transmissibility_multipliers
    multiplier_derivatives = properties.transmissibility_multiplier_derivatives

    for row in numba.prange(n_rows):
        diagonal = diagonal_slot[row]
        for slot in range(pattern_indptr[row], pattern_indptr[row + 1]):
            for c in range(n_variables):
                for j in range(n_variables):
                    blocks[slot, c, j] = 0.0

        for equation in range(n_components):
            scale = inverse_reference_densities[equation]
            residual[row, equation] = (
                scale * (mass[row, equation] - step_start_mass[row, equation]) / time_step_size
            )
            for j in range(n_variables):
                blocks[diagonal, equation, j] = (
                    scale * mass_derivatives[row, equation, j] / time_step_size
                )

        for entry in range(row_indptr[row], row_indptr[row + 1]):
            connection = row_connection[entry]
            sign = row_sign[entry]
            off_slot = row_slot[entry]
            owner = connection_rows[connection, 0]
            neighbour = connection_rows[connection, 1]
            multiplier = 0.5 * (multipliers[owner] + multipliers[neighbour])
            weight = transmissibility[connection] * multiplier
            slope_owner = 0.5 * transmissibility[connection] * multiplier_derivatives[owner]
            slope_neighbour = (
                0.5 * transmissibility[connection] * multiplier_derivatives[neighbour]
            )
            depth = depth_difference[connection]

            for phase in range(3):
                if phase == OIL and not has_oil:
                    continue
                if phase == WATER and not has_water:
                    continue
                if phase == GAS and not has_gas:
                    continue
                potential = (
                    pressures[owner, phase]
                    - pressures[neighbour, phase]
                    - 0.5 * (densities[owner, phase] + densities[neighbour, phase]) * depth
                )
                held = frozen_upwind[connection, phase]
                if held > 0:
                    upwind = owner
                elif held < 0:
                    upwind = neighbour
                else:
                    upwind = owner if potential >= 0.0 else neighbour

                for pair in range(n_pairs):
                    if pairs[pair, 1] != phase:
                        continue

                    equation = component_row[pairs[pair, 0]]
                    scale = inverse_reference_densities[equation]
                    mobility = mobilities[upwind, pair]
                    flux = mobility * potential
                    residual[row, equation] += sign * scale * weight * flux
                    for j in range(n_variables):
                        d_potential_owner = (
                            pressure_derivatives[owner, phase, j]
                            - 0.5 * density_derivatives[owner, phase, j] * depth
                        )
                        d_potential_neighbour = (
                            -pressure_derivatives[neighbour, phase, j]
                            - 0.5 * density_derivatives[neighbour, phase, j] * depth
                        )
                        d_owner = mobility * d_potential_owner
                        d_neighbour = mobility * d_potential_neighbour
                        if upwind == owner:
                            d_owner += mobility_derivatives[owner, pair, j] * potential
                        else:
                            d_neighbour += mobility_derivatives[neighbour, pair, j] * potential

                        d_owner *= weight
                        d_neighbour *= weight
                        if j == 0:
                            d_owner += slope_owner * flux
                            d_neighbour += slope_neighbour * flux

                        if sign > 0:
                            blocks[diagonal, equation, j] += scale * d_owner
                            blocks[off_slot, equation, j] += scale * d_neighbour
                        else:
                            blocks[diagonal, equation, j] -= scale * d_neighbour
                            blocks[off_slot, equation, j] -= scale * d_owner
