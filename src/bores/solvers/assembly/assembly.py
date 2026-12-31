"""
The residual and the block Jacobian of the implicit system, wells aside. The boundary terms are
added by `solvers.boundary` after the rows are filled.

For row `i` and component `c`, with `M` the accumulation and `F` the flux across a connection
(positive from its owner to its neighbour):

    R[i, c] = (M[i, c] - M_n[i, c]) / dt + sum over connections of  sign * F[c]
    F[c]    = T * m * sum over phases a of  Lambda[c, a][upwind] * dPhi[a]
    dPhi[a] = (p_a,owner - p_a,neighbour) - 0.5 * (rho_a,owner + rho_a,neighbour) * depth_difference

`T` is the connection transmissibility, `m` the mean of the two cells' `ROCKTAB` multipliers, and
the upwind cell of a phase is the owner when `dPhi >= 0` and the neighbour otherwise. A connection
with a threshold pressure `P` drives each phase with `dPhi - sign(dPhi) * P` when `|dPhi| > P` and
with nothing else, so no phase flows while its potential difference is within the threshold; the
Jacobian is that of the branch in force, and zero within the threshold. Every
equation is multiplied by the inverse reference density of its component, so the three residuals
are volumes and comparable.

**One kernel, parallel over rows.** A row visits each of its connections and computes the flux in
the connection's own orientation (owner first), whichever side the row is on. The two rows of a
connection therefore compute bitwise the same flux, and each writes only its own residual row and
its own block row, so no atomics are needed. The Jacobian block `[c, j]` is
`d R[c] / d x[j]`.

References:
    Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
        London.
    Peaceman, D. W. (1977). Fundamentals of Numerical Reservoir Simulation. Elsevier, Amsterdam.

Method: the two-point flux approximation with single-point upstream weighting of the mobilities,
and the potential of each phase with the average of the two cells' densities times the depth
difference, as written in the module's formulas.
"""

import typing

import numba
import numpy as np

from bores.solvers.assembly.wells import record_wells_step_start, set_history_targets
from bores.solvers.workspace import (
    PACKED_MOBILITY_PLACES,
    PACKED_MULTIPLIER,
    CellProperties,
    SolverWorkspace,
    VariableState,
)
from bores.types import (
    Boolean,
    FloatArray,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)

__all__ = [
    "assemble_interior",
    "assemble_packed_rows",
    "assemble_rows",
    "assemble_system",
    "begin_step",
    "freeze_upwind_directions",
    "update_upwind_directions",
]

OIL, WATER, GAS = 0, 1, 2

PACKED_OIL_IN_OIL = PACKED_MOBILITY_PLACES[OIL, OIL]
PACKED_WATER_IN_WATER = PACKED_MOBILITY_PLACES[WATER, WATER]
PACKED_GAS_IN_GAS = PACKED_MOBILITY_PLACES[GAS, GAS]
PACKED_GAS_IN_OIL = PACKED_MOBILITY_PLACES[GAS, OIL]
PACKED_OIL_IN_GAS = PACKED_MOBILITY_PLACES[OIL, GAS]
PACKED_WATER_IN_GAS = PACKED_MOBILITY_PLACES[WATER, GAS]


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
    from bores.solvers.assembly.properties import evaluate_properties
    from bores.solvers.unknowns.ratio_limits import (
        limits_active,
        set_ceilings,
        start_step_ceilings,
    )

    limited = time_step_size is not None and limits_active(workspace=workspace)
    if limited:
        start_step_ceilings(workspace=workspace)

    state = workspace.state
    # With hysteresis the properties are evaluated again at the converged unknowns, now with the
    # history of the step that ended, and so give another mass than the step ended with. That
    # step's own mass is the start of this one, unless something edited the model since.
    carry_accepted_mass = (
        workspace.inputs.hysteresis is not None
        and bool(state.accepted_mass_valid[0])
        and np.array_equal(state.x, state.accepted_x)
    )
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
    np.copyto(
        state.step_start_mass,
        state.accepted_mass if carry_accepted_mass else workspace.properties.mass,
    )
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
    return (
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
    from bores.solvers.assembly.properties import evaluate_properties

    evaluate_properties(workspace=workspace)
    system = workspace.phase_system
    topology = workspace.topology
    freeze_upwind_directions(workspace=workspace)
    packed = workspace.packed_rows
    if packed is not None and topology.blocks is not None:
        blocks = topology.blocks
        assemble_packed_rows(
            component_row=system.component_row,
            time_step_size=time_step_size,
            step_start_mass=workspace.state.step_start_mass,
            inverse_reference_densities=workspace.static.inverse_reference_densities,
            connection_rows=topology.connections.rows,
            transmissibility=topology.connections.transmissibility,
            depth_difference=topology.connections.depth_difference,
            threshold_pressure=topology.connections.threshold_pressure,
            pattern_indptr=topology.pattern.indptr,
            diagonal_slot=topology.pattern.diagonal_slot,
            block_row_indptr=blocks.row_indptr,
            block_rows=blocks.rows,
            block_connection_indptr=blocks.connection_indptr,
            block_connection=blocks.connection,
            block_mode=blocks.mode,
            owner_slot=blocks.owner_slot,
            neighbour_slot=blocks.neighbour_slot,
            frozen_upwind=workspace.upwind.frozen,  # type: ignore[union-attr]
            has_dissolved_gas=np.any(packed.places == PACKED_MOBILITY_PLACES[GAS, OIL]),
            has_vaporized_oil=np.any(packed.places == PACKED_MOBILITY_PLACES[OIL, GAS]),
            has_vaporized_water=np.any(packed.places == PACKED_MOBILITY_PLACES[WATER, GAS]),
            packed=packed.values,
            mass=workspace.properties.mass,
            mass_derivatives=workspace.properties.mass_derivatives,
            out_residual=workspace.system.residual,
            out_blocks=workspace.system.block_values,
        )
        return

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
        threshold_pressure=topology.connections.threshold_pressure,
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
    from bores.solvers.assembly.boundary import assemble_boundary
    from bores.solvers.assembly.wells import couple_wells

    assemble_interior(workspace=workspace, time_step_size=time_step_size)
    if workspace.quiescent_source is not None:
        workspace.system.residual[:] -= workspace.quiescent_source

    if workspace.source_terms is not None:
        workspace.system.residual[:] -= workspace.source_terms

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
    threshold_pressure: NumberArray[OneDimension],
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
    :param threshold_pressure: Shape `(n_connections,)` `Connections.threshold_pressure`.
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
            threshold = threshold_pressure[connection]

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

                held_by_threshold = False
                if threshold > 0.0:
                    potential, held_by_threshold = get_effective_potential(
                        potential=potential,
                        threshold=threshold,  # type: ignore[arg-type]
                    )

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
                        if held_by_threshold:
                            d_potential_owner = 0.0
                            d_potential_neighbour = 0.0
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


@numba.njit(inline="always", error_model="numpy", boundscheck=False)
def get_pair_flux(
    packed: FloatArray[TwoDimensions],
    cell: Integer,
    place: Integer,
    potential: Number,
    owner_part: Number,
    neighbour_part: Number,
    g0: Number,
    g1: Number,
    g2: Number,
    r0: Number,
    r1: Number,
    r2: Number,
) -> tuple[Number, Number, Number, Number, Number, Number, Number]:
    """
    The flux of one (component, phase) pair across a connection, upwinded on `cell`, and its
    derivatives with respect to the owner's and the neighbour's unknowns, before the weight.

    :param packed: The packed rows.
    :param cell: The row the pair is upwinded on.
    :param place: Where the pair's mobility starts in a packed row.
    :param potential: The phase potential difference across the connection.
    :param owner_part: `potential` if the owner is upwind, else zero.
    :param neighbour_part: `potential - owner_part`.
    :param g0: Derivative of the potential with respect to the owner's first unknown, `g1` and
        `g2` those with respect to the others.
    :param g1: See `g0`.
    :param g2: See `g0`.
    :param r0: Derivative of the potential with respect to the neighbour's first unknown, with its
        sign reversed; `r1` and `r2` for the others.
    :param r1: See `r0`.
    :param r2: See `r0`.
    :returns: The flux and the three derivatives of it for the owner and the three for the
        neighbour.
    """
    mobility = packed[cell, place]
    d0 = packed[cell, place + 1]
    d1 = packed[cell, place + 2]
    d2 = packed[cell, place + 3]
    return (
        mobility * potential,
        mobility * g0 + owner_part * d0,
        mobility * g1 + owner_part * d1,
        mobility * g2 + owner_part * d2,
        neighbour_part * d0 - mobility * r0,
        neighbour_part * d1 - mobility * r1,
        neighbour_part * d2 - mobility * r2,
    )


@numba.njit(inline="always", error_model="numpy", boundscheck=False)
def get_effective_potential(potential: Number, threshold: Number) -> tuple[Number, Boolean]:
    """
    The driving potential of a phase across a connection that has a threshold pressure: none
    while the potential difference is within the threshold, and the potential difference less the
    threshold, in its own direction, beyond it.

    :param potential: The phase potential difference across the connection.
    :param threshold: The threshold pressure of the connection, positive.
    :returns: The driving potential, and whether it is held at zero by the threshold, in which
        case its derivatives are zero too.
    """
    if abs(potential) <= threshold:
        return 0.0, True
    if potential > 0.0:
        return potential - threshold, False
    return potential + threshold, False


@numba.njit(inline="always", error_model="numpy", boundscheck=False)
def add_owner_side(
    residual: FloatArray[TwoDimensions],
    blocks: FloatArray[ThreeDimensions],
    row: Integer,
    equation: Integer,
    own_slot: Integer,
    other_slot: Integer,
    flux: Number,
    o0: Number,
    o1: Number,
    o2: Number,
    n0: Number,
    n1: Number,
    n2: Number,
) -> None:
    """
    Adds a connection's flux and derivatives to the row that owns the connection.

    :param residual: The residual.
    :param blocks: The blocks of the Jacobian.
    :param row: The owner's row.
    :param equation: The equation of the component.
    :param own_slot: The row's diagonal block.
    :param other_slot: The block of the neighbour's column in the row.
    :param flux: The flux, leaving the owner.
    :param o0: Derivative of the flux with respect to the owner's first unknown, `o1` and `o2`
        those with respect to the others.
    :param o1: See `o0`.
    :param o2: See `o0`.
    :param n0: Derivative of the flux with respect to the neighbour's first unknown, `n1` and `n2`
        for the others.
    :param n1: See `n0`.
    :param n2: See `n0`.
    """
    residual[row, equation] += flux
    blocks[own_slot, equation, 0] += o0
    blocks[own_slot, equation, 1] += o1
    blocks[own_slot, equation, 2] += o2
    blocks[other_slot, equation, 0] += n0
    blocks[other_slot, equation, 1] += n1
    blocks[other_slot, equation, 2] += n2


@numba.njit(inline="always", error_model="numpy", boundscheck=False)
def add_neighbour_side(
    residual: FloatArray[TwoDimensions],
    blocks: FloatArray[ThreeDimensions],
    row: Integer,
    equation: Integer,
    own_slot: Integer,
    other_slot: Integer,
    flux: Number,
    o0: Number,
    o1: Number,
    o2: Number,
    n0: Number,
    n1: Number,
    n2: Number,
) -> None:
    """
    Adds a connection's flux and derivatives, reversed, to the row that is its neighbour.

    :param residual: The residual.
    :param blocks: The blocks of the Jacobian.
    :param row: The neighbour's row.
    :param equation: The equation of the component.
    :param own_slot: The row's diagonal block.
    :param other_slot: The block of the owner's column in the row.
    :param flux: The flux, leaving the owner.
    :param o0: Derivative of the flux with respect to the owner's first unknown, `o1` and `o2`
        those with respect to the others.
    :param o1: See `o0`.
    :param o2: See `o0`.
    :param n0: Derivative of the flux with respect to the neighbour's first unknown, `n1` and `n2`
        for the others.
    :param n1: See `n0`.
    :param n2: See `n0`.
    """
    residual[row, equation] -= flux
    blocks[own_slot, equation, 0] -= n0
    blocks[own_slot, equation, 1] -= n1
    blocks[own_slot, equation, 2] -= n2
    blocks[other_slot, equation, 0] -= o0
    blocks[other_slot, equation, 1] -= o1
    blocks[other_slot, equation, 2] -= o2


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def assemble_packed_rows(
    *,
    component_row: IntArray[OneDimension],
    time_step_size: Number,
    step_start_mass: FloatArray[TwoDimensions],
    inverse_reference_densities: FloatArray[OneDimension],
    connection_rows: IntArray[TwoDimensions],
    transmissibility: FloatArray[OneDimension],
    depth_difference: FloatArray[OneDimension],
    threshold_pressure: NumberArray[OneDimension],
    pattern_indptr: IntArray[OneDimension],
    diagonal_slot: IntArray[OneDimension],
    block_row_indptr: IntArray[OneDimension],
    block_rows: IntArray[OneDimension],
    block_connection_indptr: IntArray[OneDimension],
    block_connection: IntArray[OneDimension],
    block_mode: IntArray[OneDimension],
    owner_slot: IntArray[OneDimension],
    neighbour_slot: IntArray[OneDimension],
    frozen_upwind: IntArray[TwoDimensions],
    has_dissolved_gas: Boolean,
    has_vaporized_oil: Boolean,
    has_vaporized_water: Boolean,
    packed: FloatArray[TwoDimensions],
    mass: FloatArray[TwoDimensions],
    mass_derivatives: FloatArray[ThreeDimensions],
    out_residual: FloatArray[TwoDimensions],
    out_blocks: FloatArray[ThreeDimensions],
) -> None:
    """
    Fills the residual and the block Jacobian of every row, for a model of oil, water and gas
    with three unknowns per cell, the same system `assemble_rows` fills.

    The flux of a connection is computed once for the rows of a block that share it and written to
    both, with its sums held in scalars until the end. The blocks are fixed (`RowBlocks`), so the
    result does not depend on the number of threads. A connection between two blocks is computed
    by both, each writing its own rows.

    :param component_row: Shape `(3,)` equation of oil, water and gas.
    :param time_step_size: The step size.
    :param step_start_mass: Shape `(n_rows, 3)` accumulation at the step's start.
    :param inverse_reference_densities: Shape `(3,)` equation scale.
    :param connection_rows: Shape `(n_connections, 2)` owner and neighbour row.
    :param transmissibility: Shape `(n_connections,)` flow transmissibility.
    :param depth_difference: Shape `(n_connections,)` `gamma * (depth_owner - depth_neighbour)`.
    :param threshold_pressure: Shape `(n_connections,)` `Connections.threshold_pressure`.
    :param pattern_indptr: `BlockPattern.indptr`.
    :param diagonal_slot: `BlockPattern.diagonal_slot`.
    :param block_row_indptr: `RowBlocks.row_indptr`.
    :param block_rows: `RowBlocks.rows`.
    :param block_connection_indptr: `RowBlocks.connection_indptr`.
    :param block_connection: `RowBlocks.connection`.
    :param block_mode: `RowBlocks.mode`.
    :param owner_slot: `RowBlocks.owner_slot`.
    :param neighbour_slot: `RowBlocks.neighbour_slot`.
    :param frozen_upwind: `UpwindState.frozen`.
    :param has_dissolved_gas: Whether gas dissolves in the oil.
    :param has_vaporized_oil: Whether oil vaporizes in the gas.
    :param has_vaporized_water: Whether water vaporizes in the gas.
    :param packed: Shape `(n_rows, PACKED_WIDTH)` the packed rows of the iterate, or
        `PACKED_WIDTH_WITH_VAPORIZED_WATER` wide with `has_vaporized_water`.
    :param mass: Shape `(n_rows, 3)` accumulation at the iterate.
    :param mass_derivatives: Shape `(n_rows, 3, 3)`.
    :param out_residual: Shape `(n_rows, 3)`, written.
    :param out_blocks: Shape `(n_blocks, 3, 3)`, written.
    """
    residual = out_residual
    blocks = out_blocks
    oil_equation = component_row[OIL]
    water_equation = component_row[WATER]
    gas_equation = component_row[GAS]
    oil_scale = inverse_reference_densities[oil_equation]
    water_scale = inverse_reference_densities[water_equation]
    gas_scale = inverse_reference_densities[gas_equation]

    for block in numba.prange(block_row_indptr.shape[0] - 1):
        for position in range(block_row_indptr[block], block_row_indptr[block + 1]):
            row = block_rows[position]
            diagonal = diagonal_slot[row]
            for slot in range(pattern_indptr[row], pattern_indptr[row + 1]):
                for c in range(3):
                    for j in range(3):
                        blocks[slot, c, j] = 0.0

            for equation in range(3):
                scale = inverse_reference_densities[equation]
                residual[row, equation] = (
                    scale * (mass[row, equation] - step_start_mass[row, equation]) / time_step_size
                )
                for j in range(3):
                    blocks[diagonal, equation, j] = (
                        scale * mass_derivatives[row, equation, j] / time_step_size
                    )

        for entry in range(block_connection_indptr[block], block_connection_indptr[block + 1]):
            connection = block_connection[entry]
            mode = block_mode[entry]
            owner = connection_rows[connection, 0]
            neighbour = connection_rows[connection, 1]
            weight = (
                transmissibility[connection]
                * 0.5
                * (packed[owner, PACKED_MULTIPLIER] + packed[neighbour, PACKED_MULTIPLIER])
            )
            slope_owner = 0.5 * transmissibility[connection] * packed[owner, PACKED_MULTIPLIER + 1]
            slope_neighbour = (
                0.5 * transmissibility[connection] * packed[neighbour, PACKED_MULTIPLIER + 1]
            )
            half_depth = 0.5 * depth_difference[connection]
            threshold = threshold_pressure[connection]

            # The flux of each component, with its derivatives for the owner (a) and the
            # neighbour (b)
            fo = fw = fg = 0.0
            ao0 = ao1 = ao2 = bo0 = bo1 = bo2 = 0.0
            aw0 = aw1 = aw2 = bw0 = bw1 = bw2 = 0.0
            ag0 = ag1 = ag2 = bg0 = bg1 = bg2 = 0.0

            for phase in range(3):
                base = 8 * phase
                potential = (
                    packed[owner, base]
                    - packed[neighbour, base]
                    - half_depth * (packed[owner, base + 1] + packed[neighbour, base + 1])
                )
                held = frozen_upwind[connection, phase]
                owner_is_upwind = held > 0 or (held == 0 and potential >= 0.0)
                upwind = owner if owner_is_upwind else neighbour
                held_by_threshold = False
                if threshold > 0.0:
                    potential, held_by_threshold = get_effective_potential(
                        potential=potential,
                        threshold=threshold,  # type: ignore[arg-type]
                    )
                owner_part = potential if owner_is_upwind else 0.0
                neighbour_part = potential - owner_part
                g0 = packed[owner, base + 2] - half_depth * packed[owner, base + 5]
                g1 = packed[owner, base + 3] - half_depth * packed[owner, base + 6]
                g2 = packed[owner, base + 4] - half_depth * packed[owner, base + 7]
                r0 = packed[neighbour, base + 2] + half_depth * packed[neighbour, base + 5]
                r1 = packed[neighbour, base + 3] + half_depth * packed[neighbour, base + 6]
                r2 = packed[neighbour, base + 4] + half_depth * packed[neighbour, base + 7]
                if held_by_threshold:
                    g0 = g1 = g2 = r0 = r1 = r2 = 0.0

                if phase == OIL:
                    t = get_pair_flux(
                        packed=packed,
                        cell=upwind,
                        place=PACKED_OIL_IN_OIL,
                        potential=potential,
                        owner_part=owner_part,
                        neighbour_part=neighbour_part,
                        g0=g0,
                        g1=g1,
                        g2=g2,
                        r0=r0,
                        r1=r1,
                        r2=r2,
                    )
                    fo += t[0]
                    ao0 += t[1]
                    ao1 += t[2]
                    ao2 += t[3]
                    bo0 += t[4]
                    bo1 += t[5]
                    bo2 += t[6]
                    if has_dissolved_gas:
                        t = get_pair_flux(
                            packed=packed,
                            cell=upwind,
                            place=PACKED_GAS_IN_OIL,
                            potential=potential,
                            owner_part=owner_part,
                            neighbour_part=neighbour_part,
                            g0=g0,
                            g1=g1,
                            g2=g2,
                            r0=r0,
                            r1=r1,
                            r2=r2,
                        )
                        fg += t[0]
                        ag0 += t[1]
                        ag1 += t[2]
                        ag2 += t[3]
                        bg0 += t[4]
                        bg1 += t[5]
                        bg2 += t[6]
                elif phase == WATER:
                    t = get_pair_flux(
                        packed=packed,
                        cell=upwind,
                        place=PACKED_WATER_IN_WATER,
                        potential=potential,
                        owner_part=owner_part,
                        neighbour_part=neighbour_part,
                        g0=g0,
                        g1=g1,
                        g2=g2,
                        r0=r0,
                        r1=r1,
                        r2=r2,
                    )
                    fw += t[0]
                    aw0 += t[1]
                    aw1 += t[2]
                    aw2 += t[3]
                    bw0 += t[4]
                    bw1 += t[5]
                    bw2 += t[6]
                else:
                    t = get_pair_flux(
                        packed=packed,
                        cell=upwind,
                        place=PACKED_GAS_IN_GAS,
                        potential=potential,
                        owner_part=owner_part,
                        neighbour_part=neighbour_part,
                        g0=g0,
                        g1=g1,
                        g2=g2,
                        r0=r0,
                        r1=r1,
                        r2=r2,
                    )
                    fg += t[0]
                    ag0 += t[1]
                    ag1 += t[2]
                    ag2 += t[3]
                    bg0 += t[4]
                    bg1 += t[5]
                    bg2 += t[6]

                    if has_vaporized_oil:
                        t = get_pair_flux(
                            packed=packed,
                            cell=upwind,
                            place=PACKED_OIL_IN_GAS,
                            potential=potential,
                            owner_part=owner_part,
                            neighbour_part=neighbour_part,
                            g0=g0,
                            g1=g1,
                            g2=g2,
                            r0=r0,
                            r1=r1,
                            r2=r2,
                        )
                        fo += t[0]
                        ao0 += t[1]
                        ao1 += t[2]
                        ao2 += t[3]
                        bo0 += t[4]
                        bo1 += t[5]
                        bo2 += t[6]

                    if has_vaporized_water:
                        t = get_pair_flux(
                            packed=packed,
                            cell=upwind,
                            place=PACKED_WATER_IN_GAS,
                            potential=potential,
                            owner_part=owner_part,
                            neighbour_part=neighbour_part,
                            g0=g0,
                            g1=g1,
                            g2=g2,
                            r0=r0,
                            r1=r1,
                            r2=r2,
                        )
                        fw += t[0]
                        aw0 += t[1]
                        aw1 += t[2]
                        aw2 += t[3]
                        bw0 += t[4]
                        bw1 += t[5]
                        bw2 += t[6]

            # The weight, the equation scale and the slope of the multiplier
            factor = oil_scale * weight
            ao0 = factor * ao0 + oil_scale * slope_owner * fo
            bo0 = factor * bo0 + oil_scale * slope_neighbour * fo
            ao1 *= factor
            ao2 *= factor
            bo1 *= factor
            bo2 *= factor
            fo *= factor
            factor = water_scale * weight
            aw0 = factor * aw0 + water_scale * slope_owner * fw
            bw0 = factor * bw0 + water_scale * slope_neighbour * fw
            aw1 *= factor
            aw2 *= factor
            bw1 *= factor
            bw2 *= factor
            fw *= factor
            factor = gas_scale * weight
            ag0 = factor * ag0 + gas_scale * slope_owner * fg
            bg0 = factor * bg0 + gas_scale * slope_neighbour * fg
            ag1 *= factor
            ag2 *= factor
            bg1 *= factor
            bg2 *= factor
            fg *= factor

            if mode & 1:
                own = diagonal_slot[owner]
                other = owner_slot[connection]
                add_owner_side(
                    residual=residual,
                    blocks=blocks,
                    row=owner,
                    equation=oil_equation,
                    own_slot=own,  # type: ignore[arg-type]
                    other_slot=other,  # type: ignore[arg-type]
                    flux=fo,
                    o0=ao0,
                    o1=ao1,
                    o2=ao2,
                    n0=bo0,
                    n1=bo1,
                    n2=bo2,
                )
                add_owner_side(
                    residual=residual,
                    blocks=blocks,
                    row=owner,
                    equation=water_equation,
                    own_slot=own,  # type: ignore[arg-type]
                    other_slot=other,  # type: ignore[arg-type]
                    flux=fw,
                    o0=aw0,
                    o1=aw1,
                    o2=aw2,
                    n0=bw0,
                    n1=bw1,
                    n2=bw2,
                )
                add_owner_side(
                    residual=residual,
                    blocks=blocks,
                    row=owner,
                    equation=gas_equation,
                    own_slot=own,  # type: ignore[arg-type]
                    other_slot=other,  # type: ignore[arg-type]
                    flux=fg,
                    o0=ag0,
                    o1=ag1,
                    o2=ag2,
                    n0=bg0,
                    n1=bg1,
                    n2=bg2,
                )

            if mode & 2:
                own = diagonal_slot[neighbour]
                other = neighbour_slot[connection]
                add_neighbour_side(
                    residual=residual,
                    blocks=blocks,
                    row=neighbour,
                    equation=oil_equation,
                    own_slot=own,  # type: ignore[arg-type]
                    other_slot=other,  # type: ignore[arg-type]
                    flux=fo,
                    o0=ao0,
                    o1=ao1,
                    o2=ao2,
                    n0=bo0,
                    n1=bo1,
                    n2=bo2,
                )
                add_neighbour_side(
                    residual=residual,
                    blocks=blocks,
                    row=neighbour,
                    equation=water_equation,
                    own_slot=own,  # type: ignore[arg-type]
                    other_slot=other,  # type: ignore[arg-type]
                    flux=fw,
                    o0=aw0,
                    o1=aw1,
                    o2=aw2,
                    n0=bw0,
                    n1=bw1,
                    n2=bw2,
                )
                add_neighbour_side(
                    residual=residual,
                    blocks=blocks,
                    row=neighbour,
                    equation=gas_equation,
                    own_slot=own,  # type: ignore[arg-type]
                    other_slot=other,  # type: ignore[arg-type]
                    flux=fg,
                    o0=ag0,
                    o1=ag1,
                    o2=ag2,
                    n0=bg0,
                    n1=bg1,
                    n2=bg2,
                )
