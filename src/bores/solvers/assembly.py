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

from bores.solvers.wells import record_wells_step_start
from bores.solvers.workspace import CellProperties, SolverWorkspace
from bores.types import (
    Boolean,
    FloatArray,
    IntArray,
    Number,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)

__all__ = ["assemble_rows", "assemble_system", "begin_step"]

OIL, WATER, GAS = 0, 1, 2


def begin_step(*, workspace: SolverWorkspace, time_step_size: Number | None = None) -> None:
    """
    Records the state a step starts from: the unknowns, the tags and the accumulation `M_n`.

    Call it once per step attempt, with `workspace.state.x` and `tag` at the step's start. If the
    case limits the rise of `Rs` or `Rv` (`DRSDT`, `DRVDT`), the start is evaluated with each ratio
    held at what the last accepted step left it, and then the step's ceilings are set.

    :param workspace: The solver workspace.
    :param time_step_size: The step size, which the ceilings of the ratio limits need. Without it
        the limits are not applied.
    """
    from bores.solvers.properties import evaluate_properties
    from bores.solvers.ratio_limits import limits_active, set_ceilings, start_step_ceilings

    limited = time_step_size is not None and limits_active(workspace=workspace)
    if limited:
        start_step_ceilings(workspace=workspace)

    evaluate_properties(workspace=workspace)
    state = workspace.state
    np.copyto(state.step_start_x, state.x)
    np.copyto(state.step_start_tag, state.tag)
    np.copyto(state.step_start_mass, workspace.properties.mass)
    record_wells_step_start(terms=workspace.wells)
    previous = workspace.inputs.step_start_saturations
    if previous is not None:
        reservoir = workspace.inputs.reservoir
        np.copyto(previous[0], reservoir.water_saturation)
        np.copyto(previous[1], reservoir.gas_saturation)

    state.switch_count[:] = 0
    if limited:
        set_ceilings(workspace=workspace, time_step_size=typing.cast("Number", time_step_size))


def assemble_system(
    *, workspace: SolverWorkspace, time_step_size: Number, time: Number = 0.0
) -> None:
    """
    Evaluates the properties at `workspace.state.x` and assembles the residual and Jacobian.

    :param workspace: The solver workspace. Its `system.residual` and `system.block_values` are
        overwritten.
    :param time_step_size: The step size `dt`.
    :param time: The time at the end of the step. Only an aquifer reads it.
    """
    from bores.solvers.boundary import assemble_boundary
    from bores.solvers.properties import evaluate_properties
    from bores.solvers.wells import couple_wells

    evaluate_properties(workspace=workspace)
    system = workspace.phase_system
    topology = workspace.topology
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
        properties=workspace.properties,
        out_residual=workspace.system.residual,
        out_blocks=workspace.system.block_values,
    )
    assemble_boundary(workspace=workspace, time=time)
    couple_wells(workspace=workspace)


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
