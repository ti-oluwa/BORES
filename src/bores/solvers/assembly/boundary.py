"""
Boundary conditions and aquifers in the residual and the block Jacobian.

A boundary face belongs to one cell, so what crosses it is a source or a sink of that cell's row.
There are two kinds of face.

**Dirichlet** (`ConstantPressureBoundary`). Each phase `a` crosses the face with the potential
`Phi_a = p_a,cell - p_face - rho_a * depth_difference`, from the cell centre to the face, through
the half-transmissibility `T` of the face and the `ROCKTAB` multiplier `m` of the cell:

    out of the cell (Phi_a >= 0):  F[c] = T * m * Lambda[c, a][cell] * Phi_a
    into the cell   (Phi_a <  0):  F[a] = T * m * lambda_total[cell] * xi[a, a][cell] * Phi_a,
                                   for the face's inflow phase `a` and its own component only

The fluid outside the face is not modelled, so the inflow phase (water unless the condition says
otherwise) enters with the total mobility of the cell and its composition at the cell's own
pressure and ratios. That is an approximation, and the only one a prescribed pressure needs.

**Flux, productivity index and aquifer faces.** The boundary cache gives a reservoir volume rate
`q` into the reservoir at the face and its derivative with respect to the pressure of the face's
phase in the cell. Fluid that enters (`q > 0`) is the pure component of the face's phase `a`, with
mass `q * xi[a, a]`. Fluid that leaves (`q < 0`) carries what the cell's phase holds, `q * xi[c, a]`
for every component `c`, so gas dissolved in the oil, or oil vaporized in the gas, goes with it.

An aquifer face also depends on the pressure of every other cell of its aquifer, because the
aquifer's pressure is the face-weighted mean of its cells. That is a rank-one coupling between rows;
only its diagonal part `w_i^2 * dq/dp_aquifer` is written here. The rest is
`BoundaryCache.aquifer_rate_derivatives` with the compiled face weights, for the linear operator.

The loop over faces is serial: two faces of one cell write the same block.

References:


Boundary faces: the Dirichlet face uses the half-transmissibility with the phase potential from the
cell to the face, and the aquifer and productivity index faces use the fluxes of
`reservoir/boundary/cache.py`. The sources of the aquifer models are in
`reservoir/boundary/aquifers`.
"""

import typing

import numba
import numpy as np

from bores.errors import ValidationError
from bores.reservoir.boundary.cache import BoundaryCache, compute_boundary_cache
from bores.reservoir.boundary.compile import (
    AQUIFER_PHASE,
    NO_PHASE_TAG,
    PHASE_TAGS,
    CompiledBoundaryConditions,
)
from bores.reservoir.boundary.workspace import AquiferWorkspace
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

if typing.TYPE_CHECKING:
    from bores.solvers.workspace import CellProperties, SolverWorkspace

__all__ = [
    "AquiferFaces",
    "AquiferLowRank",
    "BoundaryTerms",
    "assemble_boundary",
    "assemble_boundary_faces",
    "build_boundary_terms",
    "get_aquifer_coupling",
    "get_aquifer_low_rank",
    "select_aquifer_faces",
]

OIL, WATER, GAS = 0, 1, 2


class BoundaryTerms(typing.NamedTuple):
    """The boundary conditions of a run and the buffers their evaluation fills."""

    compiled: CompiledBoundaryConditions
    """The compiled boundary conditions of the model."""

    aquifer_workspace: AquiferWorkspace
    """The aquifers' state, advanced once per accepted step."""

    cache: BoundaryCache
    """This iteration's per-face values, refreshed in place."""

    flux_surface: BooleanArray[OneDimension]
    """Shape `(n_faces,)` - whether a flux face's rate is a surface volume."""

    flux_phase: IntArray[OneDimension]
    """
    Shape `(n_faces,)` int8 - the phase each flux, productivity index or aquifer face
    carries (`PHASE_TAGS`), `-1` at other faces.
    """

    inflow_phase: IntArray[OneDimension]
    """Shape `(n_faces,)` int8 - the phase entering at a Dirichlet face, `-1` elsewhere."""

    cell_pressures: FloatArray[OneDimension]
    """Shape `(n_cells,)` - oil-column pressure of each cell, scattered from the rows."""

    cell_phase_pressures: FloatArray[TwoDimensions]
    """Shape `(n_cells, 3)` - phase pressures of each cell, scattered from the rows."""

    inflow: FloatArray[OneDimension]
    """
    Shape `(3,)` - per equation, the net surface volume rate at which the boundaries bring the
    component into the grid at the last assembled iterate, each face's flux over the stock-tank
    density of its own cell. Zero past the components the system has.
    """

    accumulated_inflow: FloatArray[OneDimension]
    """Shape `(3,)` - `inflow` times the step size, summed over the accepted steps."""

    matrix_cache: dict[str, typing.Any]
    """
    What is kept between assemblies: `linear.merge`'s block patterns for a model without wells, and
    under `"owner_rows"` the rows and cells that own a boundary face.
    """


def build_boundary_terms(
    *,
    compiled: CompiledBoundaryConditions,
    aquifer_workspace: AquiferWorkspace,
    cell_pressures: FloatArray[OneDimension],
) -> BoundaryTerms:
    """
    Allocates the boundary buffers of a run.

    :param compiled: The compiled boundary conditions.
    :param aquifer_workspace: The run's aquifer state.
    :param cell_pressures: Shape `(n_cells,)` initial pressure of every cell. Cells without a row
        keep it, which is what an aquifer that has such a cell reads.
    :returns: The boundary terms.
    """
    n_faces = compiled.n_faces
    flux_phase = compiled.static_flux_phases.astype(np.int8, copy=True)
    productivity = compiled.productivity_indices
    flux_phase[productivity.face_positions] = productivity.phases[productivity.row_of_face]
    flux_phase[compiled.aquifers.face_positions] = PHASE_TAGS[AQUIFER_PHASE]
    cache = BoundaryCache(
        pressure_values=compiled.static_pressure_values.astype(np.float64, copy=True),
        flux_values=compiled.static_flux_values.astype(np.float64, copy=True),
        is_dirichlet=compiled.static_is_dirichlet.copy(),
        flux_derivatives=np.zeros(n_faces, dtype=np.float64),
        aquifer_rate_derivatives=np.zeros(compiled.aquifers.kinds.shape[0], dtype=np.float64),
    )
    pressures = np.asarray(cell_pressures, dtype=np.float64).copy()
    return BoundaryTerms(
        compiled=compiled,
        aquifer_workspace=aquifer_workspace,
        cache=cache,
        flux_surface=compiled.static_flux_surface.copy(),
        flux_phase=flux_phase,
        inflow_phase=compiled.static_inflow_phases.astype(np.int8, copy=True),
        cell_pressures=pressures,  # type: ignore[arg-type]
        cell_phase_pressures=np.repeat(pressures[:, np.newaxis], 3, axis=1),  # type: ignore[arg-type]
        inflow=np.zeros(3, dtype=np.float64),  # type: ignore[arg-type]
        accumulated_inflow=np.zeros(3, dtype=np.float64),  # type: ignore[arg-type]
        matrix_cache={},
    )


def check_boundary_phases(
    *, compiled: CompiledBoundaryConditions, component_row: IntArray[OneDimension]
) -> None:
    """
    Checks that every phase a boundary carries is a phase of the model.

    :param compiled: The compiled boundary conditions.
    :param component_row: Shape `(3,)` equation of oil, water and gas, -1 if the model lacks it.
    :raises ValidationError: If a flux, productivity index or pressure boundary carries a phase
        the model does not have, which would otherwise be ignored without a word.
    """
    carried = {
        int(tag)
        for tag in (
            *compiled.static_flux_phases[compiled.static_flux_values != 0.0],
            *compiled.productivity_indices.phases,
            *compiled.static_inflow_phases[compiled.static_is_dirichlet],
        )
        if tag >= 0
    }
    names = {OIL: "oil", WATER: "water", GAS: "gas"}
    missing = sorted(names[tag] for tag in carried if component_row[tag] < 0)
    if missing:
        raise ValidationError(
            f"A boundary condition carries {', '.join(missing)}, which the model does not have. "
            "Give the boundary a phase the model has."
        )


def assemble_boundary(*, workspace: "SolverWorkspace", time: Number) -> None:
    """
    Adds the boundary terms to the residual and the diagonal blocks.

    Call it after `assemble_rows`, which overwrites them. It does nothing without boundary
    conditions.

    :param workspace: The solver workspace, with its properties evaluated at the iterate.
    :param time: The end of the step, which an aquifer needs for its influx over the step.
    """
    boundary = workspace.boundary
    if boundary is None:
        return

    topology = workspace.topology
    faces = topology.boundary_faces
    if faces.get_count() == 0:
        return

    system = workspace.phase_system
    properties = workspace.properties
    # Only the cells that own a boundary face are read, so only they are scattered
    owner = boundary.matrix_cache.get("owner_rows")
    if owner is None:
        rows = np.unique(faces.row)
        owner = (rows, topology.active.row_to_cell[rows])
        boundary.matrix_cache["owner_rows"] = owner
    owner_rows, owner_cells = owner
    boundary.cell_phase_pressures[owner_cells] = properties.phase_pressures[owner_rows]
    boundary.cell_pressures[owner_cells] = properties.phase_pressures[owner_rows, OIL]
    compute_boundary_cache(
        compiled=boundary.compiled,
        aquifer_workspace=boundary.aquifer_workspace,
        pressure=boundary.cell_pressures,
        time=time,
        out=boundary.cache,
        phase_pressures=boundary.cell_phase_pressures,
    )
    boundary.inflow[:] = 0.0
    assemble_boundary_faces(
        pairs=system.pairs,
        component_row=system.component_row,
        has_oil=system.component_row[OIL] >= 0,
        has_water=system.component_row[WATER] >= 0,
        has_gas=system.component_row[GAS] >= 0,
        inverse_reference_densities=workspace.static.inverse_reference_densities,
        surface_densities=workspace.static.surface_densities,
        face_position=faces.position,
        face_row=faces.row,
        face_transmissibility=faces.transmissibility,
        face_depth_difference=faces.depth_difference,
        is_dirichlet=boundary.cache.is_dirichlet,
        pressure_values=boundary.cache.pressure_values,  # type: ignore[arg-type]
        flux_values=boundary.cache.flux_values,  # type: ignore[arg-type]
        flux_derivatives=boundary.cache.flux_derivatives,  # type: ignore[arg-type]
        flux_phase=boundary.flux_phase,
        flux_surface=boundary.flux_surface,
        inflow_phase=boundary.inflow_phase,
        diagonal_slot=topology.pattern.diagonal_slot,
        properties=properties,
        out_residual=workspace.system.residual,
        out_blocks=workspace.system.block_values,
        out_inflow=boundary.inflow,
    )


class AquiferFaces(typing.NamedTuple):
    """The faces of one aquifer that have a solver row, as both forms of the coupling read them."""

    derivative: Number
    """The derivative of the aquifer's rate with its boundary pressure."""

    phase: Integer
    """The phase the aquifer's water enters as, an index of `OIL, WATER, GAS`."""

    rows: IntArray[OneDimension]
    """Solver row of each face's cell."""

    weights: FloatArray[OneDimension]
    """Each face's weight in the aquifer's boundary pressure."""

    rate: FloatArray[OneDimension]
    """Each face's flux at the last assembled iterate."""

    phase_slope: FloatArray[TwoDimensions]
    """Shape `(n_faces, n_variables)`: how the phase pressure of each face's cell moves with each unknown."""

    share: FloatArray[OneDimension]
    """What part of each face's flux the phase carries: one for fluid that enters, and the phase's
    share of the mobility of the cell for fluid that leaves."""


def select_aquifer_faces(
    *, workspace: "SolverWorkspace", aquifer: Integer, row_of_position: IntArray[OneDimension]
) -> AquiferFaces | None:
    """
    The faces of an aquifer that couple its cells, shared by the dense and the low-rank forms.

    :param workspace: The solver workspace, assembled at the current iterate.
    :param aquifer: The aquifer's index.
    :param row_of_position: Solver row of each boundary face position, -1 if it has none.
    :returns: The faces, or `None` if the aquifer's rate does not depend on its pressure, it has
        fewer than two faces with a row, or its phase is not carried.
    """
    boundary = typing.cast("BoundaryTerms", workspace.boundary)
    aquifers = boundary.compiled.aquifers
    derivative = boundary.cache.aquifer_rate_derivatives[aquifer]
    if derivative == 0.0:
        return None

    start, stop = aquifers.region_offsets[aquifer], aquifers.region_offsets[aquifer + 1]
    positions = aquifers.face_positions[start:stop]
    rows = row_of_position[positions]
    valid = rows >= 0
    if valid.sum() < 2:
        return None

    positions, rows = positions[valid], rows[valid]
    phase = int(boundary.flux_phase[positions[0]])
    if phase < 0:
        return None

    component_row = workspace.phase_system.component_row
    properties = workspace.properties
    rate = boundary.cache.flux_values[positions]
    share = np.ones(rows.shape[0])
    for face in np.flatnonzero(rate <= 0.0):
        total_mobility = 0.0
        phase_mobility = 0.0
        for other in range(3):
            if component_row[other] < 0:
                continue
            other_mobility = (
                properties.relative_permeabilities[rows[face], other]
                / properties.viscosities[rows[face], other]
            )
            total_mobility += other_mobility
            if other == phase:
                phase_mobility = other_mobility
        share[face] = phase_mobility / total_mobility if total_mobility > 0.0 else 0.0

    return AquiferFaces(
        derivative=derivative,
        phase=phase,
        rows=rows,  # type: ignore[arg-type]
        weights=aquifers.face_weights[start:stop][valid],  # type: ignore[arg-type]
        rate=boundary.cache.flux_values[positions],  # type: ignore[arg-type]
        phase_slope=workspace.properties.phase_pressure_derivatives[rows, phase, :],  # type: ignore[arg-type]
        share=share,
    )


def get_aquifer_coupling(
    *, workspace: "SolverWorkspace"
) -> tuple[IntArray[OneDimension], IntArray[OneDimension], FloatArray[OneDimension]] | None:
    """
    The entries the block pattern has no place for, of the aquifers.

    An aquifer's influx depends on the face-weighted mean pressure of its boundary cells, so the
    flux of its face `i` depends on every other cell `j` of it, `w_i R' w_j` times the derivative
    of the phase pressure of `j`, where `R'` is the derivative of the aquifer's rate. The diagonal
    part (`j = i`) is in the blocks already.

    :param workspace: The solver workspace, assembled at the current iterate.
    :returns: The rows, columns and values of the entries, indices into the flattened unknowns
        and equations, or `None` if there are none.
    """
    boundary = workspace.boundary
    if boundary is None:
        return None
    aquifers = boundary.compiled.aquifers
    if aquifers.kinds.shape[0] == 0:
        return None

    system = workspace.phase_system
    properties = workspace.properties
    faces = workspace.topology.boundary_faces
    n_variables = workspace.system.update.shape[1]
    row_of_position = np.full(boundary.cache.flux_values.shape[0], -1, dtype=np.int64)
    row_of_position[faces.position] = faces.row

    all_rows: list[IntArray[OneDimension]] = []
    all_columns: list[IntArray[OneDimension]] = []
    all_values: list[FloatArray[OneDimension]] = []
    for aquifer in range(aquifers.kinds.shape[0]):
        selected = select_aquifer_faces(
            workspace=workspace, aquifer=aquifer, row_of_position=row_of_position
        )
        if selected is None:
            continue

        derivative, phase, rows, weights, rate, phase_slope, share = selected
        # How the pressure of each face's phase moves with each unknown of its cell
        coupling = derivative * np.outer(weights, weights)
        np.fill_diagonal(coupling, 0.0)
        for pair in range(system.pairs.shape[0]):
            if system.pairs[pair, 1] != phase:
                continue
            equation = system.component_row[system.pairs[pair, 0]]
            keep = ~((rate > 0.0) & (system.pairs[pair, 0] != phase))
            scale = workspace.static.inverse_reference_densities[equation]
            owner = -scale * properties.partial_densities[rows, pair] * keep * share
            for column in range(n_variables):
                values = owner[:, None] * coupling * phase_slope[None, :, column]
                i, j = np.nonzero(values)
                all_rows.append(rows[i] * n_variables + equation)  # type: ignore[arg-type]
                all_columns.append(rows[j] * n_variables + column)  # type: ignore[arg-type]
                all_values.append(values[i, j])

    if not all_values:
        return None
    return (
        typing.cast("IntArray[OneDimension]", np.concatenate(all_rows)),
        typing.cast("IntArray[OneDimension]", np.concatenate(all_columns)),
        typing.cast("FloatArray[OneDimension]", np.concatenate(all_values)),
    )


class AquiferLowRank(typing.NamedTuple):
    """
    The coupling between the cells of an aquifer, in the form it has: a sum of rank-one terms
    `Λ_k u_k v_k^T`, one for each aquifer and each of the component equations its phase appears
    in, which holds the whole coupling in a few vectors where the matrix has a dense block.
    """

    u_rows: IntArray[OneDimension]
    """Equation (`row * n_variables + equation`) of each entry of `U`."""

    u_columns: IntArray[OneDimension]
    """Term of each entry of `U`."""

    u_values: FloatArray[OneDimension]
    """Entries of `U`: the face weight times the equation's owner term."""

    v_rows: IntArray[OneDimension]
    """Unknown (`row * n_variables + column`) of each entry of `V`."""

    v_columns: IntArray[OneDimension]
    """Term of each entry of `V`."""

    v_values: FloatArray[OneDimension]
    """Entries of `V`: the face weight times the slope of the phase pressure in that unknown."""

    rate_derivatives: FloatArray[OneDimension]
    """`Λ`: the derivative of the aquifer's rate with its boundary pressure, of each term."""

    diagonal_rows: IntArray[OneDimension]
    """Equation of each entry of the part of the terms the block Jacobian already holds."""

    diagonal_columns: IntArray[OneDimension]
    """Unknown of each of those entries."""

    diagonal_values: FloatArray[OneDimension]
    """Their values: `Λ_k u_k,i v_k,i` of a row's own cell, which `V` and `U` repeat."""

    size: Integer
    """Number of terms."""


def get_aquifer_low_rank(*, workspace: "SolverWorkspace") -> AquiferLowRank | None:
    """
    The aquifers' coupling as `Σ_k Λ_k u_k v_k^T`, the same one `get_aquifer_coupling` writes as a
    dense block of entries. Every cell's own entries are in the block Jacobian already, so they
    are returned apart, to be taken off the sum.

    :param workspace: The solver workspace, assembled at the current iterate.
    :returns: The terms, or `None` if there are none.
    """
    boundary = workspace.boundary
    if boundary is None:
        return None
    aquifers = boundary.compiled.aquifers
    if aquifers.kinds.shape[0] == 0:
        return None

    system = workspace.phase_system
    properties = workspace.properties
    faces = workspace.topology.boundary_faces
    n_variables = workspace.system.update.shape[1]
    row_of_position = np.full(boundary.cache.flux_values.shape[0], -1, dtype=np.int64)
    row_of_position[faces.position] = faces.row

    u_rows: list[IntArray[OneDimension]] = []
    u_columns: list[IntArray[OneDimension]] = []
    u_values: list[FloatArray[OneDimension]] = []
    v_rows: list[IntArray[OneDimension]] = []
    v_columns: list[IntArray[OneDimension]] = []
    v_values: list[FloatArray[OneDimension]] = []
    diagonal_rows: list[IntArray[OneDimension]] = []
    diagonal_columns: list[IntArray[OneDimension]] = []
    diagonal_values: list[FloatArray[OneDimension]] = []
    rate_derivatives: list[float] = []
    for aquifer in range(aquifers.kinds.shape[0]):
        selected = select_aquifer_faces(
            workspace=workspace, aquifer=aquifer, row_of_position=row_of_position
        )
        if selected is None:
            continue

        derivative, phase, rows, weights, rate, phase_slope, share = selected
        # The slope of the phase pressure of every cell in every unknown, weighted: one vector
        # for every term of this aquifer
        v_entries = weights[:, None] * phase_slope[:, :n_variables]
        v_row, v_column = np.nonzero(v_entries)
        for pair in range(system.pairs.shape[0]):
            if system.pairs[pair, 1] != phase:
                continue
            equation = system.component_row[system.pairs[pair, 0]]
            keep = ~((rate > 0.0) & (system.pairs[pair, 0] != phase))
            scale = workspace.static.inverse_reference_densities[equation]
            owner = -scale * properties.partial_densities[rows, pair] * keep * weights * share
            used = np.flatnonzero(owner)
            if used.size == 0 or v_row.size == 0:
                continue

            term = len(rate_derivatives)
            rate_derivatives.append(float(derivative))
            u_rows.append(rows[used] * n_variables + equation)  # type: ignore[arg-type]
            u_columns.append(np.full(used.size, term, dtype=np.int64))
            u_values.append(owner[used])
            v_rows.append(rows[v_row] * n_variables + v_column)  # type: ignore[arg-type]
            v_columns.append(np.full(v_row.size, term, dtype=np.int64))
            v_values.append(v_entries[v_row, v_column])  # type: ignore[arg-type]
            # A cell's own entries `u_i v_i,c` are in the block Jacobian. `v_row` is sorted, so the
            # entries of cell `index` are one run of it
            run_start = np.searchsorted(v_row, np.arange(rows.size + 1))
            run_length = (run_start[1:] - run_start[:-1])[used]
            owner_of = np.repeat(used, run_length)
            within = np.arange(owner_of.size) - np.repeat(
                np.cumsum(run_length) - run_length, run_length
            )
            own = run_start[owner_of] + within
            diagonal_rows.append(rows[owner_of] * n_variables + equation)  # type: ignore[arg-type]
            diagonal_columns.append(rows[owner_of] * n_variables + v_column[own])  # type: ignore[arg-type]
            diagonal_values.append(
                derivative * owner[owner_of] * v_entries[v_row[own], v_column[own]]
            )

    if not rate_derivatives:
        return None

    def join(parts: list[typing.Any], dtype: typing.Any) -> typing.Any:
        return np.concatenate(parts).astype(dtype, copy=False)

    return AquiferLowRank(
        u_rows=join(u_rows, np.int64),
        u_columns=join(u_columns, np.int64),
        u_values=join(u_values, np.float64),
        v_rows=join(v_rows, np.int64),
        v_columns=join(v_columns, np.int64),
        v_values=join(v_values, np.float64),
        rate_derivatives=np.asarray(rate_derivatives, dtype=np.float64),  # type: ignore[arg-type]
        diagonal_rows=join(diagonal_rows, np.int64),
        diagonal_columns=join(diagonal_columns, np.int64),
        diagonal_values=join(diagonal_values, np.float64),
        size=len(rate_derivatives),
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def assemble_boundary_faces(
    *,
    pairs: IntArray[TwoDimensions],
    component_row: IntArray[OneDimension],
    has_oil: Boolean,
    has_water: Boolean,
    has_gas: Boolean,
    inverse_reference_densities: FloatArray[OneDimension],
    surface_densities: FloatArray[TwoDimensions],
    face_position: IntArray[OneDimension],
    face_row: IntArray[OneDimension],
    face_transmissibility: FloatArray[OneDimension],
    face_depth_difference: FloatArray[OneDimension],
    is_dirichlet: BooleanArray[OneDimension],
    pressure_values: FloatArray[OneDimension],
    flux_values: FloatArray[OneDimension],
    flux_derivatives: FloatArray[OneDimension],
    flux_phase: IntArray[OneDimension],
    flux_surface: BooleanArray[OneDimension],
    inflow_phase: IntArray[OneDimension],
    diagonal_slot: IntArray[OneDimension],
    properties: "CellProperties",
    out_residual: FloatArray[TwoDimensions],
    out_blocks: FloatArray[ThreeDimensions],
    out_inflow: FloatArray[OneDimension],
) -> None:
    """
    Adds every boundary face's flux to the residual and diagonal block of its row.

    :param pairs: Shape `(n_pairs, 2)` (component, phase) pairs, `PhaseSystem.pairs`.
    :param component_row: Shape `(3,)` equation of oil, water and gas, -1 if absent.
    :param has_oil: Whether the system has oil.
    :param has_water: Whether the system has water.
    :param has_gas: Whether the system has gas.
    :param inverse_reference_densities: Shape `(n_components,)` equation scale.
    :param surface_densities: Shape `(n_rows, 3)` stock-tank density of each phase in each row.
    :param face_position: Shape `(n_faces,)` index of each face in the boundary cache.
    :param face_row: Shape `(n_faces,)` row of each face's cell.
    :param face_transmissibility: Shape `(n_faces,)` flow half-transmissibility.
    :param face_depth_difference: Shape `(n_faces,)` `gamma * (depth_cell - depth_face)`.
    :param is_dirichlet: Shape `(n_faces,)` which faces prescribe a pressure.
    :param pressure_values: Shape `(n_faces,)` prescribed pressures.
    :param flux_values: Shape `(n_faces,)` reservoir volume rate into the reservoir.
    :param flux_derivatives: Shape `(n_faces,)` derivative of that rate with respect
        to the pressure of the face's phase in its cell.
    :param flux_phase: Shape `(n_faces,)` phase of each flux.
    :param flux_surface: Shape `(n_faces,)` whether a flux that enters is a surface
        volume: it then brings in the stock-tank mass of the phase, which does not depend on the
        cell's state.
    :param inflow_phase: Shape `(n_faces,)` phase entering a Dirichlet face.
    :param diagonal_slot: `BlockPattern.diagonal_slot`.
    :param properties: The cell properties evaluated at the current iterate.
    :param out_residual: Shape `(n_rows, n_components)`, added to.
    :param out_blocks: Shape `(n_blocks, n_variables, n_variables)`, added to.
    :param out_inflow: Shape `(3,)`, added to: per equation the surface volume rate the faces
        bring into the grid.
    """
    residual = out_residual
    blocks = out_blocks
    n_variables = blocks.shape[1]
    n_pairs = pairs.shape[0]
    pressures = properties.phase_pressures
    pressure_derivatives = properties.phase_pressure_derivatives
    densities = properties.densities
    density_derivatives = properties.density_derivatives
    partial_densities = properties.partial_densities
    partial_density_derivatives = properties.partial_density_derivatives
    mobilities = properties.mobilities
    mobility_derivatives = properties.mobility_derivatives
    permeabilities = properties.relative_permeabilities
    permeability_derivatives = properties.relative_permeability_derivatives
    viscosities = properties.viscosities
    viscosity_derivatives = properties.viscosity_derivatives
    multipliers = properties.transmissibility_multipliers
    multiplier_derivatives = properties.transmissibility_multiplier_derivatives

    for index in range(face_position.shape[0]):
        position = face_position[index]
        row = face_row[index]
        diagonal = diagonal_slot[row]

        if not is_dirichlet[position]:
            phase = flux_phase[position]
            if phase == NO_PHASE_TAG:
                continue

            rate = flux_values[position]
            rate_slope = flux_derivatives[position]

            # Fluid leaves a cell in proportion to what can move: the phase takes its share of
            # the mobility of the cell. Fluid entering is not held back by the cell.
            share = 1.0
            total_mobility = 0.0
            if rate <= 0.0:
                phase_mobility = 0.0
                for other in range(3):
                    if other == OIL and not has_oil:
                        continue
                    if other == WATER and not has_water:
                        continue
                    if other == GAS and not has_gas:
                        continue
                    other_mobility = permeabilities[row, other] / viscosities[row, other]
                    total_mobility += other_mobility
                    if other == phase:
                        phase_mobility = other_mobility
                share = phase_mobility / total_mobility if total_mobility > 0.0 else 0.0

            for pair in range(n_pairs):
                if pairs[pair, 1] != phase:
                    continue
                if rate > 0.0 and pairs[pair, 0] != phase:
                    continue

                equation = component_row[pairs[pair, 0]]
                scale = inverse_reference_densities[equation]
                surface = rate > 0.0 and flux_surface[position]
                xi = (
                    surface_densities[row, pairs[pair, 0]]
                    if surface
                    else partial_densities[row, pair]
                )
                residual[row, equation] -= scale * rate * share * xi
                out_inflow[equation] += rate * share * xi / surface_densities[row, pairs[pair, 0]]
                for j in range(n_variables):
                    d_share = 0.0
                    if rate <= 0.0 and total_mobility > 0.0:
                        d_total = 0.0
                        d_phase = 0.0
                        for other in range(3):
                            if other == OIL and not has_oil:
                                continue
                            if other == WATER and not has_water:
                                continue
                            if other == GAS and not has_gas:
                                continue
                            d_other = (
                                permeability_derivatives[row, other, j] / viscosities[row, other]
                                - permeabilities[row, other]
                                * viscosity_derivatives[row, other, j]
                                / viscosities[row, other] ** 2
                            )
                            d_total += d_other
                            if other == phase:
                                d_phase = d_other
                        d_share = (d_phase - share * d_total) / total_mobility
                    d_rate = rate_slope * pressure_derivatives[row, phase, j]
                    d_xi = 0.0 if surface else partial_density_derivatives[row, pair, j]
                    blocks[diagonal, equation, j] -= scale * (
                        (d_rate * share + rate * d_share) * xi + rate * share * d_xi
                    )
            continue

        weight = face_transmissibility[index] * multipliers[row]
        slope = face_transmissibility[index] * multiplier_derivatives[row]
        depth = face_depth_difference[index]
        for phase in range(3):
            if phase == OIL and not has_oil:
                continue
            if phase == WATER and not has_water:
                continue
            if phase == GAS and not has_gas:
                continue

            potential = (
                pressures[row, phase] - pressure_values[position] - (densities[row, phase] * depth)
            )
            leaving = potential >= 0.0
            if not leaving and phase != inflow_phase[position]:
                continue

            total_mobility = 0.0
            if not leaving:
                for other in range(3):
                    if other == OIL and not has_oil:
                        continue
                    if other == WATER and not has_water:
                        continue
                    if other == GAS and not has_gas:
                        continue
                    total_mobility += permeabilities[row, other] / viscosities[row, other]

            for pair in range(n_pairs):
                if pairs[pair, 1] != phase:
                    continue
                if not leaving and pairs[pair, 0] != phase:
                    continue

                equation = component_row[pairs[pair, 0]]
                scale = inverse_reference_densities[equation]
                xi = partial_densities[row, pair]
                mobility = mobilities[row, pair] if leaving else total_mobility * xi
                flux = mobility * potential
                residual[row, equation] += scale * weight * flux
                out_inflow[equation] -= weight * flux / surface_densities[row, pairs[pair, 0]]

                for j in range(n_variables):
                    d_potential = (
                        pressure_derivatives[row, phase, j]
                        - density_derivatives[row, phase, j] * depth
                    )
                    if leaving:
                        d_mobility = mobility_derivatives[row, pair, j]
                    else:
                        d_total = 0.0
                        for other in range(3):
                            if other == OIL and not has_oil:
                                continue
                            if other == WATER and not has_water:
                                continue
                            if other == GAS and not has_gas:
                                continue
                            d_total += (
                                permeability_derivatives[row, other, j] / viscosities[row, other]
                                - permeabilities[row, other]
                                * viscosity_derivatives[row, other, j]
                                / viscosities[row, other] ** 2
                            )
                        d_mobility = (
                            d_total * xi
                            + total_mobility * partial_density_derivatives[row, pair, j]
                        )
                    derivative = weight * (d_mobility * potential + mobility * d_potential)
                    if j == 0:
                        derivative += slope * flux
                    blocks[diagonal, equation, j] += scale * derivative
