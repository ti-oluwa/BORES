"""
The linear system of a Newton iteration, `J dx = -R`, and its solve.

`J` is the block Jacobian in `LinearSystem.block_values` on the pattern of `Topology.pattern`, with
the entries the block pattern has no place for (how a well's cells depend on each other through its
bottom-hole pressure and its rates, `merge`). It is solved by the compiled Krylov solvers on its
blocks, each with each preconditioner, in the order `NewtonOptions` gives; a solve that every
attempt fails is solved directly if the system is small enough (`DirectOptions.maximum_rows`), and
fails the Newton iteration if not.

An aquifer's coupling between its cells is a low-rank term `U Λ V^T`, held apart from the blocks
and applied in the product, with a correction in the preconditioner (`border`). A solve that is
scaled scales that term with the blocks.

References:
    Eisenstat, S. C. and Walker, H. F. (1996). Choosing the forcing terms in an inexact Newton
        method. SIAM Journal on Scientific Computing 17(1), 16-32.
    Dembo, R. S., Eisenstat, S. C. and Steihaug, T. (1982). Inexact Newton methods. SIAM Journal on
        Numerical Analysis 19(2), 400-408.

Method: the Newton system is solved inexactly, and the tolerance of each linear solve follows from
the progress of Newton by the forcing term of Eisenstat and Walker (their choice 2, `gamma |r_k /
r_{k-1}|^alpha` with `alpha = 2`, as documented next to `compute_forcing_term`), with the safeguard
against a sudden drop that the code states there.
"""

import time as clock
import typing

import attrs
import numpy as np
import numpy.typing as npt
import scipy.sparse as sparse

from bores.errors import SimulationError, SolverError
from bores.profiling import (
    DIRECT_SOLVES,
    LINEAR_ITERATIONS,
    LINEAR_PRODUCTS,
    LINEAR_SETUP,
    LINEAR_SOLVE,
    PRECONDITIONER_APPLICATIONS,
)
from bores.simulation.runspec.options.linear import KernelParameters, make_kernel_parameters
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.assembly.boundary import (
    AquiferLowRank,
    get_aquifer_coupling,
    get_aquifer_low_rank,
)
from bores.solvers.assembly.wells import get_cross_entries
from bores.solvers.linear import status
from bores.solvers.linear.border import (
    EMPTY_BORDER,
    LowRankTerm,
    build_border,
)
from bores.solvers.linear.checks import check_solve_arguments
from bores.solvers.linear.direct import sparse_solve
from bores.solvers.linear.krylov.dispatch import krylov_solve
from bores.solvers.linear.merge import build_merged_blocks, convert_blocks_to_matrix
from bores.solvers.linear.preconditioners.data import (
    SetupResult,
)
from bores.solvers.linear.preconditioners.dispatch import (
    apply_preconditioner_to,
    setup_preconditioner,
)
from bores.solvers.linear.scaling import (
    apply_scaling,
    get_method_codes,
    unscale_solution,
)
from bores.solvers.linear.workspace import LinearWorkspace, build_linear_workspace
from bores.solvers.workspace import SolverWorkspace
from bores.types import Boolean, Integer, Number

__all__ = [
    "PRESSURE_INDEX",
    "LinearSolveMemory",
    "LinearSolveResult",
    "build_aquifer_border",
    "build_blocked_system",
    "build_bordered_matrix",
    "build_coupling_matrix",
    "build_jacobian_matrix",
    "build_system_matrices",
    "compute_forcing_term",
    "solve_linear_system",
]

PRESSURE_INDEX = 0
"""The position of the pressure among a cell's unknowns, in the order the assembly writes them."""

DIRECT = "direct"
"""The name of the direct solver."""

MULTIGRID_PRECONDITIONERS: tuple[str, ...] = ("cpr", "amg")
"""The preconditioners built on a multigrid hierarchy, whose aggregates are made from the
transmissibilities."""


@attrs.define
class LinearSolveMemory:
    """What the linear solves of one Newton loop keep, so a later solve can reuse a preconditioner."""

    setups: dict[str, SetupResult] = attrs.field(factory=dict)
    """The last successful setup of each preconditioner, by name."""

    iterations: Integer = 0
    """Iterations the last solve took."""

    fresh_iterations: Integer = 0
    """Iterations the last solve that set its preconditioner up in full took."""

    pattern: typing.Any = None
    """The workspace those setups belong to."""

    switched: Integer = 0
    """The rows that switched their primary variable since the last solve."""

    recycle_baseline: Integer | None = None
    """The iterations of the loop's last GCROT solve that started from no kept pairs, `None`
    before the first."""

    recycle_stopped: Boolean = False
    """Whether kept pairs stopped saving more than they cost, for the rest of the loop."""


RECYCLING_SWITCH_FRACTION = 0.01
"""Kept Krylov pairs are dropped when more than this fraction of the rows switched their primary
variable since they were made."""

APPLY_COSTS: typing.Mapping[str, float] = {
    "cpr": 4.0,
    "amg": 6.0,
    "block_ilu0": 1.5,
    "block_jacobi": 0.3,
}
"""The time of one application of each preconditioner over that of one product, roughly. It decides
when carrying kept pairs stops paying, and is a constant so that a run does not depend on timing."""


class LinearSolveResult(typing.NamedTuple):
    """What a solve of `J dx = -R` reports."""

    residual_norm: Number
    """`|J dx + R|` relative to `|R|`, zero for a zero right-hand side."""

    iterations: Integer
    """Krylov iterations of every attempt, the failed ones included. 0 for a direct solve with no
    attempt before it."""

    finished: Integer = 0
    """The `time.perf_counter_ns()` reading taken when the solve ended, for the caller to start
    its next phase from."""


def build_jacobian_matrix(*, workspace: SolverWorkspace) -> sparse.bsr_array:
    """
    Builds the block Jacobian as a scipy block sparse row matrix. It shares memory with the
    workspace, so it is read, not changed, and converted (`tocsr` copies) before the workspace is
    assembled again.

    :param workspace: The solver workspace, assembled.
    :returns: The `(n_rows * n_variables)` square matrix.
    """
    pattern = workspace.topology.pattern
    blocks = workspace.system.block_values
    size = blocks.shape[1]
    n = workspace.state.x.shape[0] * size
    return sparse.bsr_array((blocks, pattern.indices, pattern.indptr), shape=(n, n), copy=False)


def build_coupling_matrix(
    *, workspace: SolverWorkspace, aquifers: Boolean = True
) -> sparse.csr_array | None:
    """
    Builds what the block pattern has no place for: how the equations of a well's cells depend on
    the unknowns of its other cells, and how an aquifer's faces depend on each other.

    :param workspace: The solver workspace, assembled.
    :param aquifers: Whether to write the aquifers' coupling, which is a dense block of entries for
        each. The solve leaves it out and carries it as a few vectors (`get_aquifer_low_rank`).
    :returns: The `(n_rows * n_variables)` square matrix, or `None` if there is nothing to add.
    """
    parts: list[tuple[typing.Any, typing.Any, typing.Any]] = []
    terms = workspace.wells
    if terms is not None:
        rows, columns, values = get_cross_entries(terms=terms)
        if values.size:
            parts.append((rows, columns, values))

    aquifer = get_aquifer_coupling(workspace=workspace) if aquifers else None
    if aquifer is not None:
        parts.append(aquifer)
    if not parts:
        return None

    n = workspace.state.x.size
    return sparse.coo_array(
        (
            np.concatenate([part[2] for part in parts]),
            (
                np.concatenate([part[0] for part in parts]),
                np.concatenate([part[1] for part in parts]),
            ),
        ),
        shape=(n, n),
    ).tocsr()


def convert_jacobian_to_matrix(*, blocked: sparse.bsr_array) -> sparse.csr_array:
    """
    Converts the block Jacobian to CSR, with the zeros its blocks hold.

    :param blocked: The matrix in blocks.
    :returns: A CSR copy.
    """
    return sparse.csr_array(blocked.tocsr())


def add_coupling(
    *, blocked: sparse.bsr_array, coupling: sparse.csr_array
) -> tuple[sparse.csr_array, sparse.bsr_array]:
    """
    Adds coupling entries to the block Jacobian by a SciPy sum, for what the merged pattern does not
    take.

    :param blocked: The block Jacobian.
    :param coupling: The entries to add.
    :returns: The CSR matrix, without the entries that are zero, and the same matrix as blocks.
    """
    size = blocked.blocksize[0]
    blocked = sparse.bsr_array(blocked + sparse.bsr_array(coupling, blocksize=(size, size)))
    matrix = sparse.csr_array(blocked.tocsr())
    matrix.eliminate_zeros()
    return matrix, blocked


def build_blocked_system(
    *, workspace: SolverWorkspace, aquifers: Boolean = True
) -> tuple[sparse.bsr_array, typing.Callable[[], sparse.csr_array]]:
    """
    Builds the matrix of `J dx = -R` with the wells' cross entries as blocks, and a way to get it
    as CSR that converts only when it is called, once. The compiled solve reads the blocks only.

    :param workspace: The solver workspace, assembled.
    :param aquifers: Whether the aquifers' coupling is in the matrix, as `build_coupling_matrix`.
    :returns: The blocks of the system's unknowns per cell, which may share memory with the
        workspace so are read, not changed, and a function that returns the CSR matrix.
    """
    blocked = build_merged_blocks(workspace=workspace, aquifers=aquifers)
    convert: typing.Callable[..., sparse.csr_array] = convert_blocks_to_matrix
    if blocked is None:
        coupling = build_coupling_matrix(workspace=workspace, aquifers=aquifers)
        if coupling is not None:
            matrix, blocked = add_coupling(
                blocked=build_jacobian_matrix(workspace=workspace), coupling=coupling
            )
            return blocked, lambda: matrix

        blocked = build_jacobian_matrix(workspace=workspace)
        convert = convert_jacobian_to_matrix

    kept: list[sparse.csr_array] = []

    def get_matrix() -> sparse.csr_array:
        if not kept:
            kept.append(convert(blocked=blocked))
        return kept[0]

    return blocked, get_matrix


def build_system_matrices(
    *, workspace: SolverWorkspace, aquifers: Boolean = True
) -> tuple[sparse.csr_array, sparse.bsr_array]:
    """
    Builds the matrix of `J dx = -R` with the wells' cross entries, in the two forms the solve
    reads: CSR for the Krylov products and solvers, and BSR for the block preconditioners. The
    wells' cross entries and the aquifers' coupling, if it is in the matrix, are written into a kept
    merged block pattern (`build_merged_blocks`). SciPy sums them in only when the pattern is too
    large.

    :param workspace: The solver workspace, assembled.
    :param aquifers: Whether the aquifers' coupling is in the matrix, as `build_coupling_matrix`.
    :returns: The CSR matrix, and the same matrix as blocks of the system's unknowns per cell. The
        blocks may share memory with the workspace, so they are read, not changed.
    """
    blocked, get_matrix = build_blocked_system(workspace=workspace, aquifers=aquifers)
    return get_matrix(), blocked


class AquiferBorder(typing.NamedTuple):
    """The aquifers' coupling as sparse columns, for the bordered form of the system."""

    u: sparse.csr_array
    """Shape `(n, m)`. Where each term enters the equations."""

    v: sparse.csr_array
    """Shape `(n, m)`. What each term reads of the unknowns."""

    rate_derivatives: typing.Any
    """Shape `(m,)`. The `Λ` of each term."""

    diagonal: sparse.csr_array
    """Shape `(n, n)`. What of the terms the block Jacobian holds already."""


def build_aquifer_border(*, terms: AquiferLowRank, size: Integer) -> AquiferBorder:
    """
    Puts the terms of an aquifer coupling in sparse matrices.

    :param terms: The aquifers' coupling, `get_aquifer_low_rank`.
    :param size: The number of unknowns.
    :returns: The border.
    """
    m = int(terms.size)
    return AquiferBorder(
        u=sparse.csr_array((terms.u_values, (terms.u_rows, terms.u_columns)), shape=(size, m)),
        v=sparse.csr_array((terms.v_values, (terms.v_rows, terms.v_columns)), shape=(size, m)),
        rate_derivatives=terms.rate_derivatives,
        diagonal=sparse.csr_array(
            (terms.diagonal_values, (terms.diagonal_rows, terms.diagonal_columns)),
            shape=(size, size),
        ),
    )


def build_bordered_matrix(*, matrix: sparse.csr_array, border: AquiferBorder) -> sparse.csr_array:
    """
    Builds the system with one more unknown for each aquifer term, `y_k = Λ_k v_k^T x`, so that the
    coupling needs `2 F` entries a term and not `F^2`:

    `[[A - D, U], [-V^T, Λ^-1]] [x; y] = [b; 0]`, where `A` is the matrix with the cells' own
    entries `D` of the coupling, which it holds already.

    :param matrix: The matrix without the aquifers' coupling.
    :param border: The aquifers' coupling.
    :returns: The `(n + m)` square matrix.
    """
    return sparse.csr_array(
        sparse.bmat(
            [
                [matrix - border.diagonal, border.u],
                [-border.v.T, sparse.diags_array(1.0 / border.rate_derivatives)],
            ],
            format="csr",
        )
    )


def compute_forcing_term(
    *, newton_options: NewtonOptions, current: Number, previous: Number | None, last_term: Number
) -> Number:
    """
    The relative residual an iterative solve of this Newton iteration is held to.

    Eisenstat and Walker's second choice, `0.9 (r_k / r_{k-1})^2`, guarded against a sudden drop by
    the previous term and kept between `linear_tolerance` and `maximum_forcing_term`. The first
    iteration, which has no ratio, gets the loosest.

    :param newton_options: The Newton settings.
    :param current: The worst normalized residual of this iteration.
    :param previous: That of the last one, `None` at the first.
    :param last_term: The term of the last iteration.
    :returns: The tolerance.
    """
    tightest = float(newton_options.linear_tolerance)
    loosest = max(float(newton_options.maximum_forcing_term), tightest)
    if not newton_options.use_eisenstat_walker_forcing or previous is None or previous <= 0.0:
        return loosest if newton_options.use_eisenstat_walker_forcing else tightest

    term = 0.9 * (current / previous) ** 2
    guard = 0.9 * last_term**2
    if guard > 0.1:
        term = max(term, guard)
    return min(max(term, tightest), loosest)


def get_kernel_parameters(
    *, workspace: SolverWorkspace, newton_options: NewtonOptions
) -> KernelParameters:
    """
    The parameters of every solver and preconditioner, made at the first solve of a set of options
    and kept in the solver workspace for as long as the options are the same object.

    :param workspace: The solver workspace.
    :param newton_options: The Newton settings.
    :returns: The parameters.
    """
    options = newton_options.linear_options
    cache = workspace.linear_cache if workspace.linear_cache is not None else {}
    kept = cache.get("parameters")
    if kept is not None and kept[0] is options:
        return kept[1]
    made = make_kernel_parameters(options, pressure_index=PRESSURE_INDEX)
    cache["parameters"] = (options, made)
    return made


def get_linear_workspace(
    *, workspace: SolverWorkspace, blocked: sparse.bsr_array, size: Integer
) -> LinearWorkspace:
    """
    The linear workspace of the matrix pattern, made when the run first solves and kept in the
    solver workspace until the pattern changes.

    :param workspace: The solver workspace.
    :param blocked: The matrix as blocks.
    :param size: The unknowns per cell.
    :returns: The workspace, which holds the preconditioners' arrays.
    """
    cache = workspace.linear_cache if workspace.linear_cache is not None else {}
    kept: LinearWorkspace | None = cache.get("workspace")
    sources = cache.get("sources")
    if (
        kept is not None
        and kept.size == size
        and (
            (
                sources is not None
                and sources[0] is blocked.indptr
                and sources[1] is blocked.indices
            )
            or kept.matches(indptr=blocked.indptr, indices=blocked.indices)
        )
    ):
        cache["sources"] = (blocked.indptr, blocked.indices)
        return kept

    made = build_linear_workspace(indptr=blocked.indptr, indices=blocked.indices, size=size)
    cache["workspace"] = made
    cache["sources"] = (blocked.indptr, blocked.indices)
    return made


def get_static_strengths(*, workspace: SolverWorkspace, linear: LinearWorkspace) -> npt.NDArray:
    """
    The coupling of each entry of the matrix pattern that decides the multigrid aggregates: the
    flow transmissibilities of the connections as a graph Laplacian (the sum on the diagonal,
    minus the transmissibility between two rows), zero for an entry that is no connection, such as
    a well's. It depends on the grid and the pattern only, so the aggregates do not depend on the
    solves that came before. Kept until the connections or the pattern change.

    :param workspace: The solver workspace.
    :param linear: The linear workspace of the matrix pattern.
    :returns: Shape `(n_blocks,)`, one value for each block of the pattern.
    """
    connections = workspace.topology.connections
    cache = workspace.linear_cache if workspace.linear_cache is not None else {}
    kept = cache.get("strengths")
    if kept is not None and kept[0] is connections and kept[1] is linear:
        return kept[2]

    n = linear.n_rows
    first = connections.rows[:, 0].astype(np.int64)
    second = connections.rows[:, 1].astype(np.int64)
    flow = connections.transmissibility
    laplacian = sparse.coo_array(
        (  # type: ignore[call-arg]
            np.concatenate([-flow, -flow, flow, flow]),
            (
                np.concatenate([first, second, first, second]),
                np.concatenate([second, first, first, second]),
            ),
        ),
        shape=(n, n),
    ).tocsr()
    coupling = laplacian.tocoo()
    coupling_keys = coupling.row.astype(np.int64) * n + coupling.col
    order = np.argsort(coupling_keys)
    coupling_keys = coupling_keys[order]
    coupling_values = coupling.data[order]

    entry_rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(linear.indptr))
    entry_keys = entry_rows * n + linear.indices
    position = np.minimum(
        np.searchsorted(coupling_keys, entry_keys), max(coupling_keys.shape[0] - 1, 0)
    )
    if coupling_keys.shape[0] == 0:
        strengths = np.zeros(entry_keys.shape[0])
    else:
        strengths = np.where(coupling_keys[position] == entry_keys, coupling_values[position], 0.0)
    cache["strengths"] = (connections, linear, strengths)
    return strengths


def subtract_cell_entries(
    *, values: typing.Any, linear: LinearWorkspace, border: AquiferBorder
) -> None:
    """
    Takes the cells' own entries of an aquifer's coupling off the diagonal blocks, which the
    low-rank term holds.

    :param values: The copy of the blocks, changed in place.
    :param linear: The linear workspace of the pattern.
    :param border: The aquifers' coupling.
    """
    coupling = border.diagonal.tocoo()
    size = linear.size
    rows = coupling.row
    np.subtract.at(
        values,
        (linear.diagonal_slots[rows // size], rows % size, coupling.col % size),
        coupling.data,
    )


def scale_low_rank_term(
    *, border: AquiferBorder, row_scale: typing.Any, column_scale: typing.Any
) -> LowRankTerm:
    """
    Scales the aquifers' term with the system: `R U Λ (C V)^T`.

    :param border: The aquifers' coupling.
    :param row_scale: The factor of each equation.
    :param column_scale: The factor of each unknown.
    :returns: The scaled term.
    """
    return LowRankTerm(
        u=sparse.csr_array(sparse.diags_array(row_scale) @ border.u),
        v=sparse.csr_array(sparse.diags_array(column_scale) @ border.v),
        rate_derivatives=border.rate_derivatives,
    )


def solve_directly(
    *,
    blocked: sparse.bsr_array,
    get_matrix: typing.Callable[[], sparse.csr_array],
    border: AquiferBorder | None,
    rhs: typing.Any,
) -> typing.Any:
    """
    Solves the system as assembled by sparse LU.

    :param blocked: The matrix as blocks, without an aquifer's coupling when there is a border.
    :param get_matrix: Makes the matrix as CSR.
    :param border: The aquifers' coupling, `None` for none.
    :param rhs: The right-hand side.
    :returns: The solution.
    :raises SolverError: If the matrix is singular.
    """
    if border is None:
        return sparse_solve(matrix=blocked, rhs=rhs)

    bordered = build_bordered_matrix(matrix=get_matrix(), border=border)
    solution = sparse_solve(
        matrix=bordered,
        rhs=np.concatenate([rhs, np.zeros(border.u.shape[1])]),  # type: ignore[index]
    )
    return solution[: rhs.shape[0]]


def compute_assembled_residual(
    *,
    get_matrix: typing.Callable[[], sparse.csr_array],
    border: AquiferBorder | None,
    solution: typing.Any,
    rhs: typing.Any,
) -> Number:
    """
    The relative residual of a solution on the system as assembled.

    :param get_matrix: Makes the matrix as CSR.
    :param border: The aquifers' coupling, `None` for none.
    :param solution: The solution.
    :param rhs: The right-hand side.
    :returns: `|A x - b| / |b|`, zero for a zero right-hand side.
    """
    if border is not None:
        applied = (get_matrix() - border.diagonal) @ solution + border.u @ (
            border.rate_derivatives * (border.v.T @ solution)
        )
    else:
        applied = get_matrix() @ solution
    norm = float(np.linalg.norm(rhs))
    return float(np.linalg.norm(applied - rhs)) / norm if norm > 0.0 else 0.0


def solve_linear_system(
    *,
    workspace: SolverWorkspace,
    newton_options: NewtonOptions,
    tolerance: Number | None = None,
    memory: LinearSolveMemory | None = None,
    profile: list[Integer] | None = None,
) -> LinearSolveResult:
    """
    Solves `J dx = -R` into `system.update`.

    The solvers of `newton_options.linear_solver` are tried in order with each preconditioner of
    `linear_preconditioner`: every preconditioner is set up once, and each solver runs on it before
    the next preconditioner is tried. With `reuse_preconditioner` a preconditioner of the last solve
    of the Newton loop is kept, `"cpr"` keeping only its pressure solve; a kept one that does not
    converge is set up again. A solve that every attempt fails is solved directly if the system has
    at most `DirectOptions.maximum_rows` unknowns, or if `"direct"` ends the chain, and otherwise
    fails with the attempts listed. `"direct"` alone sets up no preconditioner.

    With `linear_scaling` the solve is of a scaled copy of the blocks and right-hand side, and its
    residual is measured on the system as assembled. An aquifer's coupling is a low-rank term:
    scaled with the system, applied in the product and corrected for in the preconditioner.

    :param workspace: The solver workspace, assembled.
    :param newton_options: The Newton settings, which carry the linear solver settings.
    :param tolerance: The relative residual an iterative solve must reach, `linear_tolerance`
        without it.
    :param memory: What the earlier solves of this Newton loop left, updated.
    :param profile: Where the time of the matrix build (`LINEAR_SETUP`), of the solve
        (`LINEAR_SOLVE`) and its iterations are added, a list as `bores.profiling.new_profile`
        makes it. `None` takes no reading.
    :returns: The relative residual, the iterations of every attempt and the clock reading at its
        end.
    :raises SimulationError: If the system cannot be solved.
    """
    started = clock.perf_counter_ns() if profile is not None else 0

    system = workspace.system
    size = int(system.update.shape[1])
    terms = get_aquifer_low_rank(workspace=workspace)
    blocked, get_matrix = build_blocked_system(workspace=workspace, aquifers=terms is None)
    border = (
        build_aquifer_border(terms=terms, size=int(blocked.shape[0]))
        if terms is not None
        else None
    )
    linear = get_linear_workspace(workspace=workspace, blocked=blocked, size=size)
    n_unknowns = linear.n_unknowns

    rhs = linear.get_vector("rhs")
    np.negative(system.residual.reshape(-1), out=rhs)
    tolerance = float(newton_options.linear_tolerance if tolerance is None else tolerance)
    maximum_iterations = int(newton_options.maximum_linear_iterations)
    solver_names = newton_options.get_solver_chain()
    preconditioner_names = newton_options.get_preconditioner_chain()
    parameters = get_kernel_parameters(workspace=workspace, newton_options=newton_options)
    direct_options = newton_options.linear_options.direct
    direct_last = solver_names[-1] == DIRECT
    iterative = tuple(name for name in solver_names if name != DIRECT)
    gcrot_options = newton_options.linear_options.gcrot

    values = blocked.data
    prepared_rhs = rhs
    scaled = newton_options.linear_scaling is not False
    term = (
        LowRankTerm(u=border.u, v=border.v, rate_derivatives=border.rate_derivatives)
        if border is not None
        else None
    )
    column_scale = None
    if iterative and (scaled or border is not None):
        values = linear.get_array(name="system_values", shape=blocked.data.shape)  # type: ignore[arg-type]
        np.copyto(values, blocked.data)
        if border is not None:
            subtract_cell_entries(values=values, linear=linear, border=border)

        if scaled:
            prepared_rhs = linear.get_vector("scaled_rhs")
            np.copyto(prepared_rhs, rhs)
            factors = apply_scaling(
                block=linear.block,
                indptr=linear.indptr,
                indices=linear.indices,
                values=values,
                diagonal_slots=linear.diagonal_slots,
                rhs=prepared_rhs,
                methods=get_method_codes(newton_options.linear_scaling),  # type: ignore[arg-type]
                row_scale=linear.get_vector("row_scale"),
                column_scale=linear.get_vector("column_scale"),
                column_work=linear.get_vector("column_work"),
            )
            column_scale = factors.column_scale
            if border is not None:
                term = scale_low_rank_term(
                    border=border,
                    row_scale=factors.row_scale,
                    column_scale=factors.column_scale,
                )

    matrix = linear.get_matrix(values=values)
    empty_border = EMPTY_BORDER

    prepared = 0
    if profile is not None:
        prepared = clock.perf_counter_ns()
        profile[LINEAR_SETUP] += prepared - started

    attempts: list[status.Attempt] = []
    solved = None
    total_iterations = 0
    counts = matrix.counts
    products_before, applications_before = counts

    def record(*, direct: Boolean) -> Integer:
        """Adds what the solve did to the profile, however it ended, and reads the clock."""
        if profile is None:
            return 0

        now = clock.perf_counter_ns()
        profile[LINEAR_SOLVE] += now - prepared
        profile[LINEAR_ITERATIONS] += total_iterations
        profile[LINEAR_PRODUCTS] += int(counts[0] - products_before)
        profile[PRECONDITIONER_APPLICATIONS] += int(counts[1] - applications_before)
        profile[DIRECT_SOLVES] += int(direct)
        return now

    if iterative:
        check_solve_arguments(
            workspace=linear,
            indptr=matrix.indptr,
            indices=matrix.indices,
            values=values,
            rhs=prepared_rhs,
            tolerance=tolerance,
            maximum_iterations=maximum_iterations,
        )

    for preconditioner_name in preconditioner_names if iterative else ():
        solvers = tuple(
            name
            for name in newton_options.get_solver_chain(preconditioner=preconditioner_name)
            if name != DIRECT
        )
        preconditioner_parameters = parameters.get_preconditioner(preconditioner_name)
        reusable = (
            memory is not None
            and newton_options.reuse_preconditioner
            and memory.pattern is linear
            and preconditioner_name in memory.setups
        )
        # CPR keeps its pressure solve alone and refreshes the second stage each time, as a kept
        # second stage often does not converge; the others keep the whole setup
        keep_pressure = (
            reusable
            and preconditioner_name == "cpr"
            and memory.iterations < 2 * max(memory.fresh_iterations, 1)  # type: ignore[union-attr]
        )
        kept = None
        if (
            reusable
            and preconditioner_name != "cpr"
            and memory.iterations <= newton_options.preconditioner_refresh_iterations  # type: ignore[union-attr]
        ):
            kept = memory.setups[preconditioner_name]  # type: ignore[union-attr]

        plans: list[tuple[SetupResult | None, Boolean]] = [(None, False)]
        if kept is not None or keep_pressure:
            plans.insert(0, (kept, keep_pressure))

        for kept_setup, keep in plans:
            setup = kept_setup
            if setup is None:
                setup = setup_preconditioner(
                    workspace=linear,
                    matrix=matrix,
                    name=preconditioner_name,
                    parameters=preconditioner_parameters,
                    strengths=(
                        get_static_strengths(workspace=workspace, linear=linear)
                        if preconditioner_name in MULTIGRID_PRECONDITIONERS
                        else None
                    ),
                    keep_pressure=keep,
                )
                if setup.code != status.CONVERGED:
                    attempts.append(
                        status.Attempt(
                            solver=solvers[0],
                            preconditioner=preconditioner_name,
                            code=setup.code,
                            row=setup.row,
                        )
                    )
                    break

            used = setup
            border_data = empty_border
            if term is not None:
                data = used.data
                border_data = build_border(
                    workspace=linear,
                    term=term,
                    size=n_unknowns,
                    apply_preconditioner=lambda vector, out, data=data: apply_preconditioner_to(
                        workspace=linear,
                        matrix=matrix,
                        data=data,
                        border=empty_border,
                        rhs=vector,
                        out=out,
                    ),
                )

            for solver_name in solvers:
                recycled = (
                    solver_name == "gcrot"
                    and gcrot_options.recycling
                    and memory is not None
                    and memory.pattern is linear
                    and memory.recycle_baseline is not None
                    and not memory.recycle_stopped
                    and memory.switched <= RECYCLING_SWITCH_FRACTION * linear.n_rows
                )
                result = krylov_solve(
                    workspace=linear,
                    matrix=matrix,
                    data=used.data,
                    border=border_data,
                    rhs=prepared_rhs,
                    solver=solver_name,
                    tolerance=tolerance,
                    maximum_iterations=maximum_iterations,
                    parameters=parameters.get_solver(solver_name),
                    recycled=recycled,
                )
                total_iterations += result.iterations
                if result.code == status.CONVERGED:
                    solved = result
                    if solver_name == "gcrot" and memory is not None:
                        if not recycled:
                            memory.recycle_baseline = result.iterations
                        elif (
                            memory.recycle_baseline - result.iterations  # type: ignore[operator]
                        ) * APPLY_COSTS[preconditioner_name] < gcrot_options.recycle:
                            memory.recycle_stopped = True
                    break
                attempts.append(
                    status.Attempt(
                        solver=solver_name,
                        preconditioner=preconditioner_name,
                        code=result.code,
                        iterations=result.iterations,
                        residual=result.residual,
                        target=tolerance,
                    )
                )

            if solved is not None:
                if memory is not None:
                    memory.setups[preconditioner_name] = used
                    memory.iterations = solved.iterations
                    memory.pattern = linear
                    memory.switched = 0
                    if kept_setup is None and not keep:
                        memory.fresh_iterations = solved.iterations
                break
        if solved is not None:
            break

    if solved is not None:
        solution = solved.solution
        if column_scale is not None:
            unscale_solution(solution=solution, column_scale=column_scale)

        residual = (
            compute_assembled_residual(
                get_matrix=get_matrix,
                border=border,
                solution=solution,
                rhs=rhs,
            )
            if scaled
            else float(solved.residual)
        )
    else:
        allowed = direct_last or not iterative or n_unknowns <= direct_options.maximum_rows
        if not allowed:
            record(direct=False)
            status.raise_linear_failure(attempts=attempts, size=n_unknowns)
        try:
            solution = solve_directly(
                blocked=blocked, get_matrix=get_matrix, border=border, rhs=rhs
            )
        except SolverError as exc:
            attempts.append(
                status.Attempt(solver=DIRECT, preconditioner=None, code=status.SINGULAR_MATRIX)
            )
            record(direct=False)
            raise SimulationError(
                f"The linear solve of {n_unknowns} unknowns failed, and so did the direct solve: "
                f"{exc}"
            ) from exc
        residual = compute_assembled_residual(
            get_matrix=get_matrix, border=border, solution=solution, rhs=rhs
        )

    system.update[:] = solution.reshape(system.update.shape)
    finished = record(direct=solved is None)
    return LinearSolveResult(
        residual_norm=residual, iterations=total_iterations, finished=finished
    )
