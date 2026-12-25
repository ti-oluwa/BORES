"""
The linear system of a Newton iteration, `J dx = -R`, and its solve.

`J` is the block Jacobian in `LinearSystem.block_values` on the pattern of `Topology.pattern`. This
module builds it as a scipy sparse matrix, with the entries the block pattern has no place for
(how a well's cells depend on each other through its bottom-hole pressure and its rates), and
solves it with a solver of `bores.solvers.linear.legacy_solvers`. `"direct"` is a sparse
LU: exact, and what every iterative solver is compared with. It fills in badly on large
three-dimensional models. An aquifer's coupling between its cells is still left out.
"""

import time as clock
import typing

import attrs
import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import LinearOperator

from bores.errors import PreconditionerError, SimulationError, SolverError
from bores.profile import LINEAR_ITERATIONS, LINEAR_SETUP, LINEAR_SOLVE
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.boundary import AquiferLowRank, get_aquifer_coupling, get_aquifer_low_rank
from bores.solvers.linear.krylov import (
    KRYLOV_METHODS,
    BlockFactorization,
    KrylovSolution,
    LowRankUpdate,
)
from bores.solvers.linear.krylov import (
    solve_system as krylov_solver,
)
from bores.solvers.linear.legacy_preconditioners import build_preconditioner
from bores.solvers.linear.legacy_solvers import solve_system
from bores.solvers.linear.merge import build_merged_blocks, convert_blocks_to_matrix
from bores.solvers.linear.scaling import scale_system
from bores.solvers.wells import get_cross_entries
from bores.solvers.workspace import SolverWorkspace
from bores.types import Boolean, Integer, Number

__all__ = [
    "DIRECT_FALLBACK_ROW_LIMIT",
    "LinearSolveMemory",
    "LinearSolveResult",
    "build_aquifer_border",
    "build_blocked_system",
    "build_bordered_matrix",
    "build_coupling_matrix",
    "build_jacobian_matrix",
    "build_system_matrices",
    "solve_linear_system",
]


@attrs.define
class LinearSolveMemory:
    """What the linear solves of one Newton loop keep, so a later solve can reuse the preconditioner."""

    factorization: BlockFactorization | None = None
    """The block ILU(0) of the last compiled solve, `None` before the first."""

    iterations: Integer = 0
    """Iterations the last compiled solve took."""


class LinearSolveResult(typing.NamedTuple):
    """What a solve of `J dx = -R` reports."""

    residual_norm: Number
    """`|J dx + R|` relative to `|R|`, zero for a zero right-hand side."""

    iterations: Integer
    """Krylov iterations, 0 for a direct solve and for a solver that does not report them."""

    finished: Integer = 0
    """The `time.perf_counter_ns()` reading taken when the solve ended, for the caller to start
    its next phase from."""


DIRECT_FALLBACK_ROW_LIMIT = 50_000
"""
The most unknowns of a system that an iterative solve that failed may fall back to the sparse LU
for (`NewtonOptions.fallback_to_direct`). The cost of the factorization grows much faster than the
unknowns, so above this a failed solve fails the Newton iteration, and the step is cut.
"""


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


def build_scipy_matrices(
    *, workspace: SolverWorkspace, aquifers: Boolean = True
) -> tuple[sparse.csr_array, sparse.bsr_array]:
    """
    Builds the matrix of `J dx = -R` with the wells' cross entries by SciPy sums, for what the
    merged pattern does not take.

    :param workspace: The solver workspace, assembled.
    :param aquifers: Whether the aquifers' coupling is in the matrix, as `build_coupling_matrix`.
    :returns: The CSR matrix and the same matrix as blocks.
    """
    blocked = build_jacobian_matrix(workspace=workspace)
    coupling = build_coupling_matrix(workspace=workspace, aquifers=aquifers)
    if coupling is None:
        return sparse.csr_array(blocked.tocsr()), blocked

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
    if blocked is None:
        matrix, blocked = build_scipy_matrices(workspace=workspace, aquifers=aquifers)
        return blocked, lambda: matrix

    kept: list[sparse.csr_array] = []

    def get_matrix() -> sparse.csr_array:
        if not kept:
            kept.append(convert_blocks_to_matrix(blocked=blocked))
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


def make_bordered_preconditioner(
    *, inner: LinearOperator | None, border: AquiferBorder
) -> LinearOperator:
    """
    Preconditions the bordered system with the preconditioner of the matrix it is built on: the
    exact block elimination of the border, whose Schur complement is a matrix of one row for
    each aquifer term, with the inner preconditioner standing in for the inverse of the matrix.

    :param inner: A preconditioner of the matrix without the border, `None` for none.
    :param border: The aquifers' coupling.
    :returns: A preconditioner of the bordered matrix.
    """
    n, m = border.u.shape  # type: ignore[assignment]

    def apply_inner(vector: typing.Any) -> typing.Any:
        return vector if inner is None else inner @ vector

    u_columns = border.u.toarray()
    schur = np.diag(1.0 / border.rate_derivatives) + border.v.T @ np.column_stack([
        apply_inner(u_columns[:, k]) for k in range(m)
    ])
    schur_inverse = np.linalg.inv(schur)

    def matvec(vector: typing.Any) -> typing.Any:
        vector = np.asarray(vector).ravel()
        rhs_x, rhs_y = vector[:n], vector[n:]
        y = schur_inverse @ (rhs_y + border.v.T @ apply_inner(rhs_x))
        x = apply_inner(rhs_x - border.u @ y)
        return np.concatenate([x, y])

    return LinearOperator(shape=(n + m, n + m), matvec=matvec, dtype=np.float64)  # type: ignore[arg-type]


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
    if not newton_options.eisenstat_walker or previous is None or previous <= 0.0:
        return loosest if newton_options.eisenstat_walker else tightest

    term = 0.9 * (current / previous) ** 2
    guard = 0.9 * last_term**2
    if guard > 0.1:
        term = max(term, guard)
    return min(max(term, tightest), loosest)


COMPILED_SOLVERS = frozenset(("bicgstab", *KRYLOV_METHODS))
"""The solvers that have a compiled form."""


def compiled_solve(
    *,
    blocked: sparse.bsr_array,
    rhs: typing.Any,
    name: str,
    tolerance: Number,
    newton_options: NewtonOptions,
    memory: LinearSolveMemory | None,
    border: AquiferBorder | None = None,
) -> KrylovSolution | None:
    """
    Solves with a compiled Krylov solver, on the preconditioner of the last solve when
    `newton_options.reuse_factorization` allows it, and on a fresh one when that fails.

    With an aquifer `border` the system is `K x = rhs` with `K = blocked + U Λ V^T`: the
    unknowns of the border are eliminated, so the solve is of `n` unknowns, the block ILU(0) is of
    `blocked` and the preconditioner has the Woodbury correction of the border, which is rebuilt
    for every solve and every factorization, a reused one included. A border larger than
    `newton_options.compiled_border_size_limit` (`n * m` entries of the dense `Y = M^-1 U`) is
    left to the caller.

    :param blocked: The matrix as blocks of three. With a border it is without the cells' own
        entries of the coupling (`border.diagonal`), which `U Λ V^T` holds.
    :param rhs: The right-hand side.
    :param name: The solver, `"bicgstab"`, `"gmres"`, `"lgmres"` or `"gcrotmk"`.
    :param tolerance: The relative residual to reach.
    :param newton_options: The Newton settings.
    :param memory: What the earlier solves of this Newton loop left, updated with this solve.
    :param border: The aquifers' coupling, `None` for none.
    :returns: The solution, or `None` if it did not reach ten times the tolerance or the border is
        too large, which the caller solves another way.
    """
    update = None
    if border is not None:
        if (
            blocked.shape[0] * border.rate_derivatives.shape[0]
            > newton_options.compiled_border_size_limit
        ):
            return None
        update = LowRankUpdate(u=border.u, v=border.v, rate_derivatives=border.rate_derivatives)

    kept = None
    if (
        memory is not None
        and newton_options.reuse_factorization
        and memory.factorization is not None
        and memory.iterations <= newton_options.factorization_refresh_iterations
        and memory.factorization.factors.shape[0] == blocked.indices.shape[0]
    ):
        kept = memory.factorization

    limit = 10.0 * tolerance
    for factorization in (kept, None) if kept is not None else (None,):
        result = krylov_solver(
            blocked=blocked,
            rhs=rhs,
            solver=name,
            tolerance=tolerance,
            maximum_iterations=newton_options.maximum_linear_iterations,
            factorization=factorization,
            update=update,
        )
        if result is not None and result.residual_norm <= limit:
            if memory is not None:
                memory.factorization = result.factorization
                memory.iterations = result.iterations
            return result
    return None


def solve_linear_system(
    *,
    workspace: SolverWorkspace,
    newton_options: NewtonOptions,
    tolerance: Number | None = None,
    memory: LinearSolveMemory | None = None,
    profile: list[Integer] | None = None,
) -> LinearSolveResult:
    """
    Solves `J dx = -R` with the solver the options name, into `system.update`.

    The solver is any of the registry (`"direct"` is a sparse LU), run on the Jacobian with the
    wells' cross entries and, if iterative, preconditioned by `newton_options.linear_preconditioner`
    (CPR is built for the block size of the system). `"auto"` is BiCGSTAB then GMRES above
    `direct_solve_row_limit` unknowns, at `tolerance`. Up to that limit it is the compiled BiCGSTAB
    at `newton_options.linear_tolerance`, whatever `tolerance` is (a small system is not given the
    forcing term), and the sparse LU when the solve cannot run compiled (`compiled_solver_enabled`
    is false, or the unknowns per cell are not three) or does not converge. `"direct"` is always the
    sparse LU.

    When `newton_options.compiled_solver_enabled` and the system has 3x3 blocks, the leading
    solvers that have a compiled form (`COMPILED_SOLVERS`) run compiled, on the blocks. An aquifer
    coupling is carried as a low-rank term of the compiled solve (`compiled_solve`), up to
    `compiled_border_size_limit`; the scaled system has none. A scaled system is put back into 3x3
    blocks (the scales are diagonal, so the block pattern is the same) and its solution is
    unscaled. A compiled solve that fails, and the solvers after it, run in SciPy, an aquifer
    coupling as the bordered system `build_bordered_matrix` with its own preconditioner. If all
    fail and `fallback_to_direct` is set, the iteration is solved directly, if the system has at
    most `DIRECT_FALLBACK_ROW_LIMIT` unknowns, and fails otherwise.

    :param workspace: The solver workspace, assembled.
    :param newton_options: The Newton settings, which carry the linear solver settings.
    :param tolerance: The relative residual an iterative solve must reach, `linear_tolerance`
        without it.
    :param memory: What the earlier solves of this Newton loop left, which
        `newton_options.reuse_factorization` lets this solve reuse. It is updated.
    :param profile: Where the time of the matrix build (`LINEAR_SETUP`), of the solve
        (`LINEAR_SOLVE`) and its iterations are added, a list as `bores.profile.new_profile`
        makes it. `None` takes no reading.
    :returns: The relative residual, the number of Krylov iterations of the solve and the clock
        reading at its end.
    :raises SimulationError: If the system cannot be solved.
    """
    started = clock.perf_counter_ns() if profile is not None else 0

    system = workspace.system
    block_size = system.update.shape[1]
    # The aquifers' coupling is carried as a border of the system, not as dense blocks of its
    # matrix. A scaled system keeps the dense form, which the scaling has to see.
    terms = (
        get_aquifer_low_rank(workspace=workspace)
        if newton_options.linear_scaling is None
        else None
    )
    blocked, get_matrix = build_blocked_system(workspace=workspace, aquifers=terms is None)
    size = blocked.shape[0]
    border = build_aquifer_border(terms=terms, size=size) if terms is not None else None
    rhs = -system.residual.ravel()
    scaled = newton_options.linear_scaling is not None
    preconditioner: typing.Any = newton_options.linear_preconditioner
    # An unscaled system's block form is already in hand, so the block ILU does not rebuild it
    blocked_hint = blocked if preconditioner == "block_ilu" and not scaled else None

    solver = newton_options.linear_solver
    tolerance = float(newton_options.linear_tolerance if tolerance is None else tolerance)
    # A small system is not given the forcing term: a loose Krylov solve there costs Newton
    # iterations and rejected steps, and the solve is cheap at `linear_tolerance`.
    compiled_names: tuple[str, ...] = (solver,) if isinstance(solver, str) else tuple(solver)
    if isinstance(solver, str) and solver == "auto":
        if size <= newton_options.direct_solve_row_limit:
            # BiCGSTAB at `linear_tolerance` when it can run compiled, the sparse LU when it
            # cannot, or when it does not converge
            solver = "direct"
            compiled_names = ("bicgstab",)
            tolerance = float(newton_options.linear_tolerance)
        else:
            solver = compiled_names = ("bicgstab", "gmres")

    system_matrix: sparse.csr_array | None = None
    scaled_matrix: sparse.csr_array | None = None
    system_rhs, column_scale = rhs, None
    if newton_options.linear_scaling is not None:
        scaled_matrix, system_rhs, column_scale = scale_system(
            get_matrix(),  # type: ignore[arg-type]
            rhs,
            methods=newton_options.linear_scaling,
        )
        system_matrix = scaled_matrix

    prepared = 0
    if profile is not None:
        prepared = clock.perf_counter_ns()
        profile[LINEAR_SETUP] += prepared - started
    solution = None
    compiled: KrylovSolution | None = None
    if newton_options.compiled_solver_enabled and block_size == 3:
        # Scaling keeps the 3x3 block pattern (each scale is diagonal), so the scaled matrix
        # goes back to blocks, and the solution is unscaled below like any other.
        compiled_blocked = (
            blocked
            if scaled_matrix is None
            else scaled_matrix.tobsr(blocksize=(block_size, block_size))
        )
        if border is not None:
            # The cells' own entries of the coupling are in the blocks and in `U Λ V^T`
            compiled_blocked = sparse.bsr_array(
                compiled_blocked - border.diagonal.tobsr(blocksize=(block_size, block_size))
            )
        for name in compiled_names:
            if name not in COMPILED_SOLVERS:
                break
            compiled = compiled_solve(
                blocked=compiled_blocked,
                rhs=system_rhs,
                name=name,
                tolerance=tolerance,
                newton_options=newton_options,
                memory=memory,
                border=border,
            )
            if compiled is not None:
                solution = compiled.solution
                break

    if solution is None and border is not None:
        matrix = get_matrix()
        system_matrix = build_bordered_matrix(matrix=matrix, border=border)
        system_rhs = np.concatenate([rhs, np.zeros(border.u.shape[1])])  # type: ignore[arg-type]
        if solver != "direct":
            preconditioner = make_bordered_preconditioner(
                inner=build_preconditioner(
                    name=preconditioner,
                    matrix=matrix,
                    block_size=block_size,
                    blocked=blocked_hint,
                ),
                border=border,
            )

    allow_direct_fallback = bool(newton_options.fallback_to_direct) and (
        size <= DIRECT_FALLBACK_ROW_LIMIT
    )
    try:
        if solution is None:
            solution = solve_system(
                get_matrix() if system_matrix is None else system_matrix,
                system_rhs,
                maximum_iterations=int(newton_options.maximum_linear_iterations),
                rtol=tolerance,
                atol=tolerance * float(np.linalg.norm(system_rhs)),
                solver=solver,
                preconditioner=preconditioner,
                block_size=block_size,
                blocked=blocked_hint,
                fallback_to_direct=allow_direct_fallback,
            )
    except (SolverError, PreconditionerError) as exc:
        raise SimulationError(f"The iterative linear solve failed: {exc}") from exc

    if column_scale is not None:
        solution = solution * column_scale

    solution = solution[: rhs.shape[0]]

    if not np.all(np.isfinite(solution)):
        raise SimulationError("The linear solve returned a value that is not finite.")

    system.update[:] = solution.reshape(system.update.shape)
    norm = np.linalg.norm(rhs)
    if compiled is not None and not scaled:
        finished = 0
        if profile is not None:
            finished = clock.perf_counter_ns()
            profile[LINEAR_SOLVE] += finished - prepared
            profile[LINEAR_ITERATIONS] += compiled.iterations
        return LinearSolveResult(
            residual_norm=compiled.residual_norm,
            iterations=compiled.iterations,
            finished=finished,
        )

    if border is not None:
        # The matrix without the cells' own entries of the coupling, with the coupling
        applied = (get_matrix() - border.diagonal) @ solution + border.u @ (
            border.rate_derivatives * (border.v.T @ solution)
        )
    else:
        applied = get_matrix() @ solution

    residual = np.linalg.norm(applied - rhs)
    iterations = 0 if compiled is None else compiled.iterations
    finished = 0
    if profile is not None:
        finished = clock.perf_counter_ns()
        profile[LINEAR_SOLVE] += finished - prepared
        profile[LINEAR_ITERATIONS] += iterations
    return LinearSolveResult(
        residual_norm=residual / norm if norm > 0.0 else 0.0,  # type: ignore[arg-type]
        iterations=iterations,
        finished=finished,
    )
