"""
The preconditioners of the compiled solves: how each is set up from the blocks of a matrix and how it
is applied to a vector.

A preconditioner is one of `KINDS`. The arrays it holds are in `PreconditionerData`, made in the
`LinearWorkspace` once and refilled on every setup, so a setup allocates nothing once the pattern is
settled. The kernels read the data and its integer kind, so one compiled solver serves every
preconditioner.

References:
    Meijerink, J. A. and van der Vorst, H. A. (1977). An iterative solution method for linear
        systems of which the coefficient matrix is a symmetric M-matrix. Mathematics of Computation
        31(137), 148-162.
    Wallis, J. R. (1983). Incomplete Gaussian elimination as a preconditioning for generalized
        conjugate gradient acceleration. SPE 12265, SPE Reservoir Simulation Symposium.
    Wallis, J. R., Kendall, R. P. and Little, T. E. (1985). Constrained residual acceleration of
        conjugate residual methods. SPE 13536, SPE Reservoir Simulation Symposium.
    Notay, Y. (2010). An aggregation-based algebraic multigrid method. Electronic Transactions on
        Numerical Analysis 37, 123-146 (to verify that this is the pairing variant used).
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear import status
from bores.solvers.linear.border import Border, correct_preconditioned
from bores.solvers.linear.dense import get_block_tag
from bores.solvers.linear.preconditioners.amg import (
    AmgData,
    AmgParameters,
    apply_vcycle,
    build_amg_data,
    build_levels,
    refresh_hierarchy,
)
from bores.solvers.linear.preconditioners.cpr import (
    apply_cpr,
    build_pressure_system,
)
from bores.solvers.linear.preconditioners.data import (
    AMG_KIND,
    BLOCK_ILU0_KIND,
    BLOCK_JACOBI_KIND,
    CPR_KIND,
    DEFAULT_PARAMETERS,
    DILU_SECOND_STAGE,
    DIRECT_PRESSURE_MAXIMUM_ROWS,
    ILU0_SECOND_STAGE,
    KINDS,
    LARGE_CHUNK_MINIMUM_ROWS,
    LARGE_CHUNK_ROWS,
    MAXIMUM_SWEEP_THREADS,
    SMALL_CHUNK_ROWS,
    PreconditionerData,
    PreconditionerParameters,
    SetupResult,
)
from bores.solvers.linear.preconditioners.dilu import factorize_dilu
from bores.solvers.linear.preconditioners.ilu import (
    apply_ilu0,
    build_single_domain,
    factorize_ilu0,
    factorize_ilu0_scheduled,
)
from bores.solvers.linear.preconditioners.jacobi import (
    invert_diagonals,
    multiply_by_inverse_diagonals,
)
from bores.solvers.linear.preconditioners.schedule import (
    EMPTY_SCHEDULE,
    SweepSchedule,
    build_sweep_schedule,
)
from bores.solvers.linear.preconditioners.sparse_lu import (
    EMPTY_FACTORS,
    SparseFactors,
    analyze_pattern,
    factorize,
)
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from bores.types import Boolean, Integer

__all__ = [
    "apply_preconditioner",
    "apply_preconditioner_to",
    "setup_preconditioner",
]


def get_first_failure(failures: npt.NDArray) -> Integer:
    """
    The lowest row that failed in any range or domain.

    :param failures: The first failing row of each, `-1` for none.
    :returns: The row, `-1` if none failed.
    """
    failed = failures[failures >= 0]
    return int(failed.min()) if failed.shape[0] else -1


def get_hierarchy(
    *,
    workspace: LinearWorkspace,
    name: str,
    strengths: npt.NDArray,
    size: Integer,
    matrix: MatrixData,
    parameters: AmgParameters,
) -> AmgData:
    """
    The multigrid hierarchy a preconditioner of this name keeps in the workspace, made when there is
    none or when it was made with other tunables. Its aggregates are made once, from the
    strengths of that first call, and kept for as long as the pattern is.

    :param workspace: The workspace of the matrix's pattern.
    :param name: The key the hierarchy is kept under.
    :param strengths: The coupling of each entry, which decides the aggregates of a hierarchy
        that is made now.
    :param size: The block size of the hierarchy's values.
    :param matrix: The matrix.
    :param parameters: The tunables. A kept hierarchy made with others is made again.
    :returns: The hierarchy, its values not refreshed.
    """
    kept = workspace.hierarchies.get(name)
    if kept is not None and kept.parameters == parameters:
        return kept

    levels = build_levels(
        indptr=matrix.indptr,
        indices=matrix.indices,
        strengths=strengths,
        parameters=parameters,
    )
    made = build_amg_data(levels=levels, size=size, parameters=parameters)
    workspace.hierarchies[name] = made
    return made


def get_factors(
    *, workspace: LinearWorkspace, matrix: MatrixData, maximum_operations: Integer
) -> SparseFactors:
    """
    The factors of the pressure matrix that a workspace keeps, whose pattern is analyzed on the
    first call.

    :param workspace: The workspace of the matrix's pattern.
    :param matrix: The matrix.
    :param maximum_operations: See `PreconditionerParameters.direct_pressure_operations`.
    :returns: The factors, empty where the pressure matrix is not factorized.
    """
    if maximum_operations <= 0 or workspace.n_rows > DIRECT_PRESSURE_MAXIMUM_ROWS:
        return EMPTY_FACTORS

    kept = workspace.factors.get(maximum_operations)
    if kept is None:
        kept = analyze_pattern(
            indptr=matrix.indptr,
            indices=matrix.indices,
            maximum_operations=maximum_operations,
        )
        workspace.factors[maximum_operations] = kept
    return kept


def get_schedule(
    *, workspace: LinearWorkspace, matrix: MatrixData, minimum_rows: Integer
) -> SweepSchedule:
    """
    The chunks the ILU(0) sweeps of a workspace's pattern run by, made on the first call, for the
    threads numba has now.

    :param workspace: The workspace of the matrix's pattern.
    :param matrix: The matrix.
    :param minimum_rows: See `PreconditionerParameters.parallel_sweep_rows`.
    :returns: The schedule, empty where the sweeps run on one thread.
    """
    threads = min(numba.get_num_threads(), MAXIMUM_SWEEP_THREADS)
    if minimum_rows <= 0 or workspace.n_rows < minimum_rows or threads < 2:
        return EMPTY_SCHEDULE

    if workspace.sweep_schedule is None:
        workspace.sweep_schedule = build_sweep_schedule(
            indptr=matrix.indptr,
            indices=matrix.indices,
            size=workspace.size,
            chunk_rows=SMALL_CHUNK_ROWS
            if workspace.n_rows < LARGE_CHUNK_MINIMUM_ROWS
            else LARGE_CHUNK_ROWS,
            threads=threads,
        )
    return workspace.sweep_schedule._replace(threads=threads)


def setup_preconditioner(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    name: str,
    domains: npt.NDArray | None = None,
    parameters: PreconditionerParameters = DEFAULT_PARAMETERS,
    strengths: npt.NDArray | None = None,
    keep_pressure: Boolean = False,
) -> SetupResult:
    """
    Sets up a preconditioner for the blocks of a matrix.

    A diagonal block that cannot be inverted is replaced by the identity in the preconditioner and
    reported in the notices: the setup does not fail for it. A multigrid hierarchy that cannot be
    refreshed fails the setup.

    :param workspace: The workspace of the matrix's pattern, which holds the arrays.
    :param matrix: The matrix.
    :param name: The preconditioner, a key of `KINDS`.
    :param domains: Where the ILU(0) domains start, one domain for none.
    :param parameters: The tunables of the preconditioner.
    :param strengths: Shape `(n_blocks,)`, the coupling of each entry of the pattern, negative for
        a coupling that attracts, which decides the aggregates of a multigrid hierarchy. The
        aggregates are made once and kept for as long as the pattern is, so a result does not
        depend on the solves before it when these do not. `None` takes them from the pressure
        matrix of the first setup.
    :param keep_pressure: For `"cpr"`, whether the pressure weights and the multigrid hierarchy
        of the last setup of this pattern are kept, and only the second stage and the pressure
        column are made from `matrix`. Ignored by the others.
    :returns: The data to apply, and how the setup ended.
    """
    n_rows = workspace.n_rows
    size = workspace.size
    kind = KINDS[name]
    pivots = workspace.get_array(name="pivots", shape=(workspace.ranges.shape[0] - 1, size))  # type: ignore[arg-type]
    use_ilu = kind == BLOCK_ILU0_KIND or (
        kind == CPR_KIND and parameters.second_stage == ILU0_SECOND_STAGE
    )
    shape = (n_rows, size, size)
    inverses = workspace.get_array(name="diagonal_inverses", shape=shape)  # type: ignore[arg-type]
    empty_blocks = workspace.get_array(name="empty_blocks", shape=(0, size, size))  # type: ignore[arg-type]
    notices = 0
    code = status.CONVERGED
    row = -1

    if domains is None:
        domains = build_single_domain(n_rows=n_rows)

    domain_count = int(domains.shape[0]) - 1
    data = PreconditionerData(
        kind=kind,
        inverses=inverses,
        factors=empty_blocks,
        ilu_inverses=empty_blocks,
        domains=domains,
        markers=workspace.get_array(name="empty_markers", shape=(0,), dtype=np.int32),
        scratch=workspace.get_array(name="ilu_scratch", shape=(domain_count, size)),  # type: ignore[arg-type]
        weights=workspace.get_array(name="empty_weights", shape=(0, size)),  # type: ignore[arg-type]
        work=workspace.get_array(name="empty_work", shape=(0, 0)),
        pressure_column=workspace.get_array(name="empty_column", shape=(0, size)),  # type: ignore[arg-type]
        amg=workspace.empty_amg,
        pressure_factors=EMPTY_FACTORS,
        schedule=EMPTY_SCHEDULE,
        parameters=parameters,
    )

    if kind == BLOCK_JACOBI_KIND:
        invert_diagonals(
            block=workspace.block,
            values=matrix.values,
            diagonal_slots=matrix.diagonal_slots,
            inverses=inverses,
            ranges=matrix.ranges,
            failures=workspace.failures,
            pivots=pivots,
        )
        row = get_first_failure(workspace.failures)
    else:
        if use_ilu:
            failures = workspace.get_array(
                name="ilu_failures", shape=(domain_count,), dtype=np.int32
            )
            data = data._replace(
                factors=workspace.get_array(name="ilu_factors", shape=matrix.values.shape),
                ilu_inverses=workspace.get_array(name="ilu_inverses", shape=shape),  # type: ignore[arg-type]
                markers=workspace.get_array(name="ilu_markers", shape=(n_rows,), dtype=np.int32),  # type: ignore[arg-type]
            )
            schedule = get_schedule(
                workspace=workspace,
                matrix=matrix,
                minimum_rows=parameters.parallel_sweep_rows,
            )
            if domain_count == 1 and schedule.threads > 1:
                data = data._replace(schedule=schedule)
                failures[0] = factorize_ilu0_scheduled(
                    block=workspace.block,
                    indptr=matrix.indptr,
                    indices=matrix.indices,
                    values=matrix.values,
                    diagonal_slots=matrix.diagonal_slots,
                    factors=data.factors,
                    inverses=data.ilu_inverses,
                    schedule=schedule,
                )
            else:
                factorize_ilu0(
                    block=workspace.block,
                    indptr=matrix.indptr,
                    indices=matrix.indices,
                    values=matrix.values,
                    diagonal_slots=matrix.diagonal_slots,
                    factors=data.factors,
                    inverses=data.ilu_inverses,
                    markers=data.markers,
                    scratch=data.scratch,
                    domains=domains,
                    failures=failures,
                )
            row = get_first_failure(failures)

        if kind == CPR_KIND and parameters.second_stage == DILU_SECOND_STAGE:
            failures = workspace.get_array(
                name="ilu_failures", shape=(domain_count,), dtype=np.int32
            )
            data = data._replace(
                ilu_inverses=workspace.get_array(name="ilu_inverses", shape=shape)  # type: ignore[arg-type]
            )
            factorize_dilu(
                block=workspace.block,
                indptr=matrix.indptr,
                indices=matrix.indices,
                values=matrix.values,
                diagonal_slots=matrix.diagonal_slots,
                inverses=data.ilu_inverses,
                pivot_blocks=workspace.get_array(
                    name="dilu_blocks",
                    shape=(domain_count, 2, size, size),  # type: ignore[arg-type]
                ),
                scratch=data.scratch,
                domains=domains,
                failures=failures,
            )
            row = get_first_failure(failures)

        if kind in (CPR_KIND, AMG_KIND):
            weights = workspace.get_array(name="pressure_weights", shape=(n_rows, size))  # type: ignore[arg-type]
            column = workspace.get_array(
                name="pressure_column",
                shape=(matrix.values.shape[0], size),  # type: ignore[arg-type]
            )
            pressure = workspace.get_array(
                name="pressure_values", shape=(matrix.values.shape[0], 1, 1)
            )
            refresh = not (keep_pressure and kind == CPR_KIND and name in workspace.hierarchies)
            build_pressure_system(
                block=workspace.block,
                indptr=matrix.indptr,
                values=matrix.values,
                diagonal_slots=matrix.diagonal_slots,
                inverses=inverses,
                weights=weights,
                column=column,
                pressure=pressure,
                ranges=matrix.ranges,
                failures=workspace.failures,
                unknown=parameters.pressure_index,
                pivots=pivots,
                refresh=refresh,
            )
            if refresh:
                if get_first_failure(workspace.failures) >= 0:
                    notices |= status.PRESSURE_WEIGHT_NOTICE

                hierarchy_size = 1 if kind == CPR_KIND else size
                hierarchy = get_hierarchy(
                    workspace=workspace,
                    name=name,
                    strengths=pressure[:, 0, 0] if strengths is None else strengths,
                    size=hierarchy_size,
                    matrix=matrix,
                    parameters=parameters.amg,
                )
                entries = int(matrix.values.shape[0])
                factors = EMPTY_FACTORS
                if kind == CPR_KIND:
                    factors = get_factors(
                        workspace=workspace,
                        matrix=matrix,
                        maximum_operations=parameters.direct_pressure_operations,
                    )
                    if factors.order.shape[0] and not factorize(
                        factors=factors, values=pressure.reshape(-1)
                    ):
                        factors = EMPTY_FACTORS
                    workspace.exact_limit = (
                        parameters.direct_pressure_operations if factors.order.shape[0] else 0
                    )

                # A pressure matrix that is factorized needs no values in the multigrid
                if factors.order.shape[0]:
                    hierarchy_failure, coarse_failed = -1, False
                else:
                    hierarchy.values[:entries] = pressure if kind == CPR_KIND else matrix.values
                    hierarchy_failure, coarse_failed = refresh_hierarchy(
                        block=get_block_tag(size=hierarchy_size),
                        data=hierarchy,
                        work=workspace.get_array(
                            name=f"{name}_coarse_work",
                            shape=(
                                hierarchy.coarse_inverse.shape[0],
                                2 * hierarchy.coarse_inverse.shape[0],
                            ),
                        ),
                        pivots=pivots[0],
                    )

                if coarse_failed:
                    code = status.SINGULAR_COARSE_SYSTEM
                elif hierarchy_failure >= 0:
                    code = (
                        status.INVALID_PRESSURE_DIAGONAL
                        if kind == CPR_KIND
                        else status.SINGULAR_BLOCK
                    )
                    row = hierarchy_failure
            else:
                hierarchy = workspace.hierarchies[name]
                factors = EMPTY_FACTORS
                if workspace.exact_limit:
                    factors = workspace.factors[workspace.exact_limit]

            if not factors.order.shape[0] and hierarchy.coarse_inverse.shape[0] == 0:
                notices |= status.COARSE_NOT_FACTORED_NOTICE

            data = data._replace(
                weights=weights,
                work=workspace.get_array(name="cpr_work", shape=(3, workspace.n_unknowns)),  # type: ignore[arg-type]
                pressure_column=column,
                amg=hierarchy,
                pressure_factors=factors,
            )

    if row >= 0 and code == status.CONVERGED:
        notices |= status.SINGULAR_BLOCK_NOTICE
    return SetupResult(data=data, code=code, row=row, notices=notices)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_preconditioner(
    block: tuple,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Writes `M^-1 rhs` into `out`, with the Woodbury correction of the low-rank term.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    """
    matrix.counts[1] += 1
    if data.kind == BLOCK_JACOBI_KIND:
        multiply_by_inverse_diagonals(
            block=block,
            inverses=data.inverses,
            rhs=rhs,
            out=out,
            ranges=matrix.ranges,
        )
    elif data.kind == BLOCK_ILU0_KIND:
        apply_ilu0(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            factors=data.factors,
            inverses=data.ilu_inverses,
            rhs=rhs,
            out=out,
            scratch=data.scratch,
            domains=data.domains,
            schedule=data.schedule,
        )
    elif data.kind == CPR_KIND:
        apply_cpr(block=block, matrix=matrix, data=data, rhs=rhs, out=out)
    else:
        for k in range(rhs.shape[0]):
            data.amg.rhs[k] = rhs[k]

        apply_vcycle(block=block, data=data.amg)
        for k in range(rhs.shape[0]):
            out[k] = data.amg.solution[k]
    correct_preconditioned(border=border, out=out)


def apply_preconditioner_to(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray[np.float64],
    out: npt.NDArray[np.float64],
) -> None:
    """
    Applies a preconditioner from Python.

    :param workspace: The workspace of the matrix's pattern.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The vector.
    :param out: The result, written.
    """
    apply_preconditioner(
        block=workspace.block,
        matrix=matrix,
        data=data,
        border=border,
        rhs=rhs,
        out=out,
    )
