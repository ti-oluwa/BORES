"""
The preconditioners of the compiled solves: how each is set up from the blocks of a matrix and how it
is applied to a vector.

A preconditioner is one of `KINDS`. The arrays it holds are in `PreconditionerData`, made in the
`LinearWorkspace` once and refilled on every setup, so a setup allocates nothing once the pattern is
settled. The kernels read the data and its integer kind, so one compiled solver serves every
preconditioner.
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear import status
from bores.solvers.linear.border import Border, correct_preconditioned
from bores.solvers.linear.dense import get_block_tag
from bores.solvers.linear.preconditioners.amg import (
    AMG_SMOOTHERS,
    AmgData,
    apply_vcycle,
    build_amg_data,
    build_levels,
    refresh_hierarchy,
)
from bores.solvers.linear.preconditioners.cpr import (
    apply_cpr,
    compute_weights,
    write_pressure_matrix,
)
from bores.solvers.linear.preconditioners.data import (
    KIND_AMG,
    KIND_BLOCK_ILU0,
    KIND_BLOCK_JACOBI,
    KIND_CPR,
    KINDS,
    PreconditionerData,
    SetupResult,
)
from bores.solvers.linear.preconditioners.ilu import (
    apply_ilu0,
    build_single_domain,
    factorize_ilu0,
)
from bores.solvers.linear.preconditioners.jacobi import (
    invert_diagonals,
    multiply_by_inverse_diagonals,
)
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from bores.types import Integer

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
    smoother: Integer,
    rebuild: bool,
    threshold: float,
    maximum_coarse_rows: Integer,
) -> AmgData:
    """
    The multigrid hierarchy a preconditioner of this name keeps in the workspace, made when there is
    none or when asked.

    :param workspace: The workspace of the matrix's pattern.
    :param name: The key the hierarchy is kept under.
    :param strengths: The coupling of each entry, which decides the aggregates.
    :param size: The block size of the hierarchy's values.
    :param matrix: The matrix.
    :param smoother: The smoother kind.
    :param rebuild: Whether to make the aggregates again.
    :param threshold: The fraction of the strongest coupling a partner must reach.
    :param maximum_coarse_rows: The rows at or below which a level is the coarsest.
    :returns: The hierarchy, its values not refreshed.
    """
    kept = workspace.hierarchies.get(name)
    if kept is not None and not rebuild and kept.smoother == smoother:
        return kept

    levels = build_levels(
        indptr=matrix.indptr,
        indices=matrix.indices,
        strengths=strengths,
        threshold=threshold,
        maximum_coarse_rows=maximum_coarse_rows,
    )
    made = build_amg_data(levels=levels, size=size, smoother=smoother)
    workspace.hierarchies[name] = made
    return made


def setup_preconditioner(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    name: str,
    domains: npt.NDArray | None = None,
    smoother: str = "gauss_seidel",
    rebuild_aggregates: bool = False,
    strength_threshold: float = 0.25,
    maximum_coarse_rows: Integer = 100,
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
    :param smoother: The smoother of the multigrid hierarchy, a key of `AMG_SMOOTHERS`.
    :param rebuild_aggregates: Whether to make the multigrid aggregates again, which are otherwise
        kept for as long as the pattern is.
    :param strength_threshold: The fraction of a row's strongest coupling a partner must reach to
        be paired with it.
    :param maximum_coarse_rows: The rows at or below which a multigrid level is the coarsest.
    :returns: The data to apply, and how the setup ended.
    """
    n_rows = workspace.n_rows
    size = workspace.size
    kind = KINDS[name]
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
        work=workspace.get_array(name="empty_work", shape=(0,)),
        amg=workspace.empty_amg,
    )

    if kind == KIND_BLOCK_JACOBI:
        invert_diagonals(
            block=workspace.block,
            values=matrix.values,
            diagonal_slots=matrix.diagonal_slots,
            inverses=inverses,
            ranges=matrix.ranges,
            failures=workspace.failures,
        )
        row = get_first_failure(workspace.failures)
    else:
        if kind in (KIND_BLOCK_ILU0, KIND_CPR):
            failures = workspace.get_array(
                name="ilu_failures", shape=(domain_count,), dtype=np.int32
            )
            data = data._replace(
                factors=workspace.get_array(name="ilu_factors", shape=matrix.values.shape),
                ilu_inverses=workspace.get_array(name="ilu_inverses", shape=shape),  # type: ignore[arg-type]
                markers=workspace.get_array(name="ilu_markers", shape=(n_rows,), dtype=np.int32),  # type: ignore[arg-type]
            )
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

        if kind in (KIND_CPR, KIND_AMG):
            weights = workspace.get_array(name="pressure_weights", shape=(n_rows, size))  # type: ignore[arg-type]
            compute_weights(
                block=workspace.block,
                values=matrix.values,
                diagonal_slots=matrix.diagonal_slots,
                inverses=inverses,
                weights=weights,
                ranges=matrix.ranges,
                failures=workspace.failures,
            )
            weight_row = get_first_failure(workspace.failures)
            if weight_row >= 0:
                notices |= status.NOTICE_PRESSURE_WEIGHT_REPLACED
            pressure = workspace.get_array(
                name="pressure_values", shape=(matrix.values.shape[0], 1, 1)
            )
            write_pressure_matrix(
                block=workspace.block,
                indptr=matrix.indptr,
                values=matrix.values,
                weights=weights,
                out=pressure,
                ranges=matrix.ranges,
            )
            hierarchy_size = 1 if kind == KIND_CPR else size
            hierarchy = get_hierarchy(
                workspace=workspace,
                name=name,
                strengths=pressure[:, 0, 0],
                size=hierarchy_size,
                matrix=matrix,
                smoother=AMG_SMOOTHERS[smoother],
                rebuild=rebuild_aggregates,
                threshold=strength_threshold,
                maximum_coarse_rows=maximum_coarse_rows,
            )
            entries = int(matrix.values.shape[0])
            hierarchy.values[:entries] = pressure if kind == KIND_CPR else matrix.values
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
            )
            if coarse_failed:
                code = status.SINGULAR_COARSE_SYSTEM
            elif hierarchy_failure >= 0:
                code = (
                    status.INVALID_PRESSURE_DIAGONAL if kind == KIND_CPR else status.SINGULAR_BLOCK
                )
                row = hierarchy_failure
            if hierarchy.coarse_inverse.shape[0] == 0:
                notices |= status.NOTICE_COARSE_NOT_FACTORED
            data = data._replace(
                weights=weights,
                work=workspace.get_array(name="cpr_work", shape=(workspace.n_unknowns,)),  # type: ignore[arg-type]
                amg=hierarchy,
            )

    if row >= 0 and code == status.CONVERGED:
        notices |= status.NOTICE_SINGULAR_BLOCK_REPLACED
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
    if data.kind == KIND_BLOCK_JACOBI:
        multiply_by_inverse_diagonals(
            block=block, inverses=data.inverses, rhs=rhs, out=out, ranges=matrix.ranges
        )
    elif data.kind == KIND_BLOCK_ILU0:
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
        )
    elif data.kind == KIND_CPR:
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
