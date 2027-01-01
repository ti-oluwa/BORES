"""
The constrained pressure residual preconditioner: the pressure weights of each cell, the pressure
matrix they make, and the two-stage application of a multigrid solve of the pressure equations
followed by an ILU(0) sweep on what that leaves.

References:
    Wallis, J. R. (1983). Incomplete Gaussian elimination as a preconditioning for generalized
        conjugate gradient acceleration. SPE 12265, SPE Reservoir Simulation Symposium.
    Wallis, J. R., Kendall, R. P. and Little, T. E. (1985). Constrained residual acceleration of
        conjugate residual methods. SPE 13536, SPE Reservoir Simulation Symposium.

The first stage solves the pressure equation of weighted equations, the second stage an ILU(0) (or
Jacobi) sweep on what remains, as in constrained pressure residual preconditioning. The pressure
weights are the pressure row of the inverse of the cell's diagonal block, scaled by its largest
entry; Wallis's own choice and other weightings differ, and no paper is cited for this one (to
verify).
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear.dense import compute_residual, invert_block
from bores.solvers.linear.preconditioners.amg import apply_vcycle
from bores.solvers.linear.preconditioners.data import (
    DILU_SECOND_STAGE,
    ILU0_SECOND_STAGE,
    JACOBI_SECOND_STAGE,
    PreconditionerData,
)
from bores.solvers.linear.preconditioners.dilu import apply_dilu
from bores.solvers.linear.preconditioners.ilu import apply_ilu0
from bores.solvers.linear.preconditioners.jacobi import multiply_by_inverse_diagonals
from bores.solvers.linear.preconditioners.sparse_lu import solve_factors
from bores.solvers.linear.workspace import MatrixData
from bores.types import Integer

__all__ = ["apply_cpr", "build_pressure_system"]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def build_pressure_range(
    block: tuple,
    indptr: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    weights: npt.NDArray,
    column: npt.NDArray,
    pressure: npt.NDArray,
    start: Integer,
    stop: Integer,
    unknown: Integer,
    pivots: npt.NDArray,
    refresh: bool,
) -> Integer:
    """
    Builds the pressure system of the rows `start` to `stop` in one pass over their blocks: the
    pressure weights of each row (the pressure row of the inverse of its diagonal block, divided by
    its largest entry, one for each equation where the block cannot be inverted), the pressure
    column of each block, packed, and the entry of the pressure matrix each block makes.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks, written.
    :param weights: Shape `(n_rows, b)`, the pressure weights, written.
    :param column: Shape `(n_blocks, b)`, the pressure column of each block, written.
    :param pressure: Shape `(n_blocks, 1, 1)`, the pressure matrix, written.
    :param start: The first row.
    :param stop: One past the last row.
    :param unknown: The position of the pressure among a cell's unknowns.
    :param pivots: Shape `(b,)`, work space.
    :param refresh: Whether the weights and the pressure matrix are made. `False` writes the
        pressure column alone, for a pressure solve that is kept from an earlier system.
    :returns: The first row whose weights could not be found, `-1` if none.
    """
    size = len(block)
    first = -1
    for row in range(start, stop):
        if refresh:
            failed = invert_block(
                block=block,
                source=values,
                source_index=diagonal_slots[row],
                out=inverses,
                out_index=row,
                pivots=pivots,
            )

            largest = 0.0
            for a in range(size):
                largest = max(largest, abs(inverses[row, unknown, a]))

            if failed != 0 or largest == 0.0 or not np.isfinite(largest):
                for a in range(size):
                    weights[row, a] = 1.0

                if first < 0:
                    first = row
            else:
                for a in range(size):
                    weights[row, a] = inverses[row, unknown, a] / largest

        for entry in range(indptr[row], indptr[row + 1]):
            for a in range(size):
                column[entry, a] = values[entry, a, unknown]

            if refresh:
                total = 0.0
                for a in range(size):
                    total += weights[row, a] * column[entry, a]
                pressure[entry, 0, 0] = total
    return first


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def build_pressure_system(
    block: tuple,
    indptr: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    weights: npt.NDArray,
    column: npt.NDArray,
    pressure: npt.NDArray,
    ranges: npt.NDArray,
    failures: npt.NDArray,
    unknown: Integer,
    pivots: npt.NDArray,
    refresh: bool,
) -> None:
    """
    Builds the pressure weights, the packed pressure column and the pressure matrix
    `P_ij = w_i A_ij[:, pressure]`, which has the pattern of the blocks, of every row, as
    `build_pressure_range` does.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks, written.
    :param weights: Shape `(n_rows, b)`, written.
    :param column: Shape `(n_blocks, b)`, written.
    :param pressure: Shape `(n_blocks, 1, 1)`, written.
    :param ranges: The row ranges.
    :param failures: Shape `(n_ranges,)`, the first row of each range whose weights could not be
        found, written.
    :param unknown: The position of the pressure among a cell's unknowns.
    :param pivots: Shape `(n_ranges, b)`, work space.
    :param refresh: Whether the weights and the pressure matrix are made, or the column alone.
    """
    if ranges.shape[0] == 2:
        failures[0] = build_pressure_range(
            block=block,
            indptr=indptr,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            weights=weights,
            column=column,
            pressure=pressure,
            start=ranges[0],
            stop=ranges[1],
            unknown=unknown,
            pivots=pivots[0],
            refresh=refresh,
        )
        return

    for q in numba.prange(ranges.shape[0] - 1):
        failures[q] = build_pressure_range(
            block=block,
            indptr=indptr,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            weights=weights,
            column=column,
            pressure=pressure,
            start=ranges[q],
            stop=ranges[q + 1],
            unknown=unknown,
            pivots=pivots[q],
            refresh=refresh,
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def subtract_pressure_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    column: npt.NDArray,
    rhs: npt.NDArray,
    pressure: npt.NDArray,
    out: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> None:
    """
    Writes `rhs - A[:, pressure] x_p` for the rows `start` to `stop`, from the packed pressure
    column of the blocks.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param column: Shape `(n_blocks, b)`, the pressure column of each block.
    :param rhs: The vector.
    :param pressure: The pressure correction, one value for each row.
    :param out: The result, written.
    :param start: The first row.
    :param stop: One past the last row.
    """
    size = len(block)
    if size == 3:
        for row in range(start, stop):
            base = 3 * row
            first = rhs[base]
            second = rhs[base + 1]
            third = rhs[base + 2]
            for entry in range(indptr[row], indptr[row + 1]):
                value = pressure[indices[entry]]
                first -= column[entry, 0] * value
                second -= column[entry, 1] * value
                third -= column[entry, 2] * value
            out[base] = first
            out[base + 1] = second
            out[base + 2] = third
        return

    for row in range(start, stop):
        base = row * size
        for a in range(size):
            out[base + a] = rhs[base + a]

        for entry in range(indptr[row], indptr[row + 1]):
            value = pressure[indices[entry]]
            for a in range(size):
                out[base + a] -= column[entry, a] * value


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def subtract_pressure_product(
    block: tuple,
    matrix: MatrixData,
    column: npt.NDArray,
    rhs: npt.NDArray,
    pressure: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Writes `rhs - A[:, pressure] x_p` into `out`.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param column: Shape `(n_blocks, b)`, the pressure column of each block.
    :param rhs: The vector.
    :param pressure: The pressure correction, one value for each row.
    :param out: The result, written.
    """
    if matrix.ranges.shape[0] == 2:
        subtract_pressure_range(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            column=column,
            rhs=rhs,
            pressure=pressure,
            out=out,
            start=matrix.ranges[0],
            stop=matrix.ranges[1],
        )
        return

    for q in numba.prange(matrix.ranges.shape[0] - 1):
        subtract_pressure_range(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            column=column,
            rhs=rhs,
            pressure=pressure,
            out=out,
            start=matrix.ranges[q],
            stop=matrix.ranges[q + 1],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_second_stage(
    block: tuple, matrix: MatrixData, data: PreconditionerData, rhs: npt.NDArray, out: npt.NDArray
) -> None:
    """
    Writes the second stage applied to `rhs` into `out`: the block ILU(0) or DILU sweep, the
    block diagonal, or nothing (zero).

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    """
    if data.parameters.second_stage == ILU0_SECOND_STAGE:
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
    elif data.parameters.second_stage == DILU_SECOND_STAGE:
        apply_dilu(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            values=matrix.values,
            inverses=data.ilu_inverses,
            rhs=rhs,
            out=out,
            scratch=data.scratch,
            domains=data.domains,
        )
    elif data.parameters.second_stage == JACOBI_SECOND_STAGE:
        multiply_by_inverse_diagonals(
            block=block,
            inverses=data.inverses,
            rhs=rhs,
            out=out,
            ranges=matrix.ranges,
        )
    else:
        for k in range(out.shape[0]):
            out[k] = 0.0


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_cpr(
    block: tuple, matrix: MatrixData, data: PreconditionerData, rhs: npt.NDArray, out: npt.NDArray
) -> None:
    """
    Writes `x_p + M^-1 (b - A[:, pressure] x_p)` into `out`, where `x_p` is the multigrid solution
    of the pressure equations `W b` and `M` the second stage. With `pre_sweep` the second stage
    also precedes the pressure solve: `z = M^-1 b`, then the same for `b - A z`, and `z` added.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    """
    size = len(block)
    n = matrix.indptr.shape[0] - 1
    amg = data.amg
    residual = data.work[0]
    first = data.work[1]
    source = rhs
    if data.parameters.pre_sweep:
        source = data.work[2]
        apply_second_stage(block=block, matrix=matrix, data=data, rhs=rhs, out=first)
        compute_residual(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            values=matrix.values,
            rhs=rhs,
            x=first,
            out=source,
            ranges=matrix.ranges,
        )

    for row in range(n):
        total = 0.0
        for a in range(size):
            total += data.weights[row, a] * source[row * size + a]
        amg.rhs[row] = total

    if data.pressure_factors.order.shape[0]:
        solve_factors(factors=data.pressure_factors, rhs=amg.rhs, out=amg.solution)
    else:
        apply_vcycle(block=(0.0,), data=amg)

    unknown = data.parameters.pressure_index
    subtract_pressure_product(
        block=block,
        matrix=matrix,
        column=data.pressure_column,
        rhs=source,
        pressure=amg.solution,
        out=residual,
    )
    apply_second_stage(
        block=block,
        matrix=matrix,
        data=data,
        rhs=residual,
        out=out,
    )
    for row in range(n):
        out[row * size + unknown] += amg.solution[row]

    if data.parameters.pre_sweep:
        for k in range(out.shape[0]):
            out[k] += first[k]
