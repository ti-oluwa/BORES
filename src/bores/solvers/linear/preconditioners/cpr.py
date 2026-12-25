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

from bores.solvers.linear.dense import invert_block
from bores.solvers.linear.preconditioners.amg import apply_vcycle
from bores.solvers.linear.preconditioners.data import (
    ILU0_SECOND_STAGE,
    JACOBI_SECOND_STAGE,
    PreconditionerData,
)
from bores.solvers.linear.preconditioners.ilu import apply_ilu0
from bores.solvers.linear.preconditioners.jacobi import multiply_by_inverse_diagonals
from bores.solvers.linear.workspace import MatrixData
from bores.types import Integer

__all__ = [
    "apply_cpr",
    "compute_weights",
    "write_pressure_matrix",
]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_weights_range(
    block: tuple,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    weights: npt.NDArray,
    start: Integer,
    stop: Integer,
    unknown: Integer,
    pivots: npt.NDArray,
) -> Integer:
    """
    Finds the pressure weights of the rows `start` to `stop`: the pressure row of the inverse of the
    cell's diagonal block, divided by its largest entry. A block that cannot be inverted gives
    weight one to each equation.

    :param block: The block size tag.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks, written.
    :param weights: Shape `(n_rows, b)`, written.
    :param start: The first row.
    :param stop: One past the last row.
    :param unknown: The position of the pressure among a cell's unknowns.
    :param pivots: Shape `(b,)`, work space.
    :returns: The first row whose weights could not be found, `-1` if none.
    """
    size = len(block)
    first = -1
    for row in range(start, stop):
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
    return first


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def compute_weights(
    block: tuple,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    inverses: npt.NDArray,
    weights: npt.NDArray,
    ranges: npt.NDArray,
    failures: npt.NDArray,
    unknown: Integer,
    pivots: npt.NDArray,
) -> None:
    """
    Finds the pressure weights of every row.

    :param block: The block size tag.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param diagonal_slots: The position of each row's diagonal block.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks, written.
    :param weights: Shape `(n_rows, b)`, written.
    :param ranges: The row ranges.
    :param failures: Shape `(n_ranges,)`, the first row of each range whose weights could not be
        found, written.
    :param unknown: The position of the pressure among a cell's unknowns.
    :param pivots: Shape `(n_ranges, b)`, work space.
    """
    if ranges.shape[0] == 2:
        failures[0] = compute_weights_range(
            block=block,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            weights=weights,
            start=ranges[0],
            stop=ranges[1],
            unknown=unknown,
            pivots=pivots[0],
        )
        return

    for q in numba.prange(ranges.shape[0] - 1):
        failures[q] = compute_weights_range(
            block=block,
            values=values,
            diagonal_slots=diagonal_slots,
            inverses=inverses,
            weights=weights,
            start=ranges[q],
            stop=ranges[q + 1],
            unknown=unknown,
            pivots=pivots[q],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def write_pressure_range(
    block: tuple,
    indptr: npt.NDArray,
    values: npt.NDArray,
    weights: npt.NDArray,
    out: npt.NDArray,
    start: Integer,
    stop: Integer,
    unknown: Integer,
) -> None:
    """
    Writes the entries of the pressure matrix of the rows `start` to `stop`: each block's pressure
    column, weighted by its row's weights.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param weights: Shape `(n_rows, b)`, the pressure weights.
    :param out: Shape `(n_blocks, 1, 1)`, written.
    :param start: The first row.
    :param stop: One past the last row.
    :param unknown: The position of the pressure among a cell's unknowns.
    """
    size = len(block)
    for row in range(start, stop):
        for entry in range(indptr[row], indptr[row + 1]):
            total = 0.0
            for a in range(size):
                total += weights[row, a] * values[entry, a, unknown]
            out[entry, 0, 0] = total


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def write_pressure_matrix(
    block: tuple,
    indptr: npt.NDArray,
    values: npt.NDArray,
    weights: npt.NDArray,
    out: npt.NDArray,
    ranges: npt.NDArray,
    unknown: Integer,
) -> None:
    """
    Writes the pressure matrix `P_ij = w_i A_ij[:, pressure]`, which has the pattern of the blocks.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param weights: Shape `(n_rows, b)`, the pressure weights.
    :param out: Shape `(n_blocks, 1, 1)`, written.
    :param ranges: The row ranges.
    :param unknown: The position of the pressure among a cell's unknowns.
    """
    if ranges.shape[0] == 2:
        write_pressure_range(
            block=block,
            indptr=indptr,
            values=values,
            weights=weights,
            out=out,
            start=ranges[0],
            stop=ranges[1],
            unknown=unknown,
        )
        return

    for q in numba.prange(ranges.shape[0] - 1):
        write_pressure_range(
            block=block,
            indptr=indptr,
            values=values,
            weights=weights,
            out=out,
            start=ranges[q],
            stop=ranges[q + 1],
            unknown=unknown,
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def subtract_pressure_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    rhs: npt.NDArray,
    pressure: npt.NDArray,
    out: npt.NDArray,
    start: Integer,
    stop: Integer,
    unknown: Integer,
) -> None:
    """
    Writes `rhs - A[:, pressure] x_p` for the rows `start` to `stop`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param values: Shape `(n_blocks, b, b)`, the blocks.
    :param rhs: The vector.
    :param pressure: The pressure correction, one value for each row.
    :param out: The result, written.
    :param start: The first row.
    :param stop: One past the last row.
    :param unknown: The position of the pressure among a cell's unknowns.
    """
    size = len(block)
    for row in range(start, stop):
        base = row * size
        for a in range(size):
            out[base + a] = rhs[base + a]

        for entry in range(indptr[row], indptr[row + 1]):
            value = pressure[indices[entry]]
            for a in range(size):
                out[base + a] -= values[entry, a, unknown] * value


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def subtract_pressure_product(
    block: tuple,
    matrix: MatrixData,
    rhs: npt.NDArray,
    pressure: npt.NDArray,
    out: npt.NDArray,
    unknown: Integer,
) -> None:
    """
    Writes `rhs - A[:, pressure] x_p` into `out`.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param rhs: The vector.
    :param pressure: The pressure correction, one value for each row.
    :param out: The result, written.
    :param unknown: The position of the pressure among a cell's unknowns.
    """
    if matrix.ranges.shape[0] == 2:
        subtract_pressure_range(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            values=matrix.values,
            rhs=rhs,
            pressure=pressure,
            out=out,
            start=matrix.ranges[0],
            stop=matrix.ranges[1],
            unknown=unknown,
        )
        return

    for q in numba.prange(matrix.ranges.shape[0] - 1):
        subtract_pressure_range(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            values=matrix.values,
            rhs=rhs,
            pressure=pressure,
            out=out,
            start=matrix.ranges[q],
            stop=matrix.ranges[q + 1],
            unknown=unknown,
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_cpr(
    block: tuple, matrix: MatrixData, data: PreconditionerData, rhs: npt.NDArray, out: npt.NDArray
) -> None:
    """
    Writes `x_p + ILU(0)^-1 (b - A[:, pressure] x_p)` into `out`, where `x_p` is the multigrid
    solution of the pressure equations `W b`.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    """
    size = len(block)
    n = matrix.indptr.shape[0] - 1
    amg = data.amg
    for row in range(n):
        total = 0.0
        for a in range(size):
            total += data.weights[row, a] * rhs[row * size + a]
        amg.rhs[row] = total

    apply_vcycle(block=(0.0,), data=amg)
    unknown = data.parameters.pressure_index
    subtract_pressure_product(
        block=block,
        matrix=matrix,
        rhs=rhs,
        pressure=amg.solution,
        out=data.work,
        unknown=unknown,
    )
    if data.parameters.second_stage == ILU0_SECOND_STAGE:
        apply_ilu0(
            block=block,
            indptr=matrix.indptr,
            indices=matrix.indices,
            factors=data.factors,
            inverses=data.ilu_inverses,
            rhs=data.work,
            out=out,
            scratch=data.scratch,
            domains=data.domains,
        )
    elif data.parameters.second_stage == JACOBI_SECOND_STAGE:
        multiply_by_inverse_diagonals(
            block=block, inverses=data.inverses, rhs=data.work, out=out, ranges=matrix.ranges
        )
    else:
        for k in range(out.shape[0]):
            out[k] = 0.0
    for row in range(n):
        out[row * size + unknown] += amg.solution[row]
