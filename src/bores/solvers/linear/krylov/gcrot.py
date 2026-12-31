"""
Right-preconditioned flexible GCROT(m,k): restarted flexible GMRES that keeps one vector of each
cycle, so that later cycles, and on request later solves, do not search the same directions again.

References:
    de Sturler, E. (1999). Truncation strategies for optimal Krylov subspace methods. SIAM Journal
        on Numerical Analysis 36(3), 864-889.
    Parks, M. L., de Sturler, E., Mackey, G., Johnson, D. D. and Maiti, S. (2006). Recycling Krylov
        subspaces for sequences of linear systems. SIAM Journal on Scientific Computing 28(5),
        1651-1674.
    Hicken, J. E. and Zingg, D. W. (2010). A simplified and flexible variant of GCROT for solving
        nonsymmetric linear systems. SIAM Journal on Scientific Computing 32(3), 1672-1694.

The kept pairs `(c, u)` satisfy `A u = c` with the `c` orthonormal. Each cycle runs flexible GMRES
on the system with the span of the `c` projected out, and adds the pair of its correction in the
place of the oldest one. Pairs kept from an earlier solve are multiplied by the new matrix and
made orthonormal again, one product each.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear import status
from bores.solvers.linear.border import Border
from bores.solvers.linear.krylov.gmres import REORTHOGONALIZATION_FACTOR
from bores.solvers.linear.krylov.matvec import (
    MAXIMUM_REPLACEMENTS,
    STAGNATION_WINDOW,
    apply_system,
    compute_true_residual,
    dot,
)
from bores.solvers.linear.preconditioners.data import PreconditionerData
from bores.solvers.linear.preconditioners.dispatch import apply_preconditioner
from bores.solvers.linear.workspace import MatrixData
from bores.types import Boolean, Integer, Number

__all__ = [
    "DEPENDENCE_TOLERANCE",
    "GCROT_RECYCLE",
    "GCROT_RESTART",
    "GCROTParameters",
    "get_gcrot_parameters",
    "solve_gcrot",
]

GCROT_RESTART = 20
"""The Krylov steps of one cycle."""

GCROT_RECYCLE = 5
"""The pairs kept from cycle to cycle."""

DEPENDENCE_TOLERANCE = 1e-10
"""A kept pair whose product keeps less than this fraction of its norm, once made orthogonal to
the ones before it, is dropped."""


class GCROTParameters(typing.NamedTuple):
    """The tunables of `solve_gcrot`, as the kernel reads them."""

    restart: int
    """The Krylov steps of one cycle."""

    recycle: int
    """The pairs kept from cycle to cycle."""

    reorthogonalization_factor: float
    """A vector that keeps less of its norm than this fraction through orthogonalization is
    orthogonalized a second time."""

    maximum_replacements: int
    """The most times the tracked residual is replaced by the true one after it met the target and
    the true one did not."""

    stagnation_window: int
    """The iterations over which the residual must at least halve."""


def get_gcrot_parameters(
    *,
    restart: Integer = GCROT_RESTART,
    recycle: Integer = GCROT_RECYCLE,
    reorthogonalization_factor: Number = REORTHOGONALIZATION_FACTOR,
    maximum_replacements: Integer = MAXIMUM_REPLACEMENTS,
    stagnation_window: Integer = STAGNATION_WINDOW,
) -> GCROTParameters:
    """
    Makes the parameters of `solve_gcrot`, each of the type the kernel is compiled for.

    :param restart: See `GCROTParameters.restart`.
    :param recycle: See `GCROTParameters.recycle`.
    :param reorthogonalization_factor: See `GCROTParameters.reorthogonalization_factor`.
    :param maximum_replacements: See `GCROTParameters.maximum_replacements`.
    :param stagnation_window: See `GCROTParameters.stagnation_window`.
    :returns: The parameters.
    """
    return GCROTParameters(
        restart=int(restart),
        recycle=int(recycle),
        reorthogonalization_factor=float(reorthogonalization_factor),
        maximum_replacements=int(maximum_replacements),
        stagnation_window=int(stagnation_window),
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def renew_pairs(
    block: tuple,
    matrix: MatrixData,
    border: Border,
    products: npt.NDArray,
    directions: npt.NDArray,
    count: Integer,
) -> Integer:
    """
    Makes the kept pairs hold for a new matrix: multiplies each direction by it, makes the
    products orthonormal and applies the same operations to the directions. A pair whose product
    depends on the ones before it, or is not finite, is dropped.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param border: The low-rank term, empty for none.
    :param products: Shape `(k, n)`, the `c`, written.
    :param directions: Shape `(k, n)`, the `u`, rewritten.
    :param count: The pairs kept.
    :returns: The pairs that remain, at the front of both arrays.
    """
    n = directions.shape[1]
    kept = 0
    for i in range(count):
        if kept != i:
            for k in range(n):
                directions[kept, k] = directions[i, k]

        apply_system(
            block=block, matrix=matrix, border=border, x=directions[kept], out=products[kept]
        )
        before = np.sqrt(dot(a=products[kept], b=products[kept]))
        for j in range(kept):
            coefficient = dot(a=products[kept], b=products[j])
            for k in range(n):
                products[kept, k] -= coefficient * products[j, k]
                directions[kept, k] -= coefficient * directions[j, k]

        after = np.sqrt(dot(a=products[kept], b=products[kept]))
        if not (np.isfinite(after) and after > DEPENDENCE_TOLERANCE * before):
            continue

        for k in range(n):
            products[kept, k] /= after
            directions[kept, k] /= after
        kept += 1
    return kept


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_gcrot(
    block: tuple,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray,
    x: npt.NDArray,
    work: npt.NDArray,
    basis: npt.NDArray,
    preconditioned: npt.NDArray,
    products: npt.NDArray,
    directions: npt.NDArray,
    projections: npt.NDArray,
    hessenberg: npt.NDArray,
    rotations: npt.NDArray,
    state: npt.NDArray,
    recycled: Boolean,
    tolerance: Number,
    maximum_iterations: Integer,
    parameters: GCROTParameters,
) -> tuple[Integer, Integer, Number, Integer]:
    """
    Solves `A x = rhs` by right-preconditioned flexible GCROT(m,k), from a zero start.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side.
    :param x: The solution, written.
    :param work: Shape `(6, n)`, work vectors.
    :param basis: Shape `(m + 1, n)`, the Krylov basis of a cycle, of `BASIS_DTYPE`.
    :param preconditioned: Shape `(m, n)`, the preconditioner applied to each basis vector, of
        `BASIS_DTYPE`.
    :param products: Shape `(k, n)`, the kept `c`.
    :param directions: Shape `(k, n)`, the kept `u`.
    :param projections: Shape `(k, m)`, the components along the `c` of each step.
    :param hessenberg: Shape `(m + 1, m)`, the Hessenberg matrix of a cycle.
    :param rotations: Shape `(5, m + 1)`, the cosines and sines of the rotations, the reduced
        right-hand side, the coefficients of the solution and those of its product.
    :param state: Shape `(2,)` int64, the pairs kept and the place of the next one. It is read
        when `recycled` and written always.
    :param recycled: Whether to start from the pairs an earlier solve kept.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most Krylov steps to make over all the cycles.
    :param parameters: The tunables. The arrays are sized by `restart` and `recycle`.
    :returns: The status code, the steps made, the relative residual reached and the notice bits.
    """
    n = rhs.shape[0]
    restart = parameters.restart
    recycle = parameters.recycle
    r = work[0]
    direction = work[1]
    product = work[2]
    u = work[3]
    z = work[4]
    w = work[5]
    notices = 0
    for i in range(n):
        x[i] = 0.0

    count = state[0] if recycled else 0
    slot = state[1] if recycled else 0
    state[0] = 0
    state[1] = 0

    norm_rhs = np.sqrt(dot(a=rhs, b=rhs))
    if not np.isfinite(norm_rhs):
        return status.NON_FINITE_RHS, 0, np.nan, notices

    if norm_rhs == 0.0:
        return status.CONVERGED, 0, 0.0, notices

    if count > 0:
        count = renew_pairs(
            block=block,
            matrix=matrix,
            border=border,
            products=products,
            directions=directions,
            count=count,
        )
        slot = count % recycle
        for k in range(n):
            r[k] = rhs[k]

        for i in range(count):
            coefficient = dot(a=r, b=products[i])
            for k in range(n):
                x[k] += coefficient * directions[i, k]
                r[k] -= coefficient * products[i, k]

    target = tolerance * norm_rhs
    total = 0
    window_norm = np.inf
    window_start = 0
    misses = 0
    estimated = False
    cosines = rotations[0]
    sines = rotations[1]
    reduced = rotations[2]
    coefficients = rotations[3]
    image = rotations[4]

    while True:
        beta = compute_true_residual(
            block=block,
            matrix=matrix,
            border=border,
            rhs=rhs,
            x=x,
            out=r,
        )
        if not np.isfinite(beta):
            return status.NON_FINITE_VECTOR, total, np.nan, notices

        if beta <= target:
            state[0] = count
            state[1] = slot
            return status.CONVERGED, total, beta / norm_rhs, notices

        if estimated:
            if misses >= parameters.maximum_replacements:
                return status.RESIDUAL_MISMATCH, total, beta / norm_rhs, notices
            misses += 1
            notices |= status.RESIDUAL_REPLACED_NOTICE

        if total >= maximum_iterations:
            return status.ITERATION_LIMIT, total, beta / norm_rhs, notices

        if total - window_start >= parameters.stagnation_window:
            if beta > 0.5 * window_norm:
                return status.STAGNATED, total, beta / norm_rhs, notices
            window_norm = beta
            window_start = total
        elif window_norm == np.inf:
            window_norm = beta

        for k in range(n):
            basis[0, k] = r[k] / beta
        for j in range(restart + 1):
            reduced[j] = 0.0

        reduced[0] = beta
        steps = 0
        estimated = False
        for j in range(restart):
            if total >= maximum_iterations:
                break

            for k in range(n):
                u[k] = basis[j, k]

            apply_preconditioner(
                block=block,
                matrix=matrix,
                data=data,
                border=border,
                rhs=u,
                out=z,
            )
            # The matrix is applied to the correction as it is stored, so the two agree
            for k in range(n):
                preconditioned[j, k] = z[k]
                z[k] = preconditioned[j, k]

            apply_system(
                block=block,
                matrix=matrix,
                border=border,
                x=z,
                out=w,
            )
            before = np.sqrt(dot(a=w, b=w))
            for i in range(count):
                coefficient = dot(a=w, b=products[i])
                projections[i, j] = coefficient
                for k in range(n):
                    w[k] -= coefficient * products[i, k]

            for i in range(j + 1):
                coefficient = dot(a=w, b=basis[i])
                hessenberg[i, j] = coefficient
                for k in range(n):
                    w[k] -= coefficient * basis[i, k]

            after = np.sqrt(dot(a=w, b=w))
            if after <= parameters.reorthogonalization_factor * before:
                for i in range(count):
                    coefficient = dot(a=w, b=products[i])
                    projections[i, j] += coefficient
                    for k in range(n):
                        w[k] -= coefficient * products[i, k]

                for i in range(j + 1):
                    coefficient = dot(a=w, b=basis[i])
                    hessenberg[i, j] += coefficient
                    for k in range(n):
                        w[k] -= coefficient * basis[i, k]
                after = np.sqrt(dot(a=w, b=w))

            if not np.isfinite(after):
                return status.NON_FINITE_VECTOR, total, np.nan, notices

            hessenberg[j + 1, j] = after
            if after > 0.0:
                for k in range(n):
                    basis[j + 1, k] = w[k] / after

            for i in range(j):
                first = hessenberg[i, j]
                second = hessenberg[i + 1, j]
                hessenberg[i, j] = cosines[i] * first + sines[i] * second
                hessenberg[i + 1, j] = -sines[i] * first + cosines[i] * second

            length = np.sqrt(hessenberg[j, j] ** 2 + hessenberg[j + 1, j] ** 2)
            if length == 0.0:
                cosines[j] = 1.0
                sines[j] = 0.0
            else:
                cosines[j] = hessenberg[j, j] / length
                sines[j] = hessenberg[j + 1, j] / length

            hessenberg[j, j] = length
            hessenberg[j + 1, j] = 0.0
            reduced[j + 1] = -sines[j] * reduced[j]
            reduced[j] = cosines[j] * reduced[j]

            total += 1
            steps = j + 1
            if abs(reduced[j + 1]) <= target:
                estimated = True
                break
            if after == 0.0:
                break

        if steps == 0:
            return status.ITERATION_LIMIT, total, beta / norm_rhs, notices

        for i in range(steps - 1, -1, -1):
            value = reduced[i]
            for k in range(i + 1, steps):
                value -= hessenberg[i, k] * coefficients[k]

            if hessenberg[i, i] == 0.0:
                return status.BREAKDOWN, total, beta / norm_rhs, notices
            coefficients[i] = value / hessenberg[i, i]

        # The product of the correction is the basis times the Hessenberg times the coefficients,
        # which the rotations undone on the reduced right-hand side give without another product
        for i in range(steps):
            image[i] = reduced[i]

        image[steps] = 0.0
        for i in range(steps - 1, -1, -1):
            first = image[i]
            second = image[i + 1]
            image[i] = cosines[i] * first - sines[i] * second
            image[i + 1] = sines[i] * first + cosines[i] * second

        for k in range(n):
            direction[k] = 0.0
            product[k] = 0.0

        for i in range(steps):
            coefficient = coefficients[i]
            for k in range(n):
                direction[k] += coefficient * preconditioned[i, k]

        for i in range(count):
            coefficient = 0.0
            for j in range(steps):
                coefficient += projections[i, j] * coefficients[j]
            for k in range(n):
                direction[k] -= coefficient * directions[i, k]

        for i in range(steps + 1):
            coefficient = image[i]
            for k in range(n):
                product[k] += coefficient * basis[i, k]

        norm = np.sqrt(dot(a=product, b=product))
        if not (np.isfinite(norm) and norm > 0.0):
            return status.BREAKDOWN, total, beta / norm_rhs, notices

        for k in range(n):
            product[k] /= norm
            direction[k] /= norm

        coefficient = dot(a=r, b=product)
        for k in range(n):
            x[k] += coefficient * direction[k]
            products[slot, k] = product[k]
            directions[slot, k] = direction[k]

        count = min(count + 1, recycle)
        slot = (slot + 1) % recycle
