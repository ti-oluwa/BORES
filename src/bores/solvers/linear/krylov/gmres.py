"""
Right-preconditioned restarted GMRES.

References:
    Saad, Y. and Schultz, M. H. (1986). GMRES: a generalized minimal residual algorithm for solving
        nonsymmetric linear systems. SIAM Journal on Scientific and Statistical Computing 7(3),
        856-869.

Restarted GMRES with reorthogonalization (`REORTHOGONALIZATION_FACTOR`), right-preconditioned; the
restart length is `GMRES_RESTART`.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear import status
from bores.solvers.linear.border import Border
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
from bores.types import Integer, Number

__all__ = [
    "GMRES_RESTART",
    "REORTHOGONALIZATION_FACTOR",
    "GMRESParameters",
    "get_gmres_parameters",
    "solve_gmres",
]

GMRES_RESTART = 30
"""The Krylov steps of one GMRES cycle."""


REORTHOGONALIZATION_FACTOR = 1e-3
"""A GMRES vector that keeps less of its norm than this fraction through orthogonalization is
orthogonalized a second time."""


class GMRESParameters(typing.NamedTuple):
    """The tunables of `solve_gmres`, as the kernel reads them."""

    restart: int
    """The Krylov steps of one cycle."""

    reorthogonalization_factor: float
    """A vector that keeps less of its norm than this fraction through orthogonalization is
    orthogonalized a second time."""

    maximum_replacements: int
    """The most times the tracked residual is replaced by the true one after it met the target and
    the true one did not."""

    stagnation_window: int
    """The iterations over which the residual must at least halve."""


def get_gmres_parameters(
    *,
    restart: Integer = GMRES_RESTART,
    reorthogonalization_factor: Number = REORTHOGONALIZATION_FACTOR,
    maximum_replacements: Integer = MAXIMUM_REPLACEMENTS,
    stagnation_window: Integer = STAGNATION_WINDOW,
) -> GMRESParameters:
    """
    Makes the parameters of `solve_gmres`, each of the type the kernel is compiled for.

    :param restart: See `GMRESParameters.restart`.
    :param reorthogonalization_factor: See `GMRESParameters.reorthogonalization_factor`.
    :param maximum_replacements: See `GMRESParameters.maximum_replacements`.
    :param stagnation_window: See `GMRESParameters.stagnation_window`.
    :returns: The parameters.
    """
    return GMRESParameters(
        restart=int(restart),
        reorthogonalization_factor=float(reorthogonalization_factor),
        maximum_replacements=int(maximum_replacements),
        stagnation_window=int(stagnation_window),
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_gmres(
    block: tuple,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray,
    x: npt.NDArray,
    work: npt.NDArray,
    basis: npt.NDArray,
    hessenberg: npt.NDArray,
    rotations: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
    parameters: GMRESParameters,
) -> tuple[Integer, Integer, Number, Integer]:
    """
    Solves `A x = rhs` by right-preconditioned GMRES with restarts, from a zero start.

    The basis is orthogonalized by modified Gram-Schmidt, and a second time when a new vector keeps
    little of its norm. The preconditioned basis is not stored: a cycle ends with one more
    application of the preconditioner to the combination of the basis. The residual of the system
    is computed from the solution at the start of every cycle.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side.
    :param x: The solution, written.
    :param work: Shape `(3, n)`, work vectors.
    :param basis: Shape `(m + 1, n)`, the Krylov basis of a cycle, of `BASIS_DTYPE`.
    :param hessenberg: Shape `(m + 1, m)`, the Hessenberg matrix of a cycle.
    :param rotations: Shape `(4, m + 1)`, the cosines and sines of the rotations, the reduced
        right-hand side and the coefficients of the solution.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most Krylov steps to make over all the cycles.
    :param parameters: The tunables. `basis`, `hessenberg` and `rotations` are sized by `restart`.
    :returns: The status code, the steps made, the relative residual reached and the notice bits.
    """
    n = rhs.shape[0]
    restart = parameters.restart
    r = work[0]
    z = work[1]
    u = work[2]
    # The residual is not needed once a cycle has started, so its vector takes each new basis vector
    w = work[0]
    notices = 0
    for i in range(n):
        x[i] = 0.0

    norm_rhs = np.sqrt(dot(a=rhs, b=rhs))
    if not np.isfinite(norm_rhs):
        return status.NON_FINITE_RHS, 0, np.nan, notices
    if norm_rhs == 0.0:
        return status.CONVERGED, 0, 0.0, notices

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

        for i in range(n):
            basis[0, i] = r[i] / beta
        for j in range(restart + 1):
            reduced[j] = 0.0

        reduced[0] = beta
        steps = 0
        estimated = False
        for j in range(restart):
            if total >= maximum_iterations:
                break
            for i in range(n):
                u[i] = basis[j, i]

            apply_preconditioner(
                block=block,
                matrix=matrix,
                data=data,
                border=border,
                rhs=u,
                out=z,
            )
            apply_system(
                block=block,
                matrix=matrix,
                border=border,
                x=z,
                out=w,
            )
            before = np.sqrt(dot(a=w, b=w))
            for i in range(j + 1):
                coefficient = dot(a=w, b=basis[i])
                hessenberg[i, j] = coefficient
                for k in range(n):
                    w[k] -= coefficient * basis[i, k]

            after = np.sqrt(dot(a=w, b=w))
            if after <= parameters.reorthogonalization_factor * before:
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

        # back substitution on the rotated Hessenberg, whose solution replaces `reduced`
        for i in range(steps - 1, -1, -1):
            value = reduced[i]
            for k in range(i + 1, steps):
                value -= hessenberg[i, k] * coefficients[k]

            if hessenberg[i, i] == 0.0:
                return status.BREAKDOWN, total, beta / norm_rhs, notices
            coefficients[i] = value / hessenberg[i, i]

        for k in range(n):
            u[k] = 0.0

        for i in range(steps):
            coefficient = coefficients[i]
            for k in range(n):
                u[k] += coefficient * basis[i, k]

        apply_preconditioner(
            block=block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=u,
            out=z,
        )
        for k in range(n):
            x[k] += z[k]
