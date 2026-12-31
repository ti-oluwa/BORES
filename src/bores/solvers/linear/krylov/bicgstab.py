"""
Right-preconditioned BiCGSTAB.

References:
    van der Vorst, H. A. (1992). Bi-CGSTAB: a fast and smoothly converging variant of Bi-CG for the
        solution of nonsymmetric linear systems. SIAM Journal on Scientific and Statistical
        Computing 13(2), 631-644.

Right-preconditioned form with the restart and replacement strategy of this module
(`MAXIMUM_RESTARTS`, residual replacement, breakdown handling), which the paper does not have.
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
    "BREAKDOWN_FACTOR",
    "MAXIMUM_RESTARTS",
    "BiCGSTABParameters",
    "get_bicgstab_parameters",
    "solve_bicgstab",
]

BREAKDOWN_FACTOR = 1e-14
"""A BiCGSTAB scalar smaller than this times the norms it is a product of counts as zero: the
method restarts from the current residual."""

MAXIMUM_RESTARTS = 3
"""The most restarts after a breakdown that BiCGSTAB makes."""


class BiCGSTABParameters(typing.NamedTuple):
    """The tunables of `solve_bicgstab`, as the kernel reads them."""

    breakdown_factor: float
    """A scalar of the method below this fraction of the product of the norms it is made from has
    vanished, and the method restarts."""

    maximum_restarts: int
    """The most restarts after a breakdown."""

    maximum_replacements: int
    """The most times the tracked residual is replaced by the true one after it met the target and
    the true one did not."""

    stagnation_window: int
    """The iterations over which the residual must at least halve."""


def get_bicgstab_parameters(
    *,
    breakdown_factor: Number = BREAKDOWN_FACTOR,
    maximum_restarts: Integer = MAXIMUM_RESTARTS,
    maximum_replacements: Integer = MAXIMUM_REPLACEMENTS,
    stagnation_window: Integer = STAGNATION_WINDOW,
) -> BiCGSTABParameters:
    """
    Makes the parameters of `solve_bicgstab`, each of the type the kernel is compiled for.

    :param breakdown_factor: See `BiCGSTABParameters.breakdown_factor`.
    :param maximum_restarts: See `BiCGSTABParameters.maximum_restarts`.
    :param maximum_replacements: See `BiCGSTABParameters.maximum_replacements`.
    :param stagnation_window: See `BiCGSTABParameters.stagnation_window`.
    :returns: The parameters.
    """
    return BiCGSTABParameters(
        breakdown_factor=float(breakdown_factor),
        maximum_restarts=int(maximum_restarts),
        maximum_replacements=int(maximum_replacements),
        stagnation_window=int(stagnation_window),
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_bicgstab(
    block: tuple,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray,
    x: npt.NDArray,
    work: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
    parameters: BiCGSTABParameters,
) -> tuple[Integer, Integer, Number, Integer]:
    """
    Solves `A x = rhs` by right-preconditioned BiCGSTAB from a zero start.

    The residual is tested after each whole iteration. When the tracked residual
    meets the target the true one is computed, and if it misses the solve goes on from it, twice at
    most. A vanishing scalar restarts the method from the true residual, three times at most.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side.
    :param x: The solution, written.
    :param work: Shape `(9, n)`, work vectors.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make.
    :param parameters: The tunables.
    :returns: The status code, the iterations made, the relative residual reached and the notice
        bits.
    """
    n = rhs.shape[0]
    r = work[0]
    shadow = work[1]
    p = work[2]
    v = work[3]
    y = work[4]
    z = work[5]
    t = work[6]
    h = work[7]
    notices = 0
    for i in range(n):
        x[i] = 0.0

    norm_rhs = np.sqrt(dot(a=rhs, b=rhs))
    if not np.isfinite(norm_rhs):
        return status.NON_FINITE_RHS, 0, np.nan, notices

    if norm_rhs == 0.0:
        return status.CONVERGED, 0, 0.0, notices

    target = tolerance * norm_rhs
    norm_r = norm_rhs
    for i in range(n):
        r[i] = rhs[i]
        shadow[i] = rhs[i]
        p[i] = 0.0
        v[i] = 0.0

    norm_shadow = norm_rhs
    rho = 1.0
    alpha = 1.0
    omega = 1.0
    restarts = 0
    replacements = 0
    window_norm = norm_rhs
    window_start = 0
    iteration = 0
    needs_restart = False
    new_rho = 0.0
    denominator = 0.0

    while iteration < maximum_iterations:
        iteration += 1
        if not needs_restart:
            new_rho = dot(a=shadow, b=r)
            if (
                not np.isfinite(new_rho)
                or abs(new_rho) <= parameters.breakdown_factor * norm_shadow * norm_r
                or omega == 0.0
                or not np.isfinite(omega)
            ):
                needs_restart = True

        if not needs_restart:
            beta = new_rho / rho * alpha / omega
            rho = new_rho
            for i in range(n):
                p[i] = r[i] + beta * (p[i] - omega * v[i])

            apply_preconditioner(
                block=block,
                matrix=matrix,
                data=data,
                border=border,
                rhs=p,
                out=y,
            )
            apply_system(
                block=block,
                matrix=matrix,
                border=border,
                x=y,
                out=v,
            )
            denominator = dot(a=shadow, b=v)
            if denominator == 0.0 or not np.isfinite(denominator):
                needs_restart = True

        if not needs_restart:
            alpha = rho / denominator
            norm_s = 0.0
            for i in range(n):
                r[i] -= alpha * v[i]
                norm_s += r[i] * r[i]

            norm_s = np.sqrt(norm_s)
            if not np.isfinite(norm_s):
                return status.NON_FINITE_VECTOR, iteration, np.nan, notices

            apply_preconditioner(
                block=block,
                matrix=matrix,
                data=data,
                border=border,
                rhs=r,
                out=z,
            )
            apply_system(
                block=block,
                matrix=matrix,
                border=border,
                x=z,
                out=t,
            )
            t_dot_t = dot(a=t, b=t)
            converged = False
            if t_dot_t == 0.0 or not np.isfinite(t_dot_t):
                for i in range(n):
                    x[i] += alpha * y[i]
                needs_restart = True
            else:
                omega = dot(a=t, b=r) / t_dot_t
                norm_r = 0.0
                for i in range(n):
                    x[i] += alpha * y[i] + omega * z[i]
                    r[i] -= omega * t[i]
                    norm_r += r[i] * r[i]

                norm_r = np.sqrt(norm_r)
                if not np.isfinite(norm_r):
                    return status.NON_FINITE_VECTOR, iteration, np.nan, notices
                converged = norm_r <= target

            if converged:
                true_norm = compute_true_residual(
                    block=block,
                    matrix=matrix,
                    border=border,
                    rhs=rhs,
                    x=x,
                    out=h,
                )
                if not np.isfinite(true_norm):
                    return status.NON_FINITE_VECTOR, iteration, np.nan, notices
                if true_norm <= target:
                    return status.CONVERGED, iteration, true_norm / norm_rhs, notices
                if replacements >= parameters.maximum_replacements:
                    return status.RESIDUAL_MISMATCH, iteration, true_norm / norm_rhs, notices
                replacements += 1
                notices |= status.RESIDUAL_REPLACED_NOTICE
                needs_restart = True

        if needs_restart:
            if restarts >= parameters.maximum_restarts:
                return status.BREAKDOWN, iteration, norm_r / norm_rhs, notices

            restarts += 1
            notices |= status.RESTARTED_NOTICE
            norm_r = compute_true_residual(
                block=block,
                matrix=matrix,
                border=border,
                rhs=rhs,
                x=x,
                out=r,
            )
            if not np.isfinite(norm_r):
                return status.NON_FINITE_VECTOR, iteration, np.nan, notices
            if norm_r <= target:
                return status.CONVERGED, iteration, norm_r / norm_rhs, notices

            for i in range(n):
                shadow[i] = r[i]
                p[i] = 0.0
                v[i] = 0.0
            norm_shadow = norm_r
            rho = 1.0
            alpha = 1.0
            omega = 1.0
            needs_restart = False
            continue

        if iteration - window_start >= parameters.stagnation_window:
            if norm_r > 0.5 * window_norm:
                return status.STAGNATED, iteration, norm_r / norm_rhs, notices
            window_norm = norm_r
            window_start = iteration

    return status.ITERATION_LIMIT, iteration, norm_r / norm_rhs, notices
