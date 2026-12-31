"""
Right-preconditioned IDR(s), the biorthogonal variant.

References:
    Sonneveld, P. and van Gijzen, M. B. (2008). IDR(s): a family of simple and fast algorithms for
        solving large nonsymmetric systems of linear equations. SIAM Journal on Scientific
        Computing 31(2), 1035-1062.
    van Gijzen, M. B. and Sonneveld, P. (2011). Algorithm 913: an elegant IDR(s) variant that
        efficiently exploits biorthogonality properties. ACM Transactions on Mathematical Software
        38(1), 5:1-5:19.

It works with short recurrences, `3 s + 4` vectors, and belongs to another family than GMRES and
BiCGSTAB, so it is a fallback for systems they break down on. The shadow vectors are orthonormal
and made from a fixed seed, so a solve gives the same bits every time.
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
    "IDR_ANGLE",
    "IDR_SHADOWS",
    "SHADOW_SEED",
    "IDRSParameters",
    "build_shadow_vectors",
    "get_idrs_parameters",
    "solve_idrs",
]

IDR_SHADOWS = 4
"""The `s` of IDR(s), the number of shadow vectors."""

IDR_ANGLE = 0.7
"""The least cosine between `t` and the residual before the minimizing step length is raised."""

SHADOW_SEED = 1
"""The seed of the shadow vectors."""


class IDRSParameters(typing.NamedTuple):
    """The tunables of `solve_idrs`, as the kernel reads them."""

    shadows: int
    """The `s` of IDR(s)."""

    angle: float
    """See `IDR_ANGLE`."""

    maximum_replacements: int
    """The most times the tracked residual is replaced by the true one after it met the target and
    the true one did not."""

    stagnation_window: int
    """The iterations over which the residual must at least halve."""


def get_idrs_parameters(
    *,
    shadows: Integer = IDR_SHADOWS,
    angle: Number = IDR_ANGLE,
    maximum_replacements: Integer = MAXIMUM_REPLACEMENTS,
    stagnation_window: Integer = 2 * STAGNATION_WINDOW,
) -> IDRSParameters:
    """
    Makes the parameters of `solve_idrs`, each of the type the kernel is compiled for.

    :param shadows: See `IDRSParameters.shadows`.
    :param angle: See `IDRSParameters.angle`.
    :param maximum_replacements: See `IDRSParameters.maximum_replacements`.
    :param stagnation_window: See `IDRSParameters.stagnation_window`.
    :returns: The parameters.
    """
    return IDRSParameters(
        shadows=int(shadows),
        angle=float(angle),
        maximum_replacements=int(maximum_replacements),
        stagnation_window=int(stagnation_window),
    )


def build_shadow_vectors(*, out: npt.NDArray[np.float64]) -> None:
    """
    Writes orthonormal shadow vectors made from `SHADOW_SEED` into the rows of `out`. It is run
    once for a pattern.

    :param out: Shape `(s, n)`, written.
    """
    shadows, n = out.shape
    values = np.random.default_rng(SHADOW_SEED).standard_normal((n, shadows))
    orthonormal = np.linalg.qr(values)[0]
    out[:] = 0.0
    out[: orthonormal.shape[1]] = orthonormal.T


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_idrs(
    block: tuple,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray,
    x: npt.NDArray,
    work: npt.NDArray,
    shadows: npt.NDArray,
    images: npt.NDArray,
    directions: npt.NDArray,
    small: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
    parameters: IDRSParameters,
) -> tuple[Integer, Integer, Number, Integer]:
    """
    Solves `A x = rhs` by right-preconditioned IDR(s), from a zero start. An iteration is one
    application of the preconditioner and one product.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side.
    :param x: The solution, written.
    :param work: Shape `(4, n)`, work vectors.
    :param shadows: Shape `(s, n)`, the shadow vectors (`build_shadow_vectors`).
    :param images: Shape `(s, n)`, the `G`.
    :param directions: Shape `(s, n)`, the `U`.
    :param small: Shape `(s + 2, s)`: the matrix of the small system, its right-hand side and
        its solution.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make.
    :param parameters: The tunables. The arrays are sized by `shadows`.
    :returns: The status code, the iterations made, the relative residual reached and the notice
        bits.
    """
    n = rhs.shape[0]
    s = parameters.shadows
    r = work[0]
    v = work[1]
    preconditioned = work[2]
    t = work[3]
    notices = 0
    for i in range(n):
        x[i] = 0.0
        r[i] = rhs[i]

    norm_rhs = np.sqrt(dot(a=rhs, b=rhs))
    if not np.isfinite(norm_rhs):
        return status.NON_FINITE_RHS, 0, np.nan, notices

    if norm_rhs == 0.0:
        return status.CONVERGED, 0, 0.0, notices

    target = tolerance * norm_rhs
    norm = norm_rhs
    total = 0
    window_norm = norm_rhs
    window_start = 0
    misses = 0
    restart = True
    omega = 1.0
    f = small[s]
    c = small[s + 1]

    while True:
        if norm <= target:
            norm = compute_true_residual(
                block=block,
                matrix=matrix,
                border=border,
                rhs=rhs,
                x=x,
                out=r,
            )
            if not np.isfinite(norm):
                return status.NON_FINITE_VECTOR, total, np.nan, notices
            if norm <= target:
                return status.CONVERGED, total, norm / norm_rhs, notices
            if misses >= parameters.maximum_replacements:
                return status.RESIDUAL_MISMATCH, total, norm / norm_rhs, notices

            misses += 1
            notices |= status.RESIDUAL_REPLACED_NOTICE
            restart = True

        if total >= maximum_iterations:
            return status.ITERATION_LIMIT, total, norm / norm_rhs, notices

        if total - window_start >= parameters.stagnation_window:
            if norm > 0.5 * window_norm:
                return status.STAGNATED, total, norm / norm_rhs, notices
            window_norm = norm
            window_start = total

        if restart:
            restart = False
            omega = 1.0
            for i in range(s):
                for k in range(n):
                    images[i, k] = 0.0
                    directions[i, k] = 0.0
                for j in range(s):
                    small[i, j] = 1.0 if i == j else 0.0

        for i in range(s):
            f[i] = dot(a=shadows[i], b=r)

        for step in range(s):
            # forward substitution on the lower triangle left of the small matrix
            for i in range(step, s):
                value = f[i]
                for j in range(step, i):
                    value -= small[i, j] * c[j]
                c[i] = value / small[i, i]

            for k in range(n):
                v[k] = r[k]
            for i in range(step, s):
                for k in range(n):
                    v[k] -= c[i] * images[i, k]

            apply_preconditioner(
                block=block,
                matrix=matrix,
                data=data,
                border=border,
                rhs=v,
                out=preconditioned,
            )
            for k in range(n):
                value = omega * preconditioned[k]
                for i in range(step, s):
                    value += c[i] * directions[i, k]
                directions[step, k] = value

            apply_system(
                block=block,
                matrix=matrix,
                border=border,
                x=directions[step],
                out=images[step],
            )
            total += 1

            for i in range(step):
                alpha = dot(a=shadows[i], b=images[step]) / small[i, i]
                for k in range(n):
                    images[step, k] -= alpha * images[i, k]
                    directions[step, k] -= alpha * directions[i, k]

            for i in range(step, s):
                small[i, step] = dot(a=shadows[i], b=images[step])

            if not (np.isfinite(small[step, step]) and small[step, step] != 0.0):
                return status.BREAKDOWN, total, norm / norm_rhs, notices

            beta = f[step] / small[step, step]
            for k in range(n):
                r[k] -= beta * images[step, k]
                x[k] += beta * directions[step, k]

            norm = np.sqrt(dot(a=r, b=r))
            if not np.isfinite(norm):
                return status.NON_FINITE_VECTOR, total, np.nan, notices

            if norm <= target or total >= maximum_iterations:
                break

            for i in range(step + 1, s):
                f[i] -= beta * small[i, step]

        if norm <= target or total >= maximum_iterations:
            continue

        apply_preconditioner(
            block=block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=r,
            out=preconditioned,
        )
        apply_system(
            block=block,
            matrix=matrix,
            border=border,
            x=preconditioned,
            out=t,
        )
        total += 1
        length = dot(a=t, b=t)
        overlap = dot(a=t, b=r)
        if not (np.isfinite(length) and length > 0.0 and overlap != 0.0):
            return status.BREAKDOWN, total, norm / norm_rhs, notices

        omega = overlap / length
        cosine = overlap / (np.sqrt(length) * norm)
        if abs(cosine) < parameters.angle:
            omega *= parameters.angle / abs(cosine)

        for k in range(n):
            x[k] += omega * preconditioned[k]
            r[k] -= omega * t[k]

        norm = np.sqrt(dot(a=r, b=r))
        if not np.isfinite(norm):
            return status.NON_FINITE_VECTOR, total, np.nan, notices
