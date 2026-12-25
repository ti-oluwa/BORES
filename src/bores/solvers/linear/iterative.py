"""
The Krylov solvers of the compiled path: BiCGSTAB and restarted GMRES, both right-preconditioned,
so the residual they watch is the residual of the system itself.

A solver writes its solution into a vector of the workspace and returns a status code, the
iterations made, the true relative residual it ended with and notice bits. Nothing in a kernel
raises: a breakdown, a value that is not finite and a method that makes no progress are codes, which
the caller turns into the next attempt of its chain.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear import status
from bores.solvers.linear.border import Border, add_low_rank_product
from bores.solvers.linear.dense import multiply_blocks
from bores.solvers.linear.preconditioning import PreconditionerData, apply_preconditioner
from bores.solvers.linear.workspace import LinearWorkspace, MatrixData
from bores.types import Integer, Number

__all__ = [
    "BREAKDOWN_FACTOR",
    "GMRES_RESTART",
    "MAXIMUM_REPLACEMENTS",
    "MAXIMUM_RESTARTS",
    "REORTHOGONALIZATION_FACTOR",
    "STAGNATION_WINDOW",
    "KrylovResult",
    "solve_bicgstab",
    "solve_gmres",
    "solve_with_krylov",
]

GMRES_RESTART = 30
"""The Krylov steps of one GMRES cycle."""

BREAKDOWN_FACTOR = 1e-14
"""A BiCGSTAB scalar smaller than this times the norms it is a product of counts as zero: the
method restarts from the current residual."""

MAXIMUM_RESTARTS = 3
"""The most restarts after a breakdown that BiCGSTAB makes."""

MAXIMUM_REPLACEMENTS = 2
"""The most times a solve replaces the residual it tracks by the true one and goes on, after the
tracked one met the target and the true one did not."""

STAGNATION_WINDOW = 50
"""The iterations over which the residual must at least halve for a solve to be making progress."""

REORTHOGONALIZATION_FACTOR = 1e-3
"""A GMRES vector that keeps less of its norm than this fraction through orthogonalization is
orthogonalized a second time."""


class KrylovResult(typing.NamedTuple):
    """What a Krylov solve returns."""

    solution: npt.NDArray[np.float64]
    """The solution, in a vector of the workspace that the next solve overwrites."""

    code: Integer
    """`CONVERGED`, or a failure code of `status`."""

    iterations: Integer
    """The BiCGSTAB iterations or GMRES steps made."""

    residual: Number
    """`|b - A x|` relative to `|b|`, computed from the solution, `NaN` if it could not be."""

    notices: Integer
    """The notice bits of `status` the solve set."""


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def dot(a: npt.NDArray, b: npt.NDArray) -> Number:
    """
    The dot product of two vectors, added in index order.

    :param a: The first vector.
    :param b: The second vector.
    :returns: The sum of the products.
    """
    total = 0.0
    for i in range(a.shape[0]):
        total += a[i] * b[i]
    return total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_system(
    block: tuple, matrix: MatrixData, border: Border, x: npt.NDArray, out: npt.NDArray
) -> None:
    """
    Writes the product of the system with `x`: the blocks, and the low-rank term on top.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param border: The low-rank term, empty for none.
    :param x: The vector.
    :param out: The product, written.
    """
    multiply_blocks(
        block=block,
        indptr=matrix.indptr,
        indices=matrix.indices,
        values=matrix.values,
        x=x,
        out=out,
        ranges=matrix.ranges,
    )
    add_low_rank_product(border=border, x=x, out=out)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def compute_true_residual(
    block: tuple,
    matrix: MatrixData,
    border: Border,
    rhs: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
) -> Number:
    """
    Writes `rhs - A x` into `out`.

    :param block: The block size tag.
    :param matrix: The matrix.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side.
    :param x: The vector.
    :param out: The residual, written.
    :returns: Its norm.
    """
    apply_system(block=block, matrix=matrix, border=border, x=x, out=out)
    for i in range(out.shape[0]):
        out[i] = rhs[i] - out[i]
    return np.sqrt(dot(a=out, b=out))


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
) -> tuple[Integer, Integer, Number, Integer]:
    """
    Solves `A x = rhs` by right-preconditioned BiCGSTAB from a zero start.

    The residual after the first half of an iteration is tested too. When the tracked residual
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
                or abs(new_rho) <= BREAKDOWN_FACTOR * norm_shadow * norm_r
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
                block=block, matrix=matrix, data=data, border=border, rhs=p, out=y
            )
            apply_system(block=block, matrix=matrix, border=border, x=y, out=v)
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

            converged = False
            if norm_s <= target:
                for i in range(n):
                    x[i] += alpha * y[i]
                converged = True
            else:
                apply_preconditioner(
                    block=block, matrix=matrix, data=data, border=border, rhs=r, out=z
                )
                apply_system(block=block, matrix=matrix, border=border, x=z, out=t)
                t_dot_t = dot(a=t, b=t)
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
                    block=block, matrix=matrix, border=border, rhs=rhs, x=x, out=h
                )
                if not np.isfinite(true_norm):
                    return status.NON_FINITE_VECTOR, iteration, np.nan, notices
                if true_norm <= target:
                    return status.CONVERGED, iteration, true_norm / norm_rhs, notices
                if replacements >= MAXIMUM_REPLACEMENTS:
                    return status.RESIDUAL_MISMATCH, iteration, true_norm / norm_rhs, notices
                replacements += 1
                notices |= status.NOTICE_RESIDUAL_REPLACED
                needs_restart = True

        if needs_restart:
            if restarts >= MAXIMUM_RESTARTS:
                return status.BREAKDOWN, iteration, norm_r / norm_rhs, notices
            restarts += 1
            notices |= status.NOTICE_RESTARTED
            norm_r = compute_true_residual(
                block=block, matrix=matrix, border=border, rhs=rhs, x=x, out=r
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

        if iteration - window_start >= STAGNATION_WINDOW:
            if norm_r > 0.5 * window_norm:
                return status.STAGNATED, iteration, norm_r / norm_rhs, notices
            window_norm = norm_r
            window_start = iteration

    return status.ITERATION_LIMIT, iteration, norm_r / norm_rhs, notices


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
    :param basis: Shape `(m + 1, n)`, the Krylov basis of a cycle.
    :param hessenberg: Shape `(m + 1, m)`, the Hessenberg matrix of a cycle.
    :param rotations: Shape `(4, m + 1)`, the cosines and sines of the rotations, the reduced
        right-hand side and the coefficients of the solution.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most Krylov steps to make over all the cycles.
    :returns: The status code, the steps made, the relative residual reached and the notice bits.
    """
    n = rhs.shape[0]
    restart = hessenberg.shape[1]
    r = work[0]
    z = work[1]
    u = work[2]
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
            block=block, matrix=matrix, border=border, rhs=rhs, x=x, out=r
        )
        if not np.isfinite(beta):
            return status.NON_FINITE_VECTOR, total, np.nan, notices
        if beta <= target:
            return status.CONVERGED, total, beta / norm_rhs, notices
        if estimated:
            if misses >= MAXIMUM_REPLACEMENTS:
                return status.RESIDUAL_MISMATCH, total, beta / norm_rhs, notices
            misses += 1
            notices |= status.NOTICE_RESIDUAL_REPLACED
        if total >= maximum_iterations:
            return status.ITERATION_LIMIT, total, beta / norm_rhs, notices
        if total - window_start >= STAGNATION_WINDOW:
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
                block=block, matrix=matrix, data=data, border=border, rhs=u, out=z
            )
            apply_system(block=block, matrix=matrix, border=border, x=z, out=basis[j + 1])
            before = np.sqrt(dot(a=basis[j + 1], b=basis[j + 1]))
            for i in range(j + 1):
                coefficient = dot(a=basis[j + 1], b=basis[i])
                hessenberg[i, j] = coefficient
                for k in range(n):
                    basis[j + 1, k] -= coefficient * basis[i, k]
            after = np.sqrt(dot(a=basis[j + 1], b=basis[j + 1]))
            if after <= REORTHOGONALIZATION_FACTOR * before:
                for i in range(j + 1):
                    coefficient = dot(a=basis[j + 1], b=basis[i])
                    hessenberg[i, j] += coefficient
                    for k in range(n):
                        basis[j + 1, k] -= coefficient * basis[i, k]
                after = np.sqrt(dot(a=basis[j + 1], b=basis[j + 1]))
            if not np.isfinite(after):
                return status.NON_FINITE_VECTOR, total, np.nan, notices
            hessenberg[j + 1, j] = after
            if after > 0.0:
                for k in range(n):
                    basis[j + 1, k] /= after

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
        apply_preconditioner(block=block, matrix=matrix, data=data, border=border, rhs=u, out=z)
        for k in range(n):
            x[k] += z[k]


def solve_with_krylov(
    *,
    workspace: LinearWorkspace,
    matrix: MatrixData,
    data: PreconditionerData,
    border: Border,
    rhs: npt.NDArray[np.float64],
    solver: str,
    tolerance: Number,
    maximum_iterations: Integer,
) -> KrylovResult:
    """
    Solves a system with a Krylov solver and a set-up preconditioner, in the workspace's arrays.

    :param workspace: The workspace of the matrix's pattern.
    :param matrix: The matrix.
    :param data: The preconditioner.
    :param border: The low-rank term, empty for none.
    :param rhs: The right-hand side, `n_unknowns` float64 values.
    :param solver: `"bicgstab"` or `"gmres"`.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations (BiCGSTAB) or steps (GMRES) to make.
    :returns: The solution, in a vector of the workspace, and how the solve ended.
    """
    n = workspace.n_unknowns
    solution = workspace.get_vector("solution")
    if solver == "bicgstab":
        code, iterations, residual, notices = solve_bicgstab(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="bicgstab_vectors", shape=(9, n)),
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations),
        )
    else:
        code, iterations, residual, notices = solve_gmres(
            block=workspace.block,
            matrix=matrix,
            data=data,
            border=border,
            rhs=rhs,
            x=solution,
            work=workspace.get_array(name="gmres_vectors", shape=(3, n)),
            basis=workspace.get_array(name="gmres_basis", shape=(GMRES_RESTART + 1, n)),
            hessenberg=workspace.get_array(
                name="gmres_hessenberg", shape=(GMRES_RESTART + 1, GMRES_RESTART)
            ),
            rotations=workspace.get_array(name="gmres_rotations", shape=(4, GMRES_RESTART + 1)),
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations),
        )
    return KrylovResult(
        solution=solution,
        code=int(code),
        iterations=int(iterations),
        residual=float(residual),
        notices=int(notices),
    )
