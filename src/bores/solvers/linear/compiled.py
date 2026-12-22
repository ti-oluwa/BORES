"""Krylov solves with block ILU(0) written as compiled functions, for systems of 3x3 blocks."""

import numba
import numpy as np
import numpy.typing as npt
from scipy.sparse import bsr_array, bsr_matrix

from bores.solvers.linear.registry import factorize_block_ilu0_3x3, solve_block_ilu0_3x3
from bores.types import Integer, Number


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def multiply_blocks_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Writes the product of a block sparse row matrix of 3x3 blocks and `x` into `out`.

    :param indptr: Shape `(n_block_rows + 1,)` row pointers.
    :param indices: Shape `(n_blocks,)` block columns.
    :param data: Shape `(n_blocks, 3, 3)` the blocks.
    :param x: Shape `(3 * n_block_rows,)` the vector.
    :param out: Shape `(3 * n_block_rows,)` the product, written.
    """
    for row in range(indptr.shape[0] - 1):
        first = 0.0
        second = 0.0
        third = 0.0
        for entry in range(indptr[row], indptr[row + 1]):
            column = 3 * indices[entry]
            u = x[column]
            v = x[column + 1]
            w = x[column + 2]
            first += data[entry, 0, 0] * u + data[entry, 0, 1] * v + data[entry, 0, 2] * w
            second += data[entry, 1, 0] * u + data[entry, 1, 1] * v + data[entry, 1, 2] * w
            third += data[entry, 2, 0] * u + data[entry, 2, 1] * v + data[entry, 2, 2] * w
        out[3 * row] = first
        out[3 * row + 1] = second
        out[3 * row + 2] = third


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_bicgstab_block_ilu_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    rhs: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
) -> tuple[npt.NDArray, Integer]:
    """
    Solves `A x = rhs` by right-preconditioned BiCGSTAB with the block ILU(0) of `A`, for a matrix
    of 3x3 blocks.

    :param indptr: Row pointers of `A` as blocks, columns sorted within a row.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`, left unchanged.
    :param rhs: Shape `(3 * n_block_rows,)` right-hand side.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make.
    :returns: The solution and the iterations made, or `-1` iterations if the method broke down,
        went non-finite or did not reach the tolerance.
    """
    n = rhs.shape[0]
    factors = data.copy()
    inverses = np.zeros((n // 3, 3, 3))
    factorize_block_ilu0_3x3(
        indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses
    )

    x = np.zeros(n)
    r = rhs.copy()
    shadow = r.copy()
    p = np.zeros(n)
    v = np.zeros(n)
    y = np.empty(n)
    z = np.empty(n)
    t = np.empty(n)
    rho = 1.0
    alpha = 1.0
    omega = 1.0
    target = tolerance * np.sqrt((rhs * rhs).sum())
    if not np.isfinite(target):
        return x, -1
    if np.sqrt((r * r).sum()) <= target:
        return x, 0

    for iteration in range(maximum_iterations):
        new_rho = (shadow * r).sum()
        if new_rho == 0.0 or omega == 0.0 or not np.isfinite(new_rho):
            return x, -1

        beta = new_rho / rho * alpha / omega
        rho = new_rho
        for i in range(n):
            p[i] = r[i] + beta * (p[i] - omega * v[i])

        solve_block_ilu0_3x3(
            indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses, rhs=p, out=y
        )
        multiply_blocks_3x3(indptr=indptr, indices=indices, data=data, x=y, out=v)
        denominator = (shadow * v).sum()
        if denominator == 0.0 or not np.isfinite(denominator):
            return x, -1

        alpha = rho / denominator
        for i in range(n):
            r[i] -= alpha * v[i]

        solve_block_ilu0_3x3(
            indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses, rhs=r, out=z
        )
        multiply_blocks_3x3(indptr=indptr, indices=indices, data=data, x=z, out=t)
        t_dot_t = (t * t).sum()
        if t_dot_t == 0.0 or not np.isfinite(t_dot_t):
            return x, -1

        omega = (t * r).sum() / t_dot_t
        for i in range(n):
            x[i] += alpha * y[i] + omega * z[i]
            r[i] -= omega * t[i]

        norm = np.sqrt((r * r).sum())
        if not np.isfinite(norm):
            return x, -1
        if norm <= target:
            return x, iteration + 1
    return x, -1


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_preconditioned_operator(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    x: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
) -> None:
    """
    Writes `A M^-1 x` into `out`, where `M` is the block ILU(0) held in `factors` and `inverses`.

    :param indptr: Row pointers of `A` as blocks.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`.
    :param factors: The factored blocks.
    :param inverses: The inverted diagonal blocks of the factorization.
    :param x: The vector.
    :param out: The product, written.
    :param scratch: A work vector of the same size.
    """
    solve_block_ilu0_3x3(
        indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses, rhs=x, out=scratch
    )
    multiply_blocks_3x3(indptr=indptr, indices=indices, data=data, x=scratch, out=out)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def dot_product(a: npt.NDArray, b: npt.NDArray) -> Number:
    """Returns the dot product of two vectors."""
    total = 0.0
    for i in range(a.shape[0]):
        total += a[i] * b[i]
    return total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def arnoldi_least_squares(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    steps: Integer,
    tolerance: Number,
    projections: npt.NDArray,
    projection_count: Integer,
    augment_z: npt.NDArray,
    augment_w: npt.NDArray,
    augment_count: Integer,
    basis: npt.NDArray,
    hessenberg: npt.NDArray,
    coefficients: npt.NDArray,
    solution: npt.NDArray,
    scratch: npt.NDArray,
    work: npt.NDArray,
) -> Integer:
    """
    Runs the Arnoldi process on `A M^-1` from the unit vector `basis[0]` and solves the least
    squares problem `min |e1 - H y|` of its Hessenberg matrix `H`.

    The process is the one of GMRES, with the extra vectors of LGMRES in front of the Krylov ones
    (`augment_z`, with their products `augment_w`) and the projections of GCROT (`projections`,
    whose rows are orthonormal) taken out of every new vector.

    :param indptr: Row pointers of `A` as blocks.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`.
    :param factors: The factored blocks of the block ILU(0).
    :param inverses: The inverted diagonal blocks of the factorization.
    :param steps: The Krylov steps to make, on top of the augmentation vectors.
    :param tolerance: The residual of the least squares problem at which to stop.
    :param projections: Rows to project out, of which `projection_count` are used.
    :param projection_count: How many rows of `projections` are used.
    :param augment_z: Directions to try first, of which `augment_count` are used.
    :param augment_w: The products of the directions with `A M^-1`.
    :param augment_count: How many augmentation vectors are used.
    :param basis: Shape `(steps + augment_count + 1, n)` the orthonormal basis, written.
    :param hessenberg: Shape `(steps + augment_count + 1, steps + augment_count)` the Hessenberg
        matrix, written.
    :param coefficients: Shape `(projection_count, steps + augment_count)` the inner products with
        the projected rows, written.
    :param solution: The least squares solution `y`, written.
    :param scratch: A work vector.
    :param work: A work array of shape `(4, steps + augment_count + 1)`.
    :returns: The number of steps made, or `-1` if the process went non-finite.
    """
    total = steps + augment_count
    n = basis.shape[1]
    cosines = work[0]
    sines = work[1]
    rotated = work[2]
    column = work[3]
    rotated[:] = 0.0
    rotated[0] = 1.0
    hessenberg[:] = 0.0
    triangular = np.zeros((total + 1, total))
    w = np.empty(n)
    epsilon = np.finfo(np.float64).eps
    made = total
    for j in range(total):
        if j < augment_count:
            for i in range(n):
                w[i] = augment_w[j, i]
        else:
            # The Krylov steps start from the first vector again, after the augmentation ones
            source = 0 if j == augment_count else j
            apply_preconditioned_operator(
                indptr, indices, data, factors, inverses, basis[source], w, scratch
            )
        w_norm = np.sqrt(dot_product(w, w))
        for i in range(projection_count):
            alpha = dot_product(projections[i], w)
            coefficients[i, j] = alpha
            for k in range(n):
                w[k] -= alpha * projections[i, k]
        for i in range(j + 1):
            alpha = dot_product(basis[i], w)
            hessenberg[i, j] = alpha
            for k in range(n):
                w[k] -= alpha * basis[i, k]
        norm = np.sqrt(dot_product(w, w))
        hessenberg[j + 1, j] = norm
        if not np.isfinite(norm):
            return -1
        if norm > 0.0:
            for k in range(n):
                basis[j + 1, k] = w[k] / norm
        else:
            for k in range(n):
                basis[j + 1, k] = 0.0

        for i in range(j + 2):
            column[i] = hessenberg[i, j]
        for i in range(j):
            upper = cosines[i] * column[i] + sines[i] * column[i + 1]
            column[i + 1] = -sines[i] * column[i] + cosines[i] * column[i + 1]
            column[i] = upper
        radius = np.sqrt(column[j] * column[j] + column[j + 1] * column[j + 1])
        if radius == 0.0 or not np.isfinite(radius):
            return -1
        cosines[j] = column[j] / radius
        sines[j] = column[j + 1] / radius
        column[j] = radius
        column[j + 1] = 0.0
        for i in range(j + 1):
            triangular[i, j] = column[i]
        rotated[j + 1] = -sines[j] * rotated[j]
        rotated[j] = cosines[j] * rotated[j]
        if abs(rotated[j + 1]) < tolerance or not (norm > epsilon * w_norm):
            made = j + 1
            break

    for i in range(made - 1, -1, -1):
        total_i = rotated[i]
        for k in range(i + 1, made):
            total_i -= triangular[i, k] * solution[k]
        if triangular[i, i] == 0.0:
            return -1
        solution[i] = total_i / triangular[i, i]
    return made


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize_for_solve(
    indptr: npt.NDArray, indices: npt.NDArray, data: npt.NDArray
) -> tuple[npt.NDArray, npt.NDArray]:
    """Returns the factored blocks and the inverted diagonal blocks of the block ILU(0) of `A`."""
    factors = data.copy()
    inverses = np.zeros((indptr.shape[0] - 1, 3, 3))
    factorize_block_ilu0_3x3(
        indptr=indptr, indices=indices, data=factors, diagonal_inverse=inverses
    )
    return factors, inverses


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def combine_directions(
    coefficients: npt.NDArray,
    count: Integer,
    augment_z: npt.NDArray,
    augment_count: Integer,
    basis: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """Writes `sum_j coefficients[j] z_j` into `out`, with the augmentation vectors first."""
    out[:] = 0.0
    for j in range(count):
        source = 0 if j == augment_count else j
        for i in range(out.shape[0]):
            if j < augment_count:
                out[i] += coefficients[j] * augment_z[j, i]
            else:
                out[i] += coefficients[j] * basis[source, i]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def combine_basis(
    hessenberg: npt.NDArray,
    solution: npt.NDArray,
    count: Integer,
    basis: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """Writes `V H y`, the product of the operator with the combined directions, into `out`."""
    out[:] = 0.0
    for row in range(count + 1):
        weight = 0.0
        for j in range(count):
            weight += hessenberg[row, j] * solution[j]
        for i in range(out.shape[0]):
            out[i] += weight * basis[row, i]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_krylov_block_ilu_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    rhs: npt.NDArray,
    method: Integer,
    tolerance: Number,
    maximum_iterations: Integer,
    inner_steps: Integer,
    recycled: Integer,
) -> tuple[npt.NDArray, Integer]:
    """
    Solves `A x = rhs` by restarted GMRES (`method` 0), LGMRES (1) or GCROT(m, k) (2), with the
    block ILU(0) of `A` as a right preconditioner, for a matrix of 3x3 blocks.

    :param indptr: Row pointers of `A` as blocks, columns sorted within a row.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`, left unchanged.
    :param rhs: Shape `(3 * n_block_rows,)` right-hand side.
    :param method: 0 for GMRES, 1 for LGMRES, 2 for GCROT.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most restart cycles to make.
    :param inner_steps: The Krylov steps of a cycle (`restart`, `inner_m`, `m`).
    :param recycled: The vectors LGMRES carries or GCROT keeps (`outer_k`, `k`), ignored by GMRES.
    :returns: The solution and the Krylov steps made, or `-1` steps if the method broke down,
        went non-finite or did not reach the tolerance.
    """
    n = rhs.shape[0]
    factors, inverses = factorize_for_solve(indptr, indices, data)
    capacity = recycled if method > 0 else 0
    total = inner_steps + capacity
    basis = np.zeros((total + 1, n))
    hessenberg = np.zeros((total + 1, total))
    coefficients = np.zeros((max(capacity, 1), total))
    solution = np.zeros(total)
    work = np.zeros((4, total + 1))
    scratch = np.empty(n)
    # LGMRES: the directions and their products. GCROT: the orthonormal vectors C and the U
    # that `A M^-1 U = C` for.
    z_store = np.zeros((max(capacity, 1), n))
    w_store = np.zeros((max(capacity, 1), n))
    direction = np.empty(n)
    product = np.empty(n)
    u = np.zeros(n)
    r = rhs.copy()
    target = tolerance * np.sqrt(dot_product(rhs, rhs))
    x = np.zeros(n)
    steps_made = 0
    if not np.isfinite(target):
        return x, -1
    held = 0
    for cycle in range(maximum_iterations + 1):
        # GCROT updates its residual along the way and recomputes it only to confirm a finish
        beta = np.sqrt(dot_product(r, r))
        if cycle > 0 and (method != 2 or beta <= target):
            apply_preconditioned_operator(
                indptr, indices, data, factors, inverses, u, product, scratch
            )
            for i in range(n):
                r[i] = rhs[i] - product[i]
            beta = np.sqrt(dot_product(r, r))
        if not np.isfinite(beta):
            return x, -1
        if beta <= target:
            solve_block_ilu0_3x3(
                indptr=indptr,
                indices=indices,
                data=factors,
                diagonal_inverse=inverses,
                rhs=u,
                out=x,
            )
            return x, steps_made
        if cycle == maximum_iterations:
            break
        for i in range(n):
            basis[0, i] = r[i] / beta

        if method == 2:
            steps = inner_steps + max(capacity - held, 0)
            made = arnoldi_least_squares(
                indptr,
                indices,
                data,
                factors,
                inverses,
                steps,
                target / beta,
                z_store,
                held,
                z_store,
                w_store,
                0,
                basis,
                hessenberg,
                coefficients,
                solution,
                scratch,
                work,
            )
            augmented = 0
        else:
            made = arnoldi_least_squares(
                indptr,
                indices,
                data,
                factors,
                inverses,
                inner_steps,
                target / beta,
                z_store,
                0,
                z_store,
                w_store,
                held if method == 1 else 0,
                basis,
                hessenberg,
                coefficients,
                solution,
                scratch,
                work,
            )
            augmented = held if method == 1 else 0
        if made < 0:
            return x, -1
        steps_made += made
        for j in range(made):
            solution[j] *= beta

        combine_directions(solution, made, z_store, augmented, basis, direction)
        if method == 0:
            for i in range(n):
                u[i] += direction[i]
        elif method == 1:
            for i in range(n):
                u[i] += direction[i]
            combine_basis(hessenberg, solution, made, basis, product)
            norm = np.sqrt(dot_product(direction, direction))
            if norm > 0.0 and np.isfinite(norm):
                if held == capacity:
                    for k in range(capacity - 1):
                        z_store[k] = z_store[k + 1]
                        w_store[k] = w_store[k + 1]
                    held -= 1
                for i in range(n):
                    z_store[held, i] = direction[i] / norm
                    w_store[held, i] = product[i] / norm
                held += 1
        else:
            for row in range(held):
                weight = 0.0
                for j in range(made):
                    weight += coefficients[row, j] * solution[j]
                for i in range(n):
                    direction[i] -= weight * w_store[row, i]
            combine_basis(hessenberg, solution, made, basis, product)
            norm = np.sqrt(dot_product(product, product))
            if norm == 0.0 or not np.isfinite(norm):
                continue
            gamma = dot_product(product, r) / norm
            for i in range(n):
                r[i] -= gamma * product[i] / norm
                u[i] += gamma * direction[i] / norm
            if held >= capacity and held > 0:
                for k in range(capacity - 1):
                    z_store[k] = z_store[k + 1]
                    w_store[k] = w_store[k + 1]
                held = capacity - 1
            for i in range(n):
                z_store[held, i] = product[i] / norm
                w_store[held, i] = direction[i] / norm
            held += 1
    return x, -1


KRYLOV_METHODS = {"gmres": 0, "lgmres": 1, "gcrotmk": 2}
"""The method number `solve_krylov_block_ilu_3x3` takes for each compiled solver."""

KRYLOV_SETTINGS = {"gmres": (30, 0), "lgmres": (30, 3), "gcrotmk": (20, 20)}
"""The Krylov steps of a cycle and the vectors recycled between cycles, for each solver."""


def solve_compiled_system(
    *,
    blocked: bsr_array | bsr_matrix,
    rhs: npt.NDArray,
    solver: str,
    tolerance: Number,
    maximum_iterations: Integer,
) -> npt.NDArray | None:
    """
    Solves a system of 3x3 blocks with a compiled Krylov solver and block ILU(0).

    :param blocked: The matrix as blocks of three. Its column indices are sorted in place.
    :param rhs: Shape `(blocked.shape[0],)` right-hand side.
    :param solver: `"bicgstab"`, `"gmres"`, `"lgmres"` or `"gcrotmk"`.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make: of BiCGSTAB, or restart cycles of the
        others.
    :returns: The solution, or `None` if the solve broke down or did not converge, which the caller
        should then solve another way.
    """
    blocked.sort_indices()
    indptr = blocked.indptr.astype(np.int64)
    indices = blocked.indices.astype(np.int64)
    data = np.ascontiguousarray(blocked.data, dtype=np.float64)
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)
    if solver == "bicgstab":
        solution, iterations = solve_bicgstab_block_ilu_3x3(
            indptr=indptr,
            indices=indices,
            data=data,
            rhs=rhs,
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations),
        )
    else:
        inner_steps, recycled = KRYLOV_SETTINGS[solver]
        solution, iterations = solve_krylov_block_ilu_3x3(
            indptr=indptr,
            indices=indices,
            data=data,
            rhs=rhs,
            method=KRYLOV_METHODS[solver],
            tolerance=float(tolerance),
            maximum_iterations=int(maximum_iterations),
            inner_steps=inner_steps,
            recycled=recycled,
        )
    if iterations < 0 or not np.all(np.isfinite(solution)):
        return None
    return solution
