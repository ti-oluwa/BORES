"""Krylov solves with block ILU(0) written as compiled functions, for systems of 3x3 blocks."""

import typing

import numba
import numpy as np
import numpy.typing as npt
from scipy.sparse import bsr_array, bsr_matrix, csr_array

from bores.solvers.linear.blocks import (
    PARALLEL_BLOCK_ROWS,
    factorize_block_ilu0_3x3,
    multiply_blocks,
    solve_block_ilu0_3x3,
)
from bores.types import Boolean, Integer, Number


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def dot_product(a: npt.NDArray, b: npt.NDArray) -> Number:
    """Returns the dot product of two vectors."""
    total = 0.0
    for i in range(a.shape[0]):
        total += a[i] * b[i]
    return total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def add_low_rank_product(border: tuple, x: npt.NDArray, out: npt.NDArray) -> None:
    """
    Adds `U (Λ (V^T x))`, the coupling of the border, to `out`. Nothing happens without terms.

    :param border: The arrays of the border (`build_border`).
    :param x: The vector.
    :param out: The vector to add to.
    """
    rate_derivatives = border[6]
    terms = rate_derivatives.shape[0]
    if terms == 0:
        return

    coefficients = np.empty(terms)
    transpose_indptr, transpose_indices, transpose_data = border[3], border[4], border[5]
    for k in range(terms):
        total = 0.0
        for entry in range(transpose_indptr[k], transpose_indptr[k + 1]):
            total += transpose_data[entry] * x[transpose_indices[entry]]
        coefficients[k] = rate_derivatives[k] * total

    u_indptr, u_indices, u_data = border[0], border[1], border[2]
    for row in range(u_indptr.shape[0] - 1):
        total = 0.0
        for entry in range(u_indptr[row], u_indptr[row + 1]):
            total += u_data[entry] * coefficients[u_indices[entry]]
        out[row] += total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_system(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    border: tuple,
    x: npt.NDArray,
    out: npt.NDArray,
    parallel: Boolean,
) -> None:
    """
    Writes the system's product with `x` into `out`: the blocks, and the border's low-rank
    coupling `U (Λ (V^T x))` on top of them.

    :param indptr: Row pointers of the blocks.
    :param indices: Block columns of the blocks.
    :param data: Shape `(n_blocks, 3, 3)` the blocks.
    :param border: The arrays of the border (`build_border`).
    :param x: The vector.
    :param out: The product, written.
    :param parallel: Whether the block product runs on all the numba threads.
    """
    multiply_blocks(
        indptr=indptr,
        indices=indices,
        data=data,
        x=x,
        out=out,
        parallel=parallel,
    )
    add_low_rank_product(border=border, x=x, out=out)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_preconditioner(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    border: tuple,
    rhs: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """
    Writes `M^-1 rhs - Y S^-1 V^T M^-1 rhs` into `out`: the block ILU(0) `M` of the blocks with
    the Woodbury correction of the border. Without terms it is the block ILU(0) alone.

    :param indptr: Row pointers of the factored blocks.
    :param indices: Block columns of the factored blocks.
    :param factors: The factored blocks.
    :param inverses: The inverted diagonal blocks of the factorization.
    :param border: The arrays of the border (`build_border`).
    :param rhs: The vector.
    :param out: The result, written.
    """
    solve_block_ilu0_3x3(
        indptr=indptr,
        indices=indices,
        data=factors,
        diagonal_inverse=inverses,
        rhs=rhs,
        out=out,
    )
    terms = border[6].shape[0]
    if terms == 0:
        return

    transpose_indptr, transpose_indices, transpose_data = border[3], border[4], border[5]
    y_rows, schur_inverse = border[7], border[8]
    projected = np.empty(terms)
    for k in range(terms):
        total = 0.0
        for entry in range(transpose_indptr[k], transpose_indptr[k + 1]):
            total += transpose_data[entry] * out[transpose_indices[entry]]
        projected[k] = total

    for k in range(terms):
        weight = 0.0
        for j in range(terms):
            weight += schur_inverse[k, j] * projected[j]
        for i in range(out.shape[0]):
            out[i] -= weight * y_rows[k, i]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def solve_bicgstab_block_ilu_3x3(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    border: tuple,
    rhs: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
    parallel: Boolean,
) -> tuple[npt.NDArray, Integer]:
    """
    Solves `(A + U Λ V^T) x = rhs` by right-preconditioned BiCGSTAB with a block ILU(0) of `A`
    and the Woodbury correction of the low-rank term, for a matrix of 3x3 blocks. Without terms in
    `border` it is `A x = rhs`.

    :param indptr: Row pointers of `A` as blocks, columns sorted within a row.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`, left unchanged.
    :param factors: The factored blocks of the preconditioner (`factorize_for_solve`), which may
        come from an earlier matrix.
    :param inverses: The inverted diagonal blocks of the preconditioner.
    :param border: The arrays of the low-rank coupling (`build_border`), empty for none.
    :param rhs: Shape `(3 * n_block_rows,)` right-hand side.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make.
    :param parallel: Whether the products run on all the numba threads.
    :returns: The solution and the iterations made, or `-1` iterations if the method broke down,
        went non-finite or did not reach the tolerance.
    """
    n = rhs.shape[0]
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
    target = tolerance * np.sqrt(dot_product(rhs, rhs))
    if not np.isfinite(target):
        return x, -1
    if np.sqrt(dot_product(r, r)) <= target:
        return x, 0

    for iteration in range(maximum_iterations):
        new_rho = dot_product(shadow, r)
        if new_rho == 0.0 or omega == 0.0 or not np.isfinite(new_rho):
            return x, -1

        beta = new_rho / rho * alpha / omega
        rho = new_rho
        for i in range(n):
            p[i] = r[i] + beta * (p[i] - omega * v[i])

        apply_preconditioner(
            indptr=indptr,
            indices=indices,
            factors=factors,
            inverses=inverses,
            border=border,
            rhs=p,
            out=y,
        )
        apply_system(
            indptr=indptr,
            indices=indices,
            data=data,
            border=border,
            x=y,
            out=v,
            parallel=parallel,
        )
        denominator = dot_product(shadow, v)
        if denominator == 0.0 or not np.isfinite(denominator):
            return x, -1

        alpha = rho / denominator
        for i in range(n):
            r[i] -= alpha * v[i]

        apply_preconditioner(
            indptr=indptr,
            indices=indices,
            factors=factors,
            inverses=inverses,
            border=border,
            rhs=r,
            out=z,
        )
        apply_system(
            indptr=indptr,
            indices=indices,
            data=data,
            border=border,
            x=z,
            out=t,
            parallel=parallel,
        )
        t_dot_t = dot_product(t, t)
        if t_dot_t == 0.0 or not np.isfinite(t_dot_t):
            return x, -1

        omega = dot_product(t, r) / t_dot_t
        for i in range(n):
            x[i] += alpha * y[i] + omega * z[i]
            r[i] -= omega * t[i]

        norm = np.sqrt(dot_product(r, r))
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
    border: tuple,
    x: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    parallel: Boolean,
) -> None:
    """
    Writes `A M^-1 x` into `out`, where `M` is the block ILU(0) held in `factors` and `inverses`.

    :param indptr: Row pointers of `A` as blocks.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`.
    :param factors: The factored blocks.
    :param inverses: The inverted diagonal blocks of the factorization.
    :param border: The arrays of the low-rank coupling (`build_border`), empty for none.
    :param x: The vector.
    :param out: The product, written.
    :param scratch: A work vector of the same size.
    :param parallel: Whether the product runs on all the numba threads.
    """
    apply_preconditioner(
        indptr=indptr,
        indices=indices,
        factors=factors,
        inverses=inverses,
        border=border,
        rhs=x,
        out=scratch,
    )
    apply_system(
        indptr=indptr,
        indices=indices,
        data=data,
        border=border,
        x=scratch,
        out=out,
        parallel=parallel,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def arnoldi_least_squares(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    data: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    border: tuple,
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
    parallel: Boolean,
) -> Integer:
    """
    Runs the Arnoldi process on `A M^-1` from the unit vector `basis[0]` and solves the least
    squares problem `min |e1 - H y|` of its Hessenberg matrix `H`.

    The process is the one of GMRES, with the extra vectors of LGMRES in front of the Krylov ones
    (their products with the operator are `augment_w`) and the projections of GCROT (`projections`,
    whose rows are orthonormal) taken out of every new vector.

    :param indptr: Row pointers of `A` as blocks.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`.
    :param factors: The factored blocks of the block ILU(0).
    :param inverses: The inverted diagonal blocks of the factorization.
    :param border: The arrays of the low-rank coupling (`build_border`), empty for none.
    :param steps: The Krylov steps to make, on top of the augmentation vectors.
    :param tolerance: The residual of the least squares problem at which to stop.
    :param projections: Rows to project out, of which `projection_count` are used.
    :param projection_count: How many rows of `projections` are used.
    :param augment_z: Directions to try first, of which `augment_count` are used.
    :param augment_w: The products with `A M^-1` of the directions to try first.
    :param augment_count: How many augmentation vectors are used.
    :param basis: Shape `(steps + augment_count + 1, n)` the orthonormal basis, written.
    :param hessenberg: Shape `(steps + augment_count + 1, steps + augment_count)` the Hessenberg
        matrix, written.
    :param coefficients: Shape `(projection_count, steps + augment_count)` the inner products with
        the projected rows, written.
    :param solution: The least squares solution `y`, written.
    :param scratch: A work vector.
    :param work: A work array of shape `(4, steps + augment_count + 1)`.
    :param parallel: Whether the products run on all the numba threads.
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
                indptr=indptr,
                indices=indices,
                data=data,
                factors=factors,
                inverses=inverses,
                border=border,
                x=basis[source],
                out=w,
                scratch=scratch,
                parallel=parallel,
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
        indptr=indptr,
        indices=indices,
        data=factors,
        diagonal_inverse=inverses,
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
    factors: npt.NDArray,
    inverses: npt.NDArray,
    border: tuple,
    rhs: npt.NDArray,
    method: Integer,
    tolerance: Number,
    maximum_iterations: Integer,
    inner_steps: Integer,
    recycled: Integer,
    parallel: Boolean,
) -> tuple[npt.NDArray, Integer]:
    """
    Solves `(A + U Λ V^T) x = rhs` by restarted GMRES (`method` 0), LGMRES (1) or GCROT(m, k)
    (2), with the block ILU(0) of `A` and the Woodbury correction of the low-rank term as a right
    preconditioner, for a matrix of 3x3 blocks. Without terms in `border` it is `A x = rhs`.

    :param indptr: Row pointers of `A` as blocks, columns sorted within a row.
    :param indices: Block columns of `A`.
    :param data: Shape `(n_blocks, 3, 3)` the blocks of `A`, left unchanged.
    :param factors: The factored blocks of the preconditioner (`factorize_for_solve`), which may
        come from an earlier matrix.
    :param inverses: The inverted diagonal blocks of the preconditioner.
    :param border: The arrays of the low-rank coupling (`build_border`), empty for none.
    :param rhs: Shape `(3 * n_block_rows,)` right-hand side.
    :param method: 0 for GMRES, 1 for LGMRES, 2 for GCROT.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most restart cycles to make.
    :param inner_steps: The Krylov steps of a cycle (`restart`, `inner_m`, `m`).
    :param recycled: The vectors LGMRES carries or GCROT keeps (`outer_k`, `k`), ignored by GMRES.
    :param parallel: Whether the products run on all the numba threads.
    :returns: The solution and the Krylov steps made, or `-1` steps if the method broke down,
        went non-finite or did not reach the tolerance.
    """
    n = rhs.shape[0]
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
                indptr=indptr,
                indices=indices,
                data=data,
                factors=factors,
                inverses=inverses,
                border=border,
                x=u,
                out=product,
                scratch=scratch,
                parallel=parallel,
            )
            for i in range(n):
                r[i] = rhs[i] - product[i]
            beta = np.sqrt(dot_product(r, r))

        if not np.isfinite(beta):
            return x, -1
        if beta <= target:
            apply_preconditioner(
                indptr=indptr,
                indices=indices,
                factors=factors,
                inverses=inverses,
                border=border,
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
                indptr=indptr,
                indices=indices,
                data=data,
                factors=factors,
                inverses=inverses,
                border=border,
                steps=steps,
                tolerance=target / beta,
                projections=z_store,
                projection_count=held,
                augment_z=z_store,
                augment_w=w_store,
                augment_count=0,
                basis=basis,
                hessenberg=hessenberg,
                coefficients=coefficients,
                solution=solution,
                scratch=scratch,
                work=work,
                parallel=parallel,
            )
            augmented = 0
        else:
            augmented = held if method == 1 else 0
            made = arnoldi_least_squares(
                indptr=indptr,
                indices=indices,
                data=data,
                factors=factors,
                inverses=inverses,
                border=border,
                steps=inner_steps,
                tolerance=target / beta,
                projections=z_store,
                projection_count=0,
                augment_z=z_store,
                augment_w=w_store,
                augment_count=augmented,
                basis=basis,
                hessenberg=hessenberg,
                coefficients=coefficients,
                solution=solution,
                scratch=scratch,
                work=work,
                parallel=parallel,
            )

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


class BlockFactorization(typing.NamedTuple):
    """A block ILU(0) of a matrix of 3x3 blocks, as the compiled solvers apply it."""

    factors: npt.NDArray
    """Shape `(n_blocks, 3, 3)`. The factored blocks."""

    inverses: npt.NDArray
    """Shape `(n_block_rows, 3, 3)`. The inverted diagonal blocks."""


class LowRankUpdate(typing.NamedTuple):
    """A low-rank term `U Λ V^T` added to the blocks of a compiled solve."""

    u: csr_array
    """Shape `(n, m)`. Where each term enters the equations."""

    v: csr_array
    """Shape `(n, m)`. What each term reads of the unknowns."""

    rate_derivatives: npt.NDArray
    """Shape `(m,)`. The `Λ` of each term."""


def build_border(
    *,
    update: LowRankUpdate | None,
    size: Integer,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factorization: BlockFactorization,
) -> tuple | None:
    """
    Builds the arrays the kernels read for a low-rank term: `U` and `V^T` as sparse rows, `Λ`,
    `Y = M^-1 U` (one block ILU solve for each term) and the inverse of `S = Λ^-1 + V^T Y`.
    The correction follows the factorization it is given, so a reused one is as correct as a
    fresh one.

    :param update: The low-rank term, `None` for none.
    :param size: The number of unknowns.
    :param indptr: Row pointers of the factored blocks.
    :param indices: Block columns of the factored blocks.
    :param factorization: The block ILU(0) the solve preconditions with.
    :returns: The nine arrays (`U` row pointers, indices and values, `V^T` row pointers, indices
        and values, `Λ`, `Y` as `(m, n)` and `S^-1`), empty without terms, or `None` if `S` is
        singular or not finite, which the caller solves another way.
    """
    if update is None:
        terms = 0
        u = csr_array((size, 0))
        v_transpose = csr_array((0, size))
        rates = np.zeros(0)
    else:
        u = csr_array(update.u)
        v_transpose = csr_array(update.v.T)
        rates = np.ascontiguousarray(update.rate_derivatives, dtype=np.float64)
        terms = rates.shape[0]
    u.sort_indices()
    v_transpose.sort_indices()

    y_rows = np.zeros((terms, size))
    schur_inverse = np.zeros((terms, terms))
    if terms:
        dense_u = u.toarray()
        for k in range(terms):
            solve_block_ilu0_3x3(
                indptr=indptr,
                indices=indices,
                data=factorization.factors,
                diagonal_inverse=factorization.inverses,
                rhs=np.ascontiguousarray(dense_u[:, k]),
                out=y_rows[k],
            )
        schur = np.diag(1.0 / rates) + v_transpose @ y_rows.T
        if not np.all(np.isfinite(schur)) or np.linalg.cond(schur) > 1.0 / np.finfo(float).eps:
            return None
        schur_inverse = np.linalg.inv(schur)
        if not np.all(np.isfinite(schur_inverse)):
            return None

    return (
        u.indptr.astype(np.int64),
        u.indices.astype(np.int64),
        np.ascontiguousarray(u.data, dtype=np.float64),
        v_transpose.indptr.astype(np.int64),
        v_transpose.indices.astype(np.int64),
        np.ascontiguousarray(v_transpose.data, dtype=np.float64),
        rates,
        y_rows,
        np.ascontiguousarray(schur_inverse),
    )


class KrylovSolution(typing.NamedTuple):
    """What a compiled Krylov solve returns."""

    solution: npt.NDArray
    """Shape `(blocked.shape[0],)`. The solution."""

    iterations: Integer
    """Iterations of BiCGSTAB, or restart cycles of the other solvers' Krylov steps."""

    residual_norm: Number
    """`|A x - rhs|` relative to `|rhs|`, computed from the solution and not recurred."""

    factorization: BlockFactorization
    """The preconditioner the solve used, for a later solve to reuse."""


def solve_system(
    *,
    blocked: bsr_array | bsr_matrix,
    rhs: npt.NDArray,
    solver: str,
    tolerance: Number,
    maximum_iterations: Integer,
    factorization: BlockFactorization | None = None,
    update: LowRankUpdate | None = None,
) -> KrylovSolution | None:
    """
    Solves a system of 3x3 blocks, with a low-rank term if given, with a compiled Krylov solver
    and block ILU(0).

    :param blocked: The matrix as blocks of three. Its column indices are sorted in place.
    :param rhs: Shape `(blocked.shape[0],)` right-hand side.
    :param solver: `"bicgstab"`, `"gmres"`, `"lgmres"` or `"gcrotmk"`.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations to make: of BiCGSTAB, or restart cycles of the
        others.
    :param factorization: A block ILU(0) to precondition with, which may be of an earlier matrix
        of the same pattern. The matrix is factored when it is `None`.
    :param update: A low-rank term `U Λ V^T` to add to the blocks: the system solved is
        `(A + U Λ V^T) x = rhs`. The block ILU(0) is of `A`, and the Woodbury correction of the
        term is rebuilt on every call, from the factorization in use.
    :returns: The solution, or `None` if the solve broke down or did not converge, which the caller
        should then solve another way.
    """
    blocked.sort_indices()
    indptr = blocked.indptr.astype(np.int64)
    indices = blocked.indices.astype(np.int64)
    data = np.ascontiguousarray(blocked.data, dtype=np.float64)
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)
    parallel = indptr.shape[0] > PARALLEL_BLOCK_ROWS and numba.get_num_threads() > 1
    if factorization is None:
        factorization = BlockFactorization(
            *factorize_for_solve(indptr=indptr, indices=indices, data=data)
        )

    factors, inverses = factorization
    border = build_border(
        update=update,
        size=rhs.shape[0],
        indptr=indptr,
        indices=indices,
        factorization=factorization,
    )
    if border is None:
        return None

    if solver == "bicgstab":
        solution, iterations = solve_bicgstab_block_ilu_3x3(
            indptr=indptr,
            indices=indices,
            data=data,
            factors=factors,
            inverses=inverses,
            border=border,
            rhs=rhs,
            tolerance=tolerance,
            maximum_iterations=maximum_iterations,
            parallel=parallel,
        )
    else:
        inner_steps, recycled = KRYLOV_SETTINGS[solver]
        solution, iterations = solve_krylov_block_ilu_3x3(
            indptr=indptr,
            indices=indices,
            data=data,
            factors=factors,
            inverses=inverses,
            border=border,
            rhs=rhs,
            method=KRYLOV_METHODS[solver],
            tolerance=tolerance,
            maximum_iterations=maximum_iterations,
            inner_steps=inner_steps,
            recycled=recycled,
            parallel=parallel,
        )
    if iterations < 0 or not np.all(np.isfinite(solution)):
        return None

    applied = np.empty_like(solution)
    multiply_blocks(
        indptr=indptr,
        indices=indices,
        data=data,
        x=solution,
        out=applied,
        parallel=parallel,
    )
    if update is not None:
        applied += update.u @ (update.rate_derivatives * (update.v.T @ solution))
    norm = np.linalg.norm(rhs)
    residual_norm = np.linalg.norm(applied - rhs) / norm if norm > 0.0 else 0.0
    return KrylovSolution(
        solution=solution,
        iterations=iterations,
        residual_norm=residual_norm,
        factorization=factorization,
    )
