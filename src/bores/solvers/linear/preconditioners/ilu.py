"""
Block ILU(0): the incomplete factorization of a block matrix that keeps the matrix's own pattern, and
the forward and backward sweeps that apply it.

The rows are cut into domains. Each domain is factored and swept on its own, and a coupling to a row
of another domain is dropped, so the domains run in parallel and a result does not depend on the
number of threads, only on the cut. One domain is plain ILU(0).

References:
    Meijerink, J. A. and van der Vorst, H. A. (1977). An iterative solution method for linear
        systems of which the coefficient matrix is a symmetric M-matrix. Mathematics of Computation
        31(137), 148-162.

Block form: the factorization works on the blocks of the matrix and keeps its pattern. The domain
decomposition (a coupling to a row of another domain is dropped) is BORES's own way to run the
sweeps in parallel, and it changes the preconditioner from plain ILU(0) when more than one domain
is used.
"""

import numba
import numpy as np
import numpy.typing as npt

from bores.solvers.linear.atomics import (
    STRIDE,
    fetch_add,
    load_acquire,
    pause,
    store_release,
)
from bores.solvers.linear.dense import invert_block
from bores.solvers.linear.preconditioners.schedule import SweepSchedule
from bores.types import Integer

__all__ = [
    "apply_ilu0",
    "build_single_domain",
    "factorize_ilu0",
    "factorize_ilu0_scheduled",
]

SWEEP_NUMBER = 0
"""Where the number of the sweep is in `SweepSchedule.counters`."""

FORWARD_TAKEN = STRIDE
"""Where the count of chunks handed out going forward is."""

BACKWARD_TAKEN = 2 * STRIDE
"""Where the count of chunks handed out going backward is."""


def build_single_domain(*, n_rows: Integer) -> npt.NDArray[np.int32]:
    """
    The domains of a matrix that is not split.

    :param n_rows: The block rows.
    :returns: `[0, n_rows]`.
    """
    return np.array([0, int(n_rows)], dtype=np.int32)


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def multiply_in_place(
    block: tuple,
    factors: npt.NDArray,
    entry: Integer,
    inverses: npt.NDArray,
    row: Integer,
    scratch: npt.NDArray,
) -> None:
    """
    Replaces `factors[entry]` by `factors[entry] @ inverses[row]`.

    :param block: The block size tag.
    :param factors: Shape `(n_blocks, b, b)`.
    :param entry: The block to replace.
    :param inverses: Shape `(n_rows, b, b)`.
    :param row: The inverse to multiply by.
    :param scratch: A work vector of `b` values.
    """
    size = len(block)
    if size == 3:
        for a in range(3):
            f0 = factors[entry, a, 0]
            f1 = factors[entry, a, 1]
            f2 = factors[entry, a, 2]
            for c in range(3):
                factors[entry, a, c] = (
                    f0 * inverses[row, 0, c] + f1 * inverses[row, 1, c] + f2 * inverses[row, 2, c]
                )
        return

    for a in range(size):
        for c in range(size):
            total = 0.0
            for m in range(size):
                total += factors[entry, a, m] * inverses[row, m, c]
            scratch[c] = total

        for c in range(size):
            factors[entry, a, c] = scratch[c]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def subtract_product(
    block: tuple, factors: npt.NDArray, target: Integer, left: Integer, right: Integer
) -> None:
    """
    Subtracts `factors[left] @ factors[right]` from `factors[target]`. The three are different
    blocks.

    :param block: The block size tag.
    :param factors: Shape `(n_blocks, b, b)`.
    :param target: The block to change.
    :param left: The left factor.
    :param right: The right factor.
    """
    size = len(block)
    if size == 3:
        for a in range(3):
            l0 = factors[left, a, 0]
            l1 = factors[left, a, 1]
            l2 = factors[left, a, 2]
            for c in range(3):
                factors[target, a, c] -= (
                    l0 * factors[right, 0, c]
                    + l1 * factors[right, 1, c]
                    + l2 * factors[right, 2, c]
                )
        return

    for a in range(size):
        for c in range(size):
            total = 0.0
            for m in range(size):
                total += factors[left, a, m] * factors[right, m, c]
            factors[target, a, c] -= total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    markers: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> Integer:
    """
    Factors the rows `start` to `stop` as a matrix of their own: couplings to other rows are left
    out.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param factors: Shape `(n_blocks, b, b)`, written for the rows of the range: the blocks of `L`
        below the diagonal and of `U` above it.
    :param inverses: Shape `(n_rows, b, b)`, written for the rows of the range: the inverse of each
        diagonal block of `U`.
    :param markers: Shape `(n_rows,)`, work space, written at the columns of the range.
    :param scratch: A work vector of `b` values.
    :param start: The first row.
    :param stop: One past the last row.
    :returns: The first row whose diagonal block could not be inverted, `-1` if none.
    """
    size = len(block)
    first = -1
    for row in range(start, stop):
        row_start = indptr[row]
        row_stop = indptr[row + 1]
        for entry in range(row_start, row_stop):
            for a in range(size):
                for c in range(size):
                    factors[entry, a, c] = values[entry, a, c]
            column = indices[entry]
            if column >= start and column < stop:
                markers[column] = entry

        for entry in range(row_start, row_stop):
            k = indices[entry]
            if k >= row:
                break
            if k < start:
                continue

            multiply_in_place(
                block=block,
                factors=factors,
                entry=entry,
                inverses=inverses,
                row=k,
                scratch=scratch,
            )
            for upper in range(indptr[k + 1] - 1, indptr[k] - 1, -1):
                j = indices[upper]
                if j <= k:
                    break
                if j >= stop:
                    continue

                target = markers[j]
                if target < row_start or target >= row_stop or indices[target] != j:
                    continue
                subtract_product(
                    block=block,
                    factors=factors,
                    target=target,  # type: ignore[arg-type]
                    left=entry,
                    right=upper,
                )

        failed = invert_block(
            block=block,
            source=factors,
            source_index=diagonal_slots[row],
            out=inverses,
            out_index=row,
            pivots=scratch,
        )
        if failed != 0 and first < 0:
            first = row
    return first


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def factorize_ilu0(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    markers: npt.NDArray,
    scratch: npt.NDArray,
    domains: npt.NDArray,
    failures: npt.NDArray,
) -> None:
    """
    Factors a block matrix, each domain on its own.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param factors: Shape `(n_blocks, b, b)`, written.
    :param inverses: Shape `(n_rows, b, b)`, written: the inverse of each diagonal block of `U`.
    :param markers: Shape `(n_rows,)`, work space.
    :param scratch: Shape `(n_domains, b)`, work space.
    :param domains: The row where each domain starts, then the row count. One domain runs on the
        calling thread.
    :param failures: Shape `(n_domains,)`, written with the first row of the domain whose diagonal
        block could not be inverted, `-1` if none. Such a block is replaced by the identity.
    """
    if domains.shape[0] == 2:
        failures[0] = factorize_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            diagonal_slots=diagonal_slots,
            factors=factors,
            inverses=inverses,
            markers=markers,
            scratch=scratch[0],
            start=domains[0],
            stop=domains[1],
        )
        return

    for q in numba.prange(domains.shape[0] - 1):
        failures[q] = factorize_range(
            block=block,
            indptr=indptr,
            indices=indices,
            values=values,
            diagonal_slots=diagonal_slots,
            factors=factors,
            inverses=inverses,
            markers=markers,
            scratch=scratch[q],
            start=domains[q],
            stop=domains[q + 1],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def sweep_forward(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    start: Integer,
    stop: Integer,
    low: Integer,
) -> None:
    """
    The forward sweep with `L` over the rows `start` to `stop`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param factors: Shape `(n_blocks, b, b)`, the factors.
    :param rhs: The vector.
    :param out: The result, written for the rows of the range. It may not be `rhs`.
    :param start: The first row.
    :param stop: One past the last row.
    :param low: Couplings to rows before this one are left out.
    """
    size = len(block)
    if size == 3:
        for row in range(start, stop):
            base = 3 * row
            f0 = rhs[base]
            f1 = rhs[base + 1]
            f2 = rhs[base + 2]
            for entry in range(indptr[row], indptr[row + 1]):
                k = indices[entry]
                if k >= row:
                    break
                if k < low:
                    continue

                column_base = 3 * k
                u = out[column_base]
                v = out[column_base + 1]
                w = out[column_base + 2]
                f0 -= (
                    factors[entry, 0, 0] * u + factors[entry, 0, 1] * v + factors[entry, 0, 2] * w
                )
                f1 -= (
                    factors[entry, 1, 0] * u + factors[entry, 1, 1] * v + factors[entry, 1, 2] * w
                )
                f2 -= (
                    factors[entry, 2, 0] * u + factors[entry, 2, 1] * v + factors[entry, 2, 2] * w
                )
            out[base] = f0
            out[base + 1] = f1
            out[base + 2] = f2
        return

    for row in range(start, stop):
        base = row * size
        for a in range(size):
            out[base + a] = rhs[base + a]

        for entry in range(indptr[row], indptr[row + 1]):
            k = indices[entry]
            if k >= row:
                break
            if k < low:
                continue

            column_base = k * size
            for a in range(size):
                total = 0.0
                for c in range(size):
                    total += factors[entry, a, c] * out[column_base + c]
                out[base + a] -= total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def sweep_backward(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
    high: Integer,
) -> None:
    """
    The backward sweep with `U` over the rows `start` to `stop`, last row first.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param factors: Shape `(n_blocks, b, b)`, the factors.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks of `U`.
    :param out: The result of the forward sweep, replaced for the rows of the range.
    :param scratch: A work vector of `b` values.
    :param start: The first row.
    :param stop: One past the last row.
    :param high: Couplings to rows at or after this one are left out.
    """
    size = len(block)
    if size == 3:
        for row in range(stop - 1, start - 1, -1):
            base = 3 * row
            f0 = out[base]
            f1 = out[base + 1]
            f2 = out[base + 2]
            for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
                k = indices[entry]
                if k <= row:
                    break
                if k >= high:
                    continue

                column_base = 3 * k
                u = out[column_base]
                v = out[column_base + 1]
                w = out[column_base + 2]
                f0 -= (
                    factors[entry, 0, 0] * u + factors[entry, 0, 1] * v + factors[entry, 0, 2] * w
                )
                f1 -= (
                    factors[entry, 1, 0] * u + factors[entry, 1, 1] * v + factors[entry, 1, 2] * w
                )
                f2 -= (
                    factors[entry, 2, 0] * u + factors[entry, 2, 1] * v + factors[entry, 2, 2] * w
                )
            out[base] = (
                inverses[row, 0, 0] * f0 + inverses[row, 0, 1] * f1 + inverses[row, 0, 2] * f2
            )
            out[base + 1] = (
                inverses[row, 1, 0] * f0 + inverses[row, 1, 1] * f1 + inverses[row, 1, 2] * f2
            )
            out[base + 2] = (
                inverses[row, 2, 0] * f0 + inverses[row, 2, 1] * f1 + inverses[row, 2, 2] * f2
            )
        return

    for row in range(stop - 1, start - 1, -1):
        base = row * size
        for entry in range(indptr[row + 1] - 1, indptr[row] - 1, -1):
            k = indices[entry]
            if k <= row:
                break
            if k >= high:
                continue

            column_base = k * size
            for a in range(size):
                total = 0.0
                for c in range(size):
                    total += factors[entry, a, c] * out[column_base + c]
                out[base + a] -= total

        for a in range(size):
            total = 0.0
            for c in range(size):
                total += inverses[row, a, c] * out[base + c]
            scratch[a] = total

        for a in range(size):
            out[base + a] = scratch[a]


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def sweep_range(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> None:
    """
    Applies the factorization of the rows `start` to `stop`: a forward sweep with `L`, then a
    backward sweep with `U`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param factors: Shape `(n_blocks, b, b)`, the factors.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks of `U`.
    :param rhs: The vector.
    :param out: The result, written for the rows of the range. It may not be `rhs`.
    :param scratch: A work vector of `b` values.
    :param start: The first row.
    :param stop: One past the last row.
    """
    sweep_forward(
        block=block,
        indptr=indptr,
        indices=indices,
        factors=factors,
        rhs=rhs,
        out=out,
        start=start,
        stop=stop,
        low=start,
    )
    sweep_backward(
        block=block,
        indptr=indptr,
        indices=indices,
        factors=factors,
        inverses=inverses,
        out=out,
        scratch=scratch,
        start=start,
        stop=stop,
        high=stop,
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def factorize_rows_in_place(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    scratch: npt.NDArray,
    start: Integer,
    stop: Integer,
) -> Integer:
    """
    Factors the rows `start` to `stop` of the whole matrix, whose rows before `start` that they
    couple to are already factored. It does the operations of `factorize_range` on one domain, and
    finds the blocks to change by walking the two sorted rows together, so it needs no markers.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param factors: Shape `(n_blocks, b, b)`, written for the rows of the range.
    :param inverses: Shape `(n_rows, b, b)`, written for the rows of the range.
    :param scratch: A work vector of `b` values.
    :param start: The first row.
    :param stop: One past the last row.
    :returns: The first row whose diagonal block could not be inverted, `-1` if none.
    """
    size = len(block)
    first = -1
    for row in range(start, stop):
        row_start = indptr[row]
        row_stop = indptr[row + 1]
        for entry in range(row_start, row_stop):
            for a in range(size):
                for c in range(size):
                    factors[entry, a, c] = values[entry, a, c]

        for entry in range(row_start, row_stop):
            k = indices[entry]
            if k >= row:
                break

            multiply_in_place(
                block=block,
                factors=factors,
                entry=entry,
                inverses=inverses,
                row=k,
                scratch=scratch,
            )
            target = entry + 1
            for upper in range(diagonal_slots[k] + 1, indptr[k + 1]):
                j = indices[upper]
                while target < row_stop and indices[target] < j:
                    target += 1
                if target >= row_stop:
                    break
                if indices[target] == j:
                    subtract_product(
                        block=block,
                        factors=factors,
                        target=target,
                        left=entry,
                        right=upper,
                    )

        failed = invert_block(
            block=block,
            source=factors,
            source_index=diagonal_slots[row],
            out=inverses,
            out_index=row,
            pivots=scratch,
        )
        if failed != 0 and first < 0:
            first = row
    return first


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def factorize_chunks_on_arrays(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    scratch: npt.NDArray,
    failures: npt.NDArray,
    cut: npt.NDArray,
    order: npt.NDArray,
    waits_indptr: npt.NDArray,
    waits: npt.NDArray,
    done: npt.NDArray,
    counters: npt.NDArray,
    threads: Integer,
) -> None:
    """
    The parallel loop of `factorize_ilu0_scheduled`, which takes arrays and numbers only, as a
    parallel loop cannot take the schedule itself. `failures` is written with the first failed row
    each thread found, `-1` if none.
    """
    counters[SWEEP_NUMBER] += 1
    sweep = counters[SWEEP_NUMBER]
    counters[FORWARD_TAKEN] = 0
    chunks = cut.shape[0] - 1
    for thread in numba.prange(threads):
        failures[thread] = -1
        while True:
            taken = fetch_add(counters, FORWARD_TAKEN, 1)  # type: ignore[call-arg]
            if taken >= chunks:
                break

            chunk = order[taken]
            for wait in range(waits_indptr[chunk], waits_indptr[chunk + 1]):
                while load_acquire(done, waits[wait] * STRIDE) < sweep:  # type: ignore[call-arg]
                    pause()  # type: ignore[call-arg]

            failed = factorize_rows_in_place(
                block=block,
                indptr=indptr,
                indices=indices,
                values=values,
                diagonal_slots=diagonal_slots,
                factors=factors,
                inverses=inverses,
                scratch=scratch[thread],
                start=cut[chunk],  # type: ignore[arg-type]
                stop=cut[chunk + 1],  # type: ignore[arg-type]
            )
            if failed >= 0 and (failures[thread] < 0 or failed < failures[thread]):
                failures[thread] = failed
            store_release(done, chunk * STRIDE, sweep)  # type: ignore[call-arg]


def factorize_ilu0_scheduled(
    *,
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    schedule: SweepSchedule,
) -> int:
    """
    Factors a block matrix of one domain on the threads of the schedule, with the result of
    `factorize_ilu0`.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param values: Shape `(n_blocks, b, b)`, the blocks, left unchanged.
    :param diagonal_slots: The position of each row's diagonal block.
    :param factors: Shape `(n_blocks, b, b)`, written.
    :param inverses: Shape `(n_rows, b, b)`, written.
    :param schedule: The chunks of this pattern.
    :returns: The first row whose diagonal block could not be inverted, `-1` if none.
    """
    threads = schedule.threads
    failures = schedule.failures[:threads]
    factorize_chunks_on_arrays(
        block,
        indptr,
        indices,
        values,
        diagonal_slots,
        factors,
        inverses,
        schedule.scratch,
        failures,
        schedule.cut,
        schedule.forward_order,
        schedule.lower_indptr,
        schedule.lower,
        schedule.forward_done,
        schedule.counters,
        threads,
    )
    failed = failures[failures >= 0]
    return int(failed.min()) if failed.shape[0] else -1


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def sweep_chunks_on_arrays(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    cut: npt.NDArray,
    forward_order: npt.NDArray,
    backward_order: npt.NDArray,
    lower_indptr: npt.NDArray,
    lower: npt.NDArray,
    upper_indptr: npt.NDArray,
    upper: npt.NDArray,
    forward_done: npt.NDArray,
    backward_done: npt.NDArray,
    counters: npt.NDArray,
    threads: Integer,
) -> None:
    """
    Both sweeps of one domain on several threads, which take arrays and numbers only, as a parallel
    loop cannot take the schedule itself. `scratch` has a work vector for each thread.
    """
    counters[SWEEP_NUMBER] += 1
    sweep = counters[SWEEP_NUMBER]
    counters[FORWARD_TAKEN] = 0
    counters[BACKWARD_TAKEN] = 0
    chunks = cut.shape[0] - 1
    n_rows = cut[chunks]
    for thread in numba.prange(threads):
        while True:
            taken = fetch_add(counters, FORWARD_TAKEN, 1)  # type: ignore[call-arg]
            if taken >= chunks:
                break

            chunk = forward_order[taken]
            for wait in range(lower_indptr[chunk], lower_indptr[chunk + 1]):
                while load_acquire(forward_done, lower[wait] * STRIDE) < sweep:  # type: ignore[call-arg]
                    pause()  # type: ignore[call-arg]

            sweep_forward(
                block=block,
                indptr=indptr,
                indices=indices,
                factors=factors,
                rhs=rhs,
                out=out,
                start=cut[chunk],  # type: ignore[arg-type]
                stop=cut[chunk + 1],  # type: ignore[arg-type]
                low=0,
            )
            store_release(forward_done, chunk * STRIDE, sweep)  # type: ignore[call-arg]

        while True:
            taken = fetch_add(counters, BACKWARD_TAKEN, 1)  # type: ignore[call-arg]
            if taken >= chunks:
                break

            chunk = backward_order[taken]
            while load_acquire(forward_done, chunk * STRIDE) < sweep:  # type: ignore[call-arg]
                pause()  # type: ignore[call-arg]

            for wait in range(upper_indptr[chunk], upper_indptr[chunk + 1]):
                while load_acquire(backward_done, upper[wait] * STRIDE) < sweep:  # type: ignore[call-arg]
                    pause()  # type: ignore[call-arg]

            sweep_backward(
                block=block,
                indptr=indptr,
                indices=indices,
                factors=factors,
                inverses=inverses,
                out=out,
                scratch=scratch[thread],
                start=cut[chunk],  # type: ignore[arg-type]
                stop=cut[chunk + 1],  # type: ignore[arg-type]
                high=n_rows,
            )
            store_release(backward_done, chunk * STRIDE, sweep)  # type: ignore[call-arg]


@numba.njit(parallel=True, cache=True, error_model="numpy", boundscheck=False)
def sweep_domains(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    domains: npt.NDArray,
) -> None:
    """The parallel loop of `apply_ilu0` over several domains."""
    for q in numba.prange(domains.shape[0] - 1):
        sweep_range(
            block=block,
            indptr=indptr,
            indices=indices,
            factors=factors,
            inverses=inverses,
            rhs=rhs,
            out=out,
            scratch=scratch[q],
            start=domains[q],
            stop=domains[q + 1],
        )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def apply_ilu0(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    factors: npt.NDArray,
    inverses: npt.NDArray,
    rhs: npt.NDArray,
    out: npt.NDArray,
    scratch: npt.NDArray,
    domains: npt.NDArray,
    schedule: SweepSchedule,
) -> None:
    """
    Applies the factorization, each domain on its own.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns, sorted within a row.
    :param factors: Shape `(n_blocks, b, b)`, the factors.
    :param inverses: Shape `(n_rows, b, b)`, the inverted diagonal blocks of `U`.
    :param rhs: The vector.
    :param out: The result, written. It may not be `rhs`.
    :param scratch: Shape `(n_domains, b)`, work space.
    :param domains: The row where each domain starts, then the row count. One domain runs on the
        calling thread.
    :param schedule: The chunks that the sweeps of one domain run on several threads by, with the
        same result, or `EMPTY_SCHEDULE` for one thread.
    """
    if domains.shape[0] == 2:
        # The number of threads comes with the schedule: a compiled function that asks numba for
        # it cannot be cached
        if schedule.threads > 1:
            sweep_chunks_on_arrays(
                block,
                indptr,
                indices,
                factors,
                inverses,
                rhs,
                out,
                schedule.scratch,
                schedule.cut,
                schedule.forward_order,
                schedule.backward_order,
                schedule.lower_indptr,
                schedule.lower,
                schedule.upper_indptr,
                schedule.upper,
                schedule.forward_done,
                schedule.backward_done,
                schedule.counters,
                schedule.threads,
            )
            return

        sweep_range(
            block=block,
            indptr=indptr,
            indices=indices,
            factors=factors,
            inverses=inverses,
            rhs=rhs,
            out=out,
            scratch=scratch[0],
            start=domains[0],
            stop=domains[1],
        )
        return

    sweep_domains(
        block=block,
        indptr=indptr,
        indices=indices,
        factors=factors,
        inverses=inverses,
        rhs=rhs,
        out=out,
        scratch=scratch,
        domains=domains,
    )
