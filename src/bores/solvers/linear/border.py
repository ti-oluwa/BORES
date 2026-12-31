"""
A low-rank term `U Λ V^T` added to the matrix of a solve, such as an aquifer's coupling between its
faces, and the Woodbury correction that keeps a preconditioner of the matrix without the term a good
one for the matrix with it.

The term is held as the arrays of `Border`. A solve without a term gets the empty one
(`EMPTY_BORDER`), so the kernels read one form. The kernels never write a border's arrays except
its `scratch`, which a term-free border has none of.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt
from scipy import sparse

from bores.solvers.linear.workspace import LinearWorkspace
from bores.types import Integer

__all__ = [
    "BORDER_SIZE_LIMIT",
    "EMPTY_BORDER",
    "Border",
    "LowRankTerm",
    "add_low_rank_product",
    "build_border",
    "correct_preconditioned",
    "is_well_conditioned",
]


BORDER_SIZE_LIMIT = 50_000_000
"""
The most entries `n * m` of the dense matrix `Y = M^-1 U` (`n` unknowns, `m` terms) that the
Woodbury correction of a preconditioner holds, 400 MB. A term above it is applied in the product
only, and the preconditioner is left without the correction.
"""


class LowRankTerm(typing.NamedTuple):
    """A low-rank term `U Λ V^T`."""

    u: sparse.csr_array
    """Shape `(n, m)`. Where each term enters the equations."""

    v: sparse.csr_array
    """Shape `(n, m)`. What each term reads of the unknowns."""

    rate_derivatives: npt.NDArray
    """Shape `(m,)`. The `Λ` of each term."""


class Border(typing.NamedTuple):
    """The arrays of a low-rank term as the kernels read them. All are empty without terms."""

    u_indptr: npt.NDArray[np.int32]
    """Row pointers of `U`."""

    u_indices: npt.NDArray[np.int32]
    """Term of each entry of `U`."""

    u_values: npt.NDArray[np.float64]
    """Values of `U`."""

    v_indptr: npt.NDArray[np.int32]
    """Row pointers of `V^T`, one row for each term."""

    v_indices: npt.NDArray[np.int32]
    """Unknown of each entry of `V^T`."""

    v_values: npt.NDArray[np.float64]
    """Values of `V^T`."""

    rate_derivatives: npt.NDArray[np.float64]
    """Shape `(m,)`. The `Λ` of each term."""

    y_rows: npt.NDArray[np.float64]
    """Shape `(m, n)`. `Y = M^-1 U`, a row for each term, or `(0, n)` when the preconditioner is
    left without the correction."""

    schur_inverse: npt.NDArray[np.float64]
    """Shape `(m, m)`. The inverse of `S = Λ^-1 + V^T Y`."""

    scratch: npt.NDArray[np.float64]
    """Shape `(m,)`. Work space of the kernels, one term's worth, written by every product and
    correction."""


EMPTY_BORDER = Border(
    u_indptr=np.zeros(1, dtype=np.int32),
    u_indices=np.zeros(0, dtype=np.int32),
    u_values=np.zeros(0),
    v_indptr=np.zeros(1, dtype=np.int32),
    v_indices=np.zeros(0, dtype=np.int32),
    v_values=np.zeros(0),
    rate_derivatives=np.zeros(0),
    y_rows=np.zeros((0, 0)),
    schur_inverse=np.zeros((0, 0)),
    scratch=np.zeros(0),
)
"""The border of a solve with no term: arrays of no entries."""


def is_well_conditioned(
    *, schur: npt.NDArray[np.float64], rate_inverses: npt.NDArray, projected: npt.NDArray
) -> bool:
    """
    Tells whether `S = Λ^-1 + V^T Y` kept more than half of its digits through the sum. The
    condition number alone cannot tell: that of a single term is 1 however much of it the sum
    cancelled, so the smallest singular value is held against the largest of `S`, `Λ^-1` and
    `V^T Y`.

    :param schur: `S`.
    :param rate_inverses: The diagonal of `Λ^-1`.
    :param projected: `V^T Y`.
    :returns: Whether `S` is far enough from singular to be inverted.
    """
    if schur.size == 0:
        return True

    singular_values = np.linalg.svd(schur, compute_uv=False)
    scale = max(
        singular_values[0],
        np.abs(rate_inverses).max(),
        np.abs(projected).max(),
    )
    return bool(singular_values[-1] > np.sqrt(np.finfo(float).eps) * scale)


def build_border(
    *,
    term: LowRankTerm,
    size: Integer,
    apply_preconditioner: typing.Callable[
        [npt.NDArray[np.float64], npt.NDArray[np.float64]], None
    ],
    maximum_entries: Integer = BORDER_SIZE_LIMIT,
    workspace: LinearWorkspace | None = None,
) -> Border:
    """
    Builds the arrays the kernels read for a low-rank term: `U` and `V^T` as sparse rows, `Λ`,
    `Y = M^-1 U` (one application of the preconditioner for each term) and the inverse of
    `S = Λ^-1 + V^T Y`. The correction follows the preconditioner it is given.

    :param term: The low-rank term.
    :param size: The number of unknowns.
    :param apply_preconditioner: Writes `M^-1` of its first argument into its second.
    :param maximum_entries: The most entries of `Y` to hold.
    :param workspace: Where `Y` and the dense column of `U` are kept between solves. The border
        is then valid until the next one is built on it.
    :returns: The border. When `Y` would be larger than `maximum_entries`, or `S` is singular or not
        finite or has cancelled to rounding error, it has no correction (`Y` of no rows) and holds
        the product alone: the preconditioner is then that of the matrix without the term.
    """
    u = sparse.csr_array(term.u)
    v_transpose = sparse.csr_array(term.v.T)
    u.sort_indices()
    v_transpose.sort_indices()
    rates = np.ascontiguousarray(term.rate_derivatives, dtype=np.float64)
    terms = int(rates.shape[0])

    y_rows = np.zeros((0, int(size)))
    schur_inverse = np.zeros((0, 0))
    if terms * int(size) <= maximum_entries:
        if workspace is None:
            corrected_rows = np.zeros((terms, int(size)))
            column = np.zeros(int(size))
        else:
            corrected_rows = workspace.get_array(name="border_y_rows", shape=(terms, int(size)))
            column = workspace.get_array(name="border_column", shape=(int(size),))

        indptr, indices, values = u.indptr, u.indices, np.asarray(u.data, dtype=np.float64)
        for k in range(terms):
            write_column(indptr=indptr, indices=indices, values=values, column=k, out=column)
            apply_preconditioner(column, corrected_rows[k])

        projected = np.asarray(v_transpose @ corrected_rows.T)
        schur = np.diag(1.0 / rates) + projected
        if np.all(np.isfinite(schur)) and is_well_conditioned(
            schur=schur, rate_inverses=1.0 / rates, projected=projected
        ):
            inverse = np.linalg.inv(schur)
            if np.all(np.isfinite(inverse)):
                y_rows = corrected_rows
                schur_inverse = np.ascontiguousarray(inverse)
    return Border(
        u_indptr=u.indptr.astype(np.int32),
        u_indices=u.indices.astype(np.int32),
        u_values=np.ascontiguousarray(u.data, dtype=np.float64),
        v_indptr=v_transpose.indptr.astype(np.int32),
        v_indices=v_transpose.indices.astype(np.int32),
        v_values=np.ascontiguousarray(v_transpose.data, dtype=np.float64),
        rate_derivatives=rates,
        y_rows=y_rows,
        schur_inverse=schur_inverse,  # type: ignore[arg-type]
        scratch=np.zeros(terms),
    )


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def write_column(
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    column: Integer,
    out: npt.NDArray,
) -> None:
    """
    Writes one column of a sparse matrix of rows into a dense vector.

    :param indptr: The row pointers.
    :param indices: The column of each entry.
    :param values: The value of each entry.
    :param column: The column.
    :param out: Shape `(n_rows,)`, written.
    """
    for row in range(indptr.shape[0] - 1):
        total = 0.0
        for entry in range(indptr[row], indptr[row + 1]):
            if indices[entry] == column:
                total += values[entry]
        out[row] = total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def add_low_rank_product(border: Border, x: npt.NDArray, out: npt.NDArray) -> None:
    """
    Adds `U (Λ (V^T x))` to `out`. Nothing happens without terms.

    :param border: The arrays of the term, whose `scratch` is overwritten.
    :param x: The vector.
    :param out: The vector to add to.
    """
    terms = border.rate_derivatives.shape[0]
    if terms == 0:
        return

    coefficients = border.scratch
    for k in range(terms):
        total = 0.0
        for entry in range(border.v_indptr[k], border.v_indptr[k + 1]):
            total += border.v_values[entry] * x[border.v_indices[entry]]
        coefficients[k] = border.rate_derivatives[k] * total

    for row in range(border.u_indptr.shape[0] - 1):
        total = 0.0
        for entry in range(border.u_indptr[row], border.u_indptr[row + 1]):
            total += border.u_values[entry] * coefficients[border.u_indices[entry]]
        out[row] += total


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def correct_preconditioned(border: Border, out: npt.NDArray) -> None:
    """
    Turns `M^-1 r`, held in `out`, into `M^-1 r - Y S^-1 V^T M^-1 r`. Nothing happens without
    terms or without the correction.

    :param border: The arrays of the term, whose `scratch` is overwritten.
    :param out: `M^-1 r` on entry, the corrected vector on exit.
    """
    terms = border.rate_derivatives.shape[0]
    if terms == 0 or border.y_rows.shape[0] == 0:
        return

    projected = border.scratch
    for k in range(terms):
        total = 0.0
        for entry in range(border.v_indptr[k], border.v_indptr[k + 1]):
            total += border.v_values[entry] * out[border.v_indices[entry]]
        projected[k] = total

    for k in range(terms):
        weight = 0.0
        for j in range(terms):
            weight += border.schur_inverse[k, j] * projected[j]
        for i in range(out.shape[0]):
            out[i] -= weight * border.y_rows[k, i]
