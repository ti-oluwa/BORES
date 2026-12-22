"""Row and column scaling of a linear system."""

import typing

import numba  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array, csr_matrix  # type: ignore[import-untyped]

from bores.constants import c
from bores.errors import ValidationError


@numba.njit(cache=True, error_model="numpy")
def _scale_rows(
    indptr: npt.NDArray,
    data: npt.NDArray,
    epsilon: float,
    inverse_row_scale: npt.NDArray,
) -> None:
    """Divides each row of a CSR matrix by its sum of absolute values, in place."""
    for row in range(indptr.shape[0] - 1):
        total = 0.0
        for position in range(indptr[row], indptr[row + 1]):
            total += abs(data[position])
        scale = 1.0 / total if total >= epsilon else 1.0
        inverse_row_scale[row] = scale
        for position in range(indptr[row], indptr[row + 1]):
            data[position] *= scale


@numba.njit(cache=True, error_model="numpy")
def _largest_column_entries(
    indices: npt.NDArray,
    data: npt.NDArray,
    largest: npt.NDArray,
) -> None:
    """Records the largest absolute entry of each column of a CSR matrix in `largest`."""
    for position in range(data.shape[0]):
        magnitude = abs(data[position])
        if magnitude > largest[indices[position]]:
            largest[indices[position]] = magnitude


@numba.njit(cache=True, error_model="numpy")
def _scale_columns(
    indices: npt.NDArray,
    data: npt.NDArray,
    inverse_column_scale: npt.NDArray,
) -> None:
    """Multiplies each entry of a CSR matrix by the scale of its column, in place."""
    for position in range(data.shape[0]):
        data[position] *= inverse_column_scale[indices[position]]


SystemScalingMethod = typing.Literal["row", "column", "diagonal"]


def scale_system(
    jacobian_csr: csr_array | csr_matrix,
    residual_vector: npt.NDArray[np.floating],
    methods: SystemScalingMethod | typing.Iterable[SystemScalingMethod] | None = None,
    epsilon: float | None = None,
) -> tuple[
    csr_array | csr_matrix,
    npt.NDArray[np.floating],
    npt.NDArray[np.floating] | None,
]:
    """
    Scales a linear system to improve numerical conditioning.

    This function applies row scaling and/or column scaling to the
    Jacobian matrix and residual vector. It is designed for use in Newton-based
    solvers for nonlinear systems (e.g., multiphase flow transport equations).
    The inputs are not modified.

    Scaling improves solver stability by normalizing equation magnitudes
    (row scaling) and/or variable sensitivities (column scaling).

    Supported scaling methods:
    - "row": Row scaling by the sum of absolute values in each row (row 1-norm)
    - "column": Column scaling by the largest absolute value in each column
    - "diagonal": Column scaling by the Jacobian diagonal entries, which gives the
      scaled matrix a unit diagonal. This is only sound when every diagonal entry is a
      good measure of the size of its column. A small diagonal entry makes its whole
      column large, which can worsen conditioning by many orders of magnitude and make
      preconditioned solvers fail, so "column" is the safer choice.

    If no methods are provided, ("row", "column") is used.

    Notes:
    - Row scaling modifies both J and R
    - Column scaling modifies only J
    - Column scaling requires post-solve unscaling of the solution vector
    - Methods are applied in the order given, and each method sees the matrix as left
      by the previous one.

    :param jacobian_csr: Sparse Jacobian matrix in CSR format of shape (n, n)
    :param residual_vector: Residual vector of shape (n,)
    :param methods: Scaling methods to apply. Can be:
        - None (auto-select)
        - "row"
        - "column"
        - "diagonal"
        - Iterable like ("row", "column")
        Order matters (applied sequentially)

    :param epsilon: Rows, columns and diagonal entries with a magnitude below this are
        left unscaled to avoid dividing by near-zero values. Defaults to the `LINEAR_SYSTEM_SCALING_EPSILON` constant.
    :return: Tuple of:
        - scaled jacobian (CSR matrix)
        - scaled residual (ndarray)
        - column scaling vector (ndarray or None)

        The `column_scaling_vector` must be used to unscale the solution:
            dx = dx_scaled * column_scaling_vector
    :raises ValidationError: If a scaling method is unknown.
    """
    if epsilon is None:
        epsilon = c.LINEAR_SYSTEM_SCALING_EPSILON

    J = jacobian_csr.tocsr(copy=True)
    if not np.issubdtype(J.dtype, np.floating):
        J = J.astype(np.float64)

    R = residual_vector
    n = J.shape[0]

    if methods is None:
        selected: tuple[str, ...] = ("row", "column")
    elif isinstance(methods, str):
        selected = (methods,)
    else:
        selected = tuple(methods)

    unknown = [method for method in selected if method not in ("row", "column", "diagonal")]
    if unknown:
        raise ValidationError(
            f"Unknown scaling method(s): {unknown}. Use 'row', 'column' and/or 'diagonal'."
        )

    column_scaling_vector = None
    for method in selected:
        if method == "row":
            inverse_row_scale = np.empty(n, dtype=J.dtype)
            _scale_rows(
                indptr=J.indptr,
                data=J.data,
                epsilon=epsilon,  # type: ignore[arg-type]
                inverse_row_scale=inverse_row_scale,
            )
            R = R * inverse_row_scale
            continue

        if method == "column":
            column_size = np.zeros(J.shape[1], dtype=J.dtype)  # type: ignore
            _largest_column_entries(indices=J.indices, data=J.data, largest=column_size)
        else:
            column_size = np.abs(J.diagonal())

        column_size[column_size < epsilon] = 1.0
        inverse_column_scale = (1.0 / column_size).astype(J.dtype, copy=False)
        _scale_columns(indices=J.indices, data=J.data, inverse_column_scale=inverse_column_scale)
        column_scaling_vector = (
            inverse_column_scale
            if column_scaling_vector is None
            else column_scaling_vector * inverse_column_scale
        )

    return J, R, column_scaling_vector  # type: ignore[return-value]  # ty:ignore[invalid-return-type]
