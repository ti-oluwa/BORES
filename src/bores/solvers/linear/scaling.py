"""
Row and column scaling of the blocks of a linear system, on a copy kept in the workspace.

`A x = b` is solved as `(R A C) y = R b` with `x = C y`. The methods are applied in the order given
and each sees the matrix as the one before it left it: `"row"` divides each row by the sum of its
absolute values, `"column"` each column by its largest absolute value and `"diagonal"` each column
by the absolute value of its diagonal entry. A row, column or diagonal entry below `epsilon` is left
unscaled. Nothing here runs, and nothing is allocated, when no method is given.

References:


Method: row and column equilibration by sums or maxima of absolute values; standard, no paper is
cited.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.constants import c
from bores.errors import ValidationError
from bores.types import Number

__all__ = [
    "METHOD_CODES",
    "ScaledSystem",
    "apply_scaling",
    "get_method_codes",
    "scale_blocks",
    "unscale_solution",
]

ROW_METHOD = 0
"""The code of row scaling."""

COLUMN_METHOD = 1
"""The code of column scaling."""

DIAGONAL_METHOD = 2
"""The code of diagonal scaling."""

METHOD_CODES: typing.Mapping[str, int] = {
    "row": ROW_METHOD,
    "column": COLUMN_METHOD,
    "diagonal": DIAGONAL_METHOD,
}
"""The code of each scaling method."""


class ScaledSystem(typing.NamedTuple):
    """The scale factors of a scaled system."""

    row_scale: npt.NDArray[np.float64]
    """Shape `(n_unknowns,)`. `R`: what each equation was multiplied by."""

    column_scale: npt.NDArray[np.float64]
    """Shape `(n_unknowns,)`. `C`: what each unknown of the scaled system is multiplied by to give
    the unknown of the system as assembled."""


def get_method_codes(methods: str | typing.Sequence[str]) -> npt.NDArray[np.int64]:
    """
    Turns the scaling setting into method codes.

    :param methods: A method or methods, in the order to apply them.
    :returns: The codes.
    :raises ValidationError: If a method is unknown.
    """
    names = (methods,) if isinstance(methods, str) else tuple(methods)
    unknown = [name for name in names if name not in METHOD_CODES]
    if unknown:
        raise ValidationError(
            f"Unknown scaling method(s) {unknown}: the methods are {list(METHOD_CODES)}."
        )
    return np.array([METHOD_CODES[name] for name in names], dtype=np.int64)


# TODO: Seems we dont do diagonal scaling. Is it that it is not valid scaling method?


@numba.njit(cache=True, error_model="numpy", boundscheck=False)
def scale_blocks(
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    rhs: npt.NDArray,
    methods: npt.NDArray,
    epsilon: Number,
    row_scale: npt.NDArray,
    column_scale: npt.NDArray,
    column_work: npt.NDArray,
) -> None:
    """
    Scales a block matrix and its right-hand side in place by the methods, in order.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param values: Shape `(n_blocks, b, b)`, the blocks, scaled in place.
    :param diagonal_slots: The position of each row's diagonal block.
    :param rhs: The right-hand side, scaled in place.
    :param methods: The method codes in the order to apply them.
    :param epsilon: What a row, column or diagonal entry must reach to be scaled.
    :param row_scale: Shape `(n_unknowns,)`, written: the product of the row factors.
    :param column_scale: Shape `(n_unknowns,)`, written: the product of the column factors.
    :param column_work: Shape `(n_unknowns,)`, work space.
    """
    size = len(block)
    n_rows = indptr.shape[0] - 1
    for k in range(row_scale.shape[0]):
        row_scale[k] = 1.0
        column_scale[k] = 1.0

    for method in methods:
        if method == ROW_METHOD:
            for row in range(n_rows):
                for a in range(size):
                    total = 0.0
                    for entry in range(indptr[row], indptr[row + 1]):
                        for j in range(size):
                            total += abs(values[entry, a, j])

                    factor = 1.0 / total if total >= epsilon else 1.0
                    for entry in range(indptr[row], indptr[row + 1]):
                        for j in range(size):
                            values[entry, a, j] *= factor

                    rhs[row * size + a] *= factor
                    row_scale[row * size + a] *= factor
        else:
            if method == COLUMN_METHOD:
                for k in range(column_work.shape[0]):
                    column_work[k] = 0.0
                for row in range(n_rows):
                    for entry in range(indptr[row], indptr[row + 1]):
                        base = indices[entry] * size
                        for a in range(size):
                            for j in range(size):
                                magnitude = abs(values[entry, a, j])
                                if magnitude > column_work[base + j]:
                                    column_work[base + j] = magnitude
            else:
                for row in range(n_rows):
                    for a in range(size):
                        column_work[row * size + a] = abs(values[diagonal_slots[row], a, a])

            for k in range(column_work.shape[0]):
                column_work[k] = 1.0 / column_work[k] if column_work[k] >= epsilon else 1.0
                column_scale[k] *= column_work[k]

            for row in range(n_rows):
                for entry in range(indptr[row], indptr[row + 1]):
                    base = indices[entry] * size
                    for a in range(size):
                        for j in range(size):
                            values[entry, a, j] *= column_work[base + j]


def apply_scaling(
    *,
    block: tuple,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    diagonal_slots: npt.NDArray,
    rhs: npt.NDArray,
    methods: npt.NDArray,
    row_scale: npt.NDArray,
    column_scale: npt.NDArray,
    column_work: npt.NDArray,
    epsilon: Number = c.LINEAR_SYSTEM_SCALING_EPSILON,
) -> ScaledSystem:
    """
    Scales a copy of a system: `scale_blocks` with the default epsilon.

    :param block: The block size tag.
    :param indptr: Row pointers of the blocks.
    :param indices: Block columns.
    :param values: The copy of the blocks, scaled in place.
    :param diagonal_slots: The position of each row's diagonal block.
    :param rhs: The copy of the right-hand side, scaled in place.
    :param methods: The method codes, `get_method_codes`.
    :param row_scale: Shape `(n_unknowns,)`, written.
    :param column_scale: Shape `(n_unknowns,)`, written.
    :param column_work: Shape `(n_unknowns,)`, work space.
    :param epsilon: What a row, column or diagonal entry must reach to be scaled.
    :returns: The factors.
    """
    scale_blocks(
        block=block,
        indptr=indptr,
        indices=indices,
        values=values,
        diagonal_slots=diagonal_slots,
        rhs=rhs,
        methods=methods,
        epsilon=epsilon,
        row_scale=row_scale,
        column_scale=column_scale,
        column_work=column_work,
    )
    return ScaledSystem(row_scale=row_scale, column_scale=column_scale)


def unscale_solution(*, solution: npt.NDArray, column_scale: npt.NDArray) -> None:
    """
    Gives the solution of the scaled system as the solution of the system as assembled.

    :param solution: The solution, multiplied by `C` in place.
    :param column_scale: The column factors.
    """
    np.multiply(solution, column_scale, out=solution)
