"""
The check of the arguments of a linear solve, made once in Python before the first kernel runs.

The kernels run without bounds checks, so an array of the wrong length is read or written out of
bounds. The check compares shapes, lengths, types and two scalars of the row pointers, and never
reads the contents of an array.
"""

import math

import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.solvers.linear.preconditioners.data import PreconditionerParameters
from bores.solvers.linear.solvers.bicgstab import BiCGSTABParameters
from bores.solvers.linear.solvers.gmres import GMRESParameters
from bores.solvers.linear.workspace import LinearWorkspace
from bores.types import Integer, Number

__all__ = ["check_array", "check_solve_arguments"]


def check_array(*, name: str, array: npt.NDArray, shape: tuple[int, ...], dtype: type) -> None:
    """
    Checks the shape, type and layout of one array.

    :param name: The argument's name, for the message.
    :param array: The array.
    :param shape: The shape it must have.
    :param dtype: The type it must have.
    :raises ValidationError: If any of them differs.
    """
    if not isinstance(array, np.ndarray):
        raise ValidationError(f"`{name}` must be a numpy array, not {type(array).__name__}.")
    if array.shape != shape:
        raise ValidationError(f"`{name}` must have shape {shape}, not {array.shape}.")
    if array.dtype != np.dtype(dtype):
        raise ValidationError(f"`{name}` must have type {np.dtype(dtype)}, not {array.dtype}.")
    if not array.flags.c_contiguous:
        raise ValidationError(f"`{name}` must be C-contiguous.")


def check_solve_arguments(
    *,
    workspace: LinearWorkspace,
    indptr: npt.NDArray,
    indices: npt.NDArray,
    values: npt.NDArray,
    rhs: npt.NDArray,
    tolerance: Number,
    maximum_iterations: Integer,
    solver: BiCGSTABParameters | GMRESParameters | None = None,
    preconditioner: PreconditionerParameters | None = None,
) -> None:
    """
    Checks that the arguments of a solve fit the workspace they are given with. It makes a fixed
    number of comparisons however large the system is.

    :param workspace: The workspace of the pattern.
    :param indptr: Row pointers of the blocks, `block_rows + 1` int32 values.
    :param indices: Block columns, one int32 value for each block.
    :param values: The blocks, shape `(blocks, b, b)`, float64.
    :param rhs: The right-hand side, `block_rows * b` float64 values.
    :param tolerance: The relative residual to reach.
    :param maximum_iterations: The most iterations.
    :param solver: The parameters of the solver, `None` for those of its defaults.
    :param preconditioner: The parameters of the preconditioner, `None` for its defaults.
    :raises ValidationError: If an argument does not fit, naming it, what it must be and what it is.
    """
    size = workspace.size
    rows = workspace.n_rows
    if size < 1:
        raise ValidationError(f"The block size must be at least 1, not {size}.")

    check_array(name="indptr", array=indptr, shape=(rows + 1,), dtype=np.int32)
    blocks = int(indptr[-1])
    if int(indptr[0]) != 0 or blocks != workspace.indices.shape[0]:
        raise ValidationError(
            f"`indptr` must run from 0 to the workspace's {workspace.indices.shape[0]} blocks, "
            f"not {int(indptr[0])} to {blocks}: the workspace was built for another pattern."
        )

    check_array(name="indices", array=indices, shape=(blocks,), dtype=np.int32)
    check_array(name="values", array=values, shape=(blocks, size, size), dtype=np.float64)  # type: ignore[arg-type]
    check_array(name="rhs", array=rhs, shape=(rows * size,), dtype=np.float64)
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValidationError(f"`tolerance` must be positive and finite, not {tolerance}.")
    if maximum_iterations < 1:
        raise ValidationError(
            f"`maximum_iterations` must be at least 1, not {maximum_iterations}."
        )

    if isinstance(solver, GMRESParameters):
        if not 1 <= solver.restart:
            raise ValidationError(f"`restart` must be at least 1, not {solver.restart}.")
    elif solver is not None and not isinstance(solver, BiCGSTABParameters):
        raise ValidationError(
            f"`solver` must be BiCGSTABParameters or GMRESParameters, not {type(solver).__name__}."
        )
    if preconditioner is not None:
        if not isinstance(preconditioner, PreconditionerParameters):
            raise ValidationError(
                "`preconditioner` must be PreconditionerParameters, "
                f"not {type(preconditioner).__name__}."
            )
        if not 0 <= preconditioner.pressure_index < size:
            raise ValidationError(
                f"`pressure_index` must be in [0, {size}), not {preconditioner.pressure_index}."
            )
