from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import numpy.typing as npt

__all__ = [
    "COMPUTE_DTYPE",
    "get_compute_dtype",
    "get_dtype",
    "get_floating_point_info",
    "set_dtype",
    "use_32bit_precision",
    "use_64bit_precision",
    "with_precision",
]

COMPUTE_DTYPE = np.dtype(np.float64)
"""
The dtype everything that is solved is computed in. It does not change with `set_dtype`.

Single precision cannot carry the solve: at 4000 psi a `float32` resolves about `5e-4` psi, while
the change of a cell's mass over one step is a relative `1e-6` to `1e-5`, so the accumulation term
loses most of its digits, and the default linear tolerance (`1e-8`) is below `float32` machine
epsilon (`1.2e-7`). The tables, caches, equilibration, the Newton iteration and the linear solve
all use this dtype.
"""

_precision_context: ContextVar[npt.DTypeLike] = ContextVar("bores_precision", default=np.float64)


def get_dtype() -> npt.DTypeLike:
    """
    Gets the current storage precision of `BORES`: the dtype of the arrays that are kept or
    yielded but never solved from, such as the states of a run (`SimulationCase.output_dtype`).
    `float64` unless changed with `set_dtype`, `with_precision` or `use_32bit_precision`.

    Whatever is solved uses `get_compute_dtype()`, which this does not affect.

    :return: The current storage data type.
    """
    return _precision_context.get()


def get_compute_dtype() -> npt.DTypeLike:
    """
    Gets the dtype everything that is solved is computed in, always `float64`. See
    `COMPUTE_DTYPE`.

    :return: `float64`.
    """
    return COMPUTE_DTYPE


get_precision = get_dtype


def set_dtype(dtype: npt.DTypeLike) -> None:
    """
    Sets the storage precision of `BORES` (see `get_dtype`).

    Useful for setting precision for current context.

    :param dtype: The data type to set as default.
    """
    _precision_context.set(np.dtype(dtype))


set_precision = set_dtype


@contextmanager
def with_precision(dtype: npt.DTypeLike):
    """
    Temporarily sets the storage precision (see `get_dtype`).

    :param dtype: The data type to set within the context.
    """
    token = _precision_context.set(np.dtype(dtype))
    try:
        yield
    finally:
        _precision_context.reset(token)


def use_64bit_precision() -> None:
    """
    Sets the storage precision to float64, the default.
    """
    set_dtype(np.float64)


def use_32bit_precision() -> None:
    """
    Sets the storage precision to float32, which halves the memory of the states a run yields.
    The solve stays in float64.
    """
    set_dtype(np.float32)


def get_floating_point_info(dtype: npt.DTypeLike = None) -> "np.finfo[np.floating]":
    """
    Gets the floating point information of a data type.

    :param dtype: The data type. Defaults to the compute dtype, which the solver constants
        (tolerances, finite-difference steps, clamps) are derived from, so that they do not
        change with the storage precision.
    :return: The floating point information.
    """
    return np.finfo(COMPUTE_DTYPE if dtype is None else dtype)  # type: ignore
