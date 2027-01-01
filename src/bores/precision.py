"""
The precision BORES stores results in, and the fixed precision it computes in.

The solve is always in double precision. What can be chosen is the precision of the states that
are kept or written, which nothing is solved from.
"""

import enum
import typing
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.errors import ValidationError

__all__ = [
    "COMPUTE_DTYPE",
    "COMPUTE_EPSILON",
    "Precision",
    "get_compute_dtype",
    "get_output_precision",
    "output_precision",
    "set_output_precision",
]


class Precision(enum.Enum):
    """
    A floating point precision BORES can store results in.

    Made from a member or anything NumPy reads as `float32` or `float64`: `Precision("single")`,
    `Precision("float32")` and `Precision(np.float32)` are the same.
    """

    SINGLE = "float32"
    """Half the memory of double, at a relative error of about `6e-8` in each value."""

    DOUBLE = "float64"
    """The precision of the solve."""

    @property
    def dtype(self) -> np.dtype[np.floating]:
        """The NumPy dtype."""
        return np.dtype(self.value)

    @classmethod
    def _missing_(cls, value: object) -> Self:
        """
        Reads what NumPy reads as a dtype.

        :param value: What was given.
        :returns: The member.
        :raises ValidationError: If it is neither precision. `None` is refused, which NumPy would
            read as double.
        """
        if value is not None:
            try:
                name = np.dtype(value).name  # type: ignore[call-overload]
            except TypeError:
                name = None
            for member in cls:
                if member.value == name:
                    return member
        raise ValidationError(
            f"{value!r} is not a precision to store in: give 'single' (float32) or 'double' "
            "(float64). The solve is always double precision."
        )


COMPUTE_DTYPE: typing.Final = np.dtype(np.float64)
"""
The dtype of everything the solver reads or writes. A constant, not a setting.

Single precision cannot carry the solve: a step changes a cell's mass by a relative `1e-6` to
`1e-5`, against a `float32` resolution of `1.2e-7`, so the accumulation term keeps one or two
digits.
"""

COMPUTE_EPSILON: typing.Final = float(np.finfo(COMPUTE_DTYPE).eps)
"""The machine epsilon of `COMPUTE_DTYPE`, for tolerances that sit at the rounding noise."""


_output_precision: ContextVar[Precision] = ContextVar(
    "bores_output_precision", default=Precision.DOUBLE
)


def get_compute_dtype() -> npt.DTypeLike:
    """
    Gets the dtype everything that is solved is computed in, `COMPUTE_DTYPE`.

    :returns: `float64`.
    """
    return COMPUTE_DTYPE


def get_output_precision() -> Precision:
    """
    Gets the precision new cases yield their states in.

    :returns: `Precision.DOUBLE` unless set.
    """
    return _output_precision.get()


def set_output_precision(precision: Precision | npt.DTypeLike) -> None:
    """
    Sets the precision new cases yield their states in, for the current context.

    :param precision: The precision, or anything `Precision` is made from.
    :raises ValidationError: If it is neither single nor double precision.
    """
    _output_precision.set(Precision(precision))


@contextmanager
def output_precision(precision: Precision | npt.DTypeLike) -> typing.Iterator[Precision]:
    """
    Sets the precision new cases yield their states in, for a block.

    A case reads it once, when it is made, and keeps it. The solve is always double precision, so
    this changes the memory of the kept states, never the run. The previous value is restored on
    exit, after an error too. A new thread starts from the default, so give `output_precision=`
    to a case made in one. The workers of an ensemble get the value of the process that runs it.

    :param precision: The precision, or anything `Precision` is made from.
    :raises ValidationError: If it is neither single nor double precision.
    """
    token = _output_precision.set(Precision(precision))
    try:
        yield _output_precision.get()
    finally:
        _output_precision.reset(token)
