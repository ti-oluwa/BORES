import contextlib
import io
import logging
import math
import typing

import numba  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt
from numba.extending import overload  # type: ignore[import-untyped]

from bores.precision import get_dtype
from bores.types import (
    Integer,
    NDimension,
    Number,
    NumberArray,
    NumberOrArray,
)

logger = logging.getLogger(__name__)

__all__ = ["array", "clip", "format_duration", "is_array", "parallel_chunks", "render_table"]

TABLE_WIDTH = 120
"""Columns a table is drawn within unless the caller gives another width, so that the same table is
drawn wherever it is read."""


@contextlib.contextmanager
def parallel_chunks(*, chunk_size: Integer) -> typing.Iterator[None]:
    """
    Sets how many iterations a thread takes at a time in the parallel loops of the compiled calls
    made inside, and puts the previous setting back after, whether the calls return or raise.

    :param chunk_size: Iterations a thread takes at a time, `0` for one block per thread.
    """
    previous = numba.set_parallel_chunksize(chunk_size)
    try:
        yield
    finally:
        numba.set_parallel_chunksize(previous)


def format_duration(seconds: Number) -> str:
    """
    Writes a duration in the unit that suits its size: `850 µs`, `312 ms`, `4.25 s`, `2m 03s`,
    `1h 02m 03s` or `2d 03h 04m`.

    Milliseconds keep three significant digits, seconds two decimals, and from a minute up the
    parts are whole units, so the text never claims more precision than a wall clock has.

    :param seconds: The duration in seconds. Negative or NaN reads as zero.
    :returns: The text.
    """
    seconds = float(seconds)
    if not seconds > 0.0:
        return "0 µs"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"

    if seconds < 1.0:
        milliseconds = seconds * 1e3
        if round(milliseconds, 0) >= 1000.0:
            return "1.00 s"
        digits = 0 if milliseconds >= 100.0 else 1 if milliseconds >= 10.0 else 2
        return f"{milliseconds:.{digits}f} ms"

    if round(seconds, 2) < 60.0:
        return f"{seconds:.2f} s"

    total = round(seconds)
    days, remainder = divmod(total, 86_400)
    hours, remainder = divmod(remainder, 3_600)
    minutes, whole_seconds = divmod(remainder, 60)
    if days:
        return f"{days}d {hours:02d}h {minutes:02d}m"
    if hours:
        return f"{hours}h {minutes:02d}m {whole_seconds:02d}s"
    return f"{minutes}m {whole_seconds:02d}s"


def array(obj: typing.Any, **kwargs: typing.Any):
    """
    Wraps `np.array` to enforce the global dtype.

    :param obj: Object to convert to numpy array
    :param kwargs: Additional keyword arguments for `np.array`
    :return: return value of `np.array`
    """
    kwargs.setdefault("dtype", get_dtype())
    return np.array(obj, **kwargs)


@numba.vectorize(cache=True)
def clip(val, min_, max_):
    return np.maximum(np.minimum(val, max_), min_)


@numba.njit(cache=True)
def clip_scalar(value: float, min_val: float, max_val: float) -> float:
    if value < min_val:
        return min_val
    elif value > max_val:
        return max_val
    return value


@typing.overload
def is_array(x: npt.NDArray) -> typing.TypeGuard[npt.NDArray]: ...
@typing.overload
def is_array(x: typing.Any) -> typing.TypeGuard[npt.NDArray]: ...
@numba.njit(cache=True)
def is_array(x: typing.Any) -> bool:
    return hasattr(x, "shape") and isinstance(x.shape, tuple)


# When used in pure-python, this called
def min_(x) -> np.floating[typing.Any]:
    if isinstance(x, float):
        return x  # type: ignore[return-value]
    return np.min(x)


def max_(x) -> np.floating[typing.Any]:
    if isinstance(x, float):
        return x  # type: ignore[return-value]
    return np.max(x)


# In numba context, these overloads are used
@overload(min_)
def min_overload(x):
    # SCALAR CASE
    if isinstance(x, numba.types.Number):

        def impl(x):
            return x

        return impl

    # ARRAY CASE
    if isinstance(x, numba.types.Array):

        def impl(x):
            return np.min(x)

        return impl


@overload(max_)
def max_overload(x):
    if isinstance(x, numba.types.Number):

        def impl(x):
            return x

        return impl

    if isinstance(x, numba.types.Array):

        def impl(x):
            return np.max(x)

        return impl


def atleast_1d(x, dtype: npt.DTypeLike = None) -> npt.NDArray:  # type: ignore
    return np.atleast_1d(x)


@overload(atleast_1d)
def overload_to_1d(x, dtype=None):

    if isinstance(dtype, numba.types.NoneType) or dtype is None:
        target_dtype = np.float64

    elif isinstance(dtype, numba.types.DTypeSpec):
        target_dtype = dtype.dtype

    else:
        return None  # no match

    # array case
    if isinstance(x, numba.types.Array):

        def impl(x, dtype=None):  # type: ignore
            return x

        return impl

    # scalar case
    if isinstance(x, (numba.types.Float, numba.types.Integer)):

        def impl(x, dtype=None):
            a = np.empty(1, dtype=target_dtype)
            a[0] = x
            return a

        return impl

    return None


def is_scalar_like(value):
    return np.isscalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0)


@typing.overload
def scale(a: NumberArray[NDimension], /, factor: Number) -> NumberArray[NDimension]: ...
@typing.overload
def scale(a: Number, /, factor: Number) -> Number: ...
@typing.overload
def scale(a: None, /, factor: Number) -> None: ...
def scale(
    a: NumberOrArray[NDimension] | None, /, factor: Number
) -> NumberOrArray[NDimension] | None:
    """Returns `a * factor` as the same dtype; identity when factor == 1."""
    if a is None or factor == 1:
        return a

    result = a * factor
    if isinstance(a, np.ndarray):
        result = result.astype(a.dtype, copy=False)  # type: ignore[attr-defined]
    return typing.cast("NumberOrArray[NDimension]", result)


@typing.overload
def scale_non_empty(a: NumberArray[NDimension], /, factor: Number) -> NumberArray[NDimension]: ...
@typing.overload
def scale_non_empty(a: Number, /, factor: Number) -> Number: ...
@typing.overload
def scale_non_empty(a: None, /, factor: Number) -> None: ...
def scale_non_empty(
    a: NumberOrArray[NDimension] | None, /, factor: Number
) -> NumberOrArray[NDimension] | None:
    """Scales only if the optional array or float is non-empty and truthy."""
    if isinstance(a, np.ndarray):
        non_empty = a is not None and a.size > 0
    else:
        non_empty = bool(a)
    return scale(a, factor) if non_empty else a


@typing.overload
def scale_and_offset(
    a: NumberArray[NDimension], /, factor: Number, offset: Number
) -> NumberArray[NDimension]: ...
@typing.overload
def scale_and_offset(a: Number, /, factor: Number, offset: Number) -> Number: ...
@typing.overload
def scale_and_offset(a: None, /, factor: Number, offset: Number) -> None: ...
def scale_and_offset(
    a: NumberOrArray[NDimension] | None, /, factor: Number, offset: Number
) -> NumberOrArray[NDimension] | None:
    """Returns `a * factor + offset` as the same dtype; identity when trivial."""
    if a is None or (factor == 1 and offset == 0):
        return a

    result = (a * factor) + offset
    if isinstance(a, np.ndarray):
        result = result.astype(a.dtype, copy=False)  # type: ignore[attr-defined]
    return typing.cast("NumberOrArray[NDimension]", result)


def none_if_nan(value: Number) -> Number | None:
    """
    Returns `value`, or `None` if it's `NaN`.

    :param value: A possibly-`NaN` number read from a compiled array.
    :returns: `value`, or `None` if it's `NaN`.
    """
    return None if math.isnan(value) else value


def render_table(
    *,
    title: str | None,
    columns: typing.Sequence[str],
    rows: typing.Sequence[typing.Sequence[str]],
    right_aligned: typing.Sequence[Integer] = (),
    width: Integer = TABLE_WIDTH,
) -> str:
    """
    Draws a table as text, with its columns aligned.

    :param title: The line above the table, which is not wrapped, `None` for none.
    :param columns: The headers of the columns, with their units where they have one.
    :param rows: The cells of each row as text, each row as long as `columns`.
    :param right_aligned: The positions of the columns whose cells are numbers, drawn flush right.
    :param width: Columns the table is drawn within. Cells that do not fit are wrapped.
    :returns: The table without colour or a trailing newline.
    """
    from rich.console import Console
    from rich.table import Table

    table = Table(header_style="bold", pad_edge=False)
    for position, header in enumerate(columns):
        table.add_column(header, justify="right" if position in right_aligned else "left")
    for row in rows:
        table.add_row(*row)

    buffer = io.StringIO()
    Console(file=buffer, width=int(width), color_system=None, force_terminal=False).print(table)
    text = buffer.getvalue().rstrip("\n")
    return text if title is None else f"{title}\n{text}"
