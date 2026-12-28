"""Limits on what a store may allocate for the data a file declares."""

import contextlib
import contextvars
import math
import typing

import numpy as np

from bores.errors import UnsafeDataError, ValidationError
from bores.types import Integer

__all__ = [
    "MAXIMUM_ARRAY_AXES",
    "MAXIMUM_ARRAY_BYTES",
    "MAXIMUM_ENTRY_BYTES",
    "EntryBudget",
    "check_array_size",
    "check_dtype",
    "entry_budget",
    "get_array_limit",
    "get_entry_limit",
    "load_limits",
    "spend_on_active_entry",
]

MAXIMUM_ARRAY_BYTES: Integer = 8 * 1024**3
"""
Most bytes one array of a store may declare, before compression. A file states the shape of each
array, and a few bytes can state a shape that needs terabytes, so the size is checked before
anything is allocated. 8 GiB is a Norne-size field about 8,000 times over.
"""

MAXIMUM_ENTRY_BYTES: Integer = 32 * 1024**3
"""
Most bytes the arrays of one entry may declare in all, before compression. Each array may be within
`MAXIMUM_ARRAY_BYTES` and the entry still too large together.
"""

MAXIMUM_ARRAY_AXES: Integer = 32
"""Most axes an array of a store may declare. NumPy itself allows no more."""

_DATA_KINDS = frozenset("biufcSUmM")
"""Kinds of numpy dtype a store may declare: numbers, text and times, never objects or records."""

_array_limit: contextvars.ContextVar[Integer | None] = contextvars.ContextVar(
    "bores_serde_array_limit", default=None
)
_entry_limit: contextvars.ContextVar[Integer | None] = contextvars.ContextVar(
    "bores_serde_entry_limit", default=None
)
_active_budget: contextvars.ContextVar["EntryBudget | None"] = contextvars.ContextVar(
    "bores_serde_entry_budget", default=None
)


def get_array_limit() -> Integer:
    """The most bytes one array may declare now: the limit of `load_limits`, or the default."""
    limit = _array_limit.get()
    return MAXIMUM_ARRAY_BYTES if limit is None else limit


def get_entry_limit() -> Integer:
    """The most bytes the arrays of one entry may declare now, as `get_array_limit` gives it."""
    limit = _entry_limit.get()
    return MAXIMUM_ENTRY_BYTES if limit is None else limit


@contextlib.contextmanager
def load_limits(
    *, array_bytes: Integer | None = None, entry_bytes: Integer | None = None
) -> typing.Generator[None, None, None]:
    """
    Sets the limits on what the data loaded inside the block may declare, in place of
    `MAXIMUM_ARRAY_BYTES` and `MAXIMUM_ENTRY_BYTES`. A service that loads files from others sets
    lower ones; a very large model sets higher ones. The limits belong to the thread or task that
    sets them.

    :param array_bytes: Most bytes one array may declare, or `None` to keep the limit in force.
    :param entry_bytes: Most bytes the arrays of one entry may declare in all, or `None` to keep
        the limit in force.
    :raises ValidationError: If a limit is not a positive integer.
    """
    for name, value in (("array_bytes", array_bytes), ("entry_bytes", entry_bytes)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValidationError(f"`{name}` must be a positive integer; got {value!r}.")

    array_token = _array_limit.set(array_bytes if array_bytes is not None else _array_limit.get())
    entry_token = _entry_limit.set(entry_bytes if entry_bytes is not None else _entry_limit.get())
    try:
        yield
    finally:
        _array_limit.reset(array_token)
        _entry_limit.reset(entry_token)


def check_dtype(text: typing.Any, *, name: str) -> np.dtype:
    """
    Reads a dtype a file declares, refusing the kinds that are not data.

    :param text: The declared dtype, such as `"<f8"`.
    :param name: What the array is called, for the message.
    :returns: The dtype.
    :raises UnsafeDataError: If it is an object, a record, a sub-array or any other dtype that is
        not numbers, text or times.
    """
    try:
        dtype = np.dtype(text)
    except (TypeError, ValueError) as exc:
        raise UnsafeDataError(f"Array {name!r} declares the dtype {text!r}.") from exc
    if dtype.kind not in _DATA_KINDS or dtype.fields is not None or dtype.subdtype is not None:
        raise UnsafeDataError(
            f"Array {name!r} declares the dtype {text!r}, which is not numbers, text or times."
        )
    return dtype


def check_array_size(
    *,
    shape: typing.Any,
    itemsize: Integer,
    name: str,
) -> Integer:
    """
    Checks the size an array declares, before it is allocated.

    :param shape: The declared shape.
    :param itemsize: Bytes of one cell.
    :param name: What the array is called, for the message.
    :returns: The size in bytes.
    :raises UnsafeDataError: If a length is not a non-negative integer, or the size is over
        `MAXIMUM_ARRAY_BYTES`.
    """
    if isinstance(shape, np.ndarray) and shape.ndim == 1 and shape.dtype.kind in "iu":
        shape = shape.tolist()
    if not isinstance(shape, (list, tuple)) or len(shape) > MAXIMUM_ARRAY_AXES:
        raise UnsafeDataError(f"Array {name!r} declares the shape {shape!r}.")
    for length in shape:
        if (
            isinstance(length, (bool, np.bool_))
            or not isinstance(length, (int, np.integer))
            or length < 0
        ):
            raise UnsafeDataError(f"Array {name!r} declares the shape {list(shape)!r}.")
    size = math.prod(int(length) for length in shape) * int(itemsize)
    limit = get_array_limit()
    if size > limit:
        raise UnsafeDataError(
            f"Array {name!r} declares {size:,} bytes, over the limit of {limit:,} bytes "
            f"(MAXIMUM_ARRAY_BYTES, or the limit `load_limits` set); the file is refused unread."
        )
    return size


class EntryBudget:
    """The bytes the arrays of one entry have declared so far, held to `MAXIMUM_ENTRY_BYTES`."""

    def __init__(self) -> None:
        self.spent: Integer = 0
        """Bytes declared by the arrays counted so far."""

    def spend(self, size: Integer, *, name: str) -> None:
        """
        Counts an array of the entry.

        :param size: Its declared bytes.
        :param name: What it is called, for the message.
        :raises UnsafeDataError: If the entry now declares more than `MAXIMUM_ENTRY_BYTES`.
        """
        self.spent += int(size)
        limit = get_entry_limit()
        if self.spent > limit:
            raise UnsafeDataError(
                f"The arrays of the entry declare {self.spent:,} bytes with {name!r}, over the "
                f"limit of {limit:,} bytes (MAXIMUM_ENTRY_BYTES, or the limit `load_limits` set); "
                f"the file is refused unread."
            )


@contextlib.contextmanager
def entry_budget() -> typing.Generator[EntryBudget, None, None]:
    """
    Counts the arrays loaded inside the block against one entry. Blocks that nest share the count
    of the outermost one, so an entry loaded through its fields is counted once.

    :returns: The budget of the entry.
    """
    active = _active_budget.get()
    if active is not None:
        yield active
        return

    budget = EntryBudget()
    token = _active_budget.set(budget)
    try:
        yield budget
    finally:
        _active_budget.reset(token)


def spend_on_active_entry(size: Integer, *, name: str) -> None:
    """
    Counts an array against the entry being loaded, if one is.

    :param size: The array's declared bytes.
    :param name: What it is called, for the message.
    :raises UnsafeDataError: If the entry now declares more than its limit.
    """
    budget = _active_budget.get()
    if budget is not None:
        budget.spend(size, name=name)
