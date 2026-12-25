"""Limits on what a store may allocate for the data a file declares."""

import math
import typing

from bores.errors import UnsafeDataError
from bores.types import Integer

__all__ = [
    "MAXIMUM_ARRAY_BYTES",
    "MAXIMUM_ENTRY_BYTES",
    "EntryBudget",
    "check_array_size",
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


def check_array_size(
    *,
    shape: typing.Sequence[typing.Any],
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
    for length in shape:
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise UnsafeDataError(f"Array {name!r} declares the shape {list(shape)!r}.")
    size = math.prod(shape) * int(itemsize)
    if size > MAXIMUM_ARRAY_BYTES:
        raise UnsafeDataError(
            f"Array {name!r} declares {size:,} bytes, over the limit of "
            f"MAXIMUM_ARRAY_BYTES ({MAXIMUM_ARRAY_BYTES:,}); the file is refused unread."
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
        if self.spent > MAXIMUM_ENTRY_BYTES:
            raise UnsafeDataError(
                f"The arrays of the entry declare {self.spent:,} bytes with {name!r}, over the "
                f"limit of MAXIMUM_ENTRY_BYTES ({MAXIMUM_ENTRY_BYTES:,}); the file is refused unread."
            )
