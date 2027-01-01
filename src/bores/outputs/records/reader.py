"""
Reading a record file: an index of its records, and the elements of any record or any part of it.

The reader holds one descriptor and the index, never the data. Reads are positioned reads into
NumPy arrays, not a memory map: a file that another process shortens raises an error here, where a
mapped file would end the process with a signal, and Windows could not replace a mapped file.
"""

import logging
import typing

import numpy as np
from typing_extensions import Self

from bores.errors import OutputFormatError, UnsafeDataError, ValidationError
from bores.files.names import to_path
from bores.outputs.records.binary import (
    BIG_ENDIAN,
    BLOCKS_PER_BUFFER,
    LITTLE_ENDIAN,
    STRUCT_CODES,
    decode_numeric,
    join_blocks,
)
from bores.outputs.records.formatted import decode_values
from bores.outputs.records.index import RecordIndex, scan_records
from bores.outputs.records.shapes import as_number_vector
from bores.outputs.records.source import PositionalFile
from bores.outputs.records.types import (
    MARKER_BYTES,
    ElementType,
    RecordElements,
    RecordEntry,
    block_elements,
    element_bytes,
    native_dtype,
)
from bores.serde.limits import get_array_limit
from bores.types import Boolean, BooleanArray, Integer, NumberArray, OneDimension, PathOrStr

__all__ = ["RecordFile", "RecordView"]

logger = logging.getLogger(__name__)

BIG_ENDIAN_PREFIX = b"\x00\x00\x00\x10"
"""The first four bytes of a binary file in big-endian order."""

LITTLE_ENDIAN_PREFIX = b"\x10\x00\x00\x00"
"""The first four bytes of a binary file in little-endian order."""

BINARY_START = {BIG_ENDIAN_PREFIX: BIG_ENDIAN, LITTLE_ENDIAN_PREFIX: LITTLE_ENDIAN}
"""The first four bytes of a binary record file, which hold the length 16 of the first header."""

FORMATTED_START = b" '"
"""The first two characters of a formatted record file."""

STRING_OVERHEAD_BYTES = 64
"""What a `str` and its place in a list take over its characters."""

STRING_LIMIT_BYTES = 256 * 1024 * 1024
"""The most a record of strings may take. No real file comes near it."""


class RecordFile:
    """
    A record file open for reading. It holds one descriptor and an index, never the data.

    One reader is not safe to use from two threads at once on Windows. A file that a live run is
    still writing is read with `refresh`, which indexes what was added since.
    """

    def __init__(self, path: PathOrStr, *, formatted: Boolean | None = None) -> None:
        """
        Opens a file and indexes its records.

        A file that is cut off at its end (a run that was killed) opens: its whole records are
        served, `is_complete` is `False`, and one warning says how many bytes were left out.

        :param path: The file.
        :param formatted: Whether it is text. Detected from the first characters if `None`.
        :raises OutputFormatError: If the file is not a record file, is not of the form given,
            or is damaged before its end.
        :raises UnsafeDataError: If the file is not a regular file.
        :raises OSError: If it cannot be opened.
        """
        self.path = to_path(path)
        """The file."""

        self.source = PositionalFile(self.path)
        """The open file, through which every read goes."""

        self.entries = RecordIndex()
        """The index of the records read so far."""

        self.byte_order: str = BIG_ENDIAN
        """`">"`, or `"<"` for a binary file that was written the other way."""

        self.formatted: Boolean = bool(formatted)
        """Whether the file is text."""

        self.is_complete: Boolean = True
        """`False` when bytes after the last whole record were left out, a cut-off record."""

        self.valid_end: Integer = 0
        """Where the last whole record ends. The bytes after it are not a record."""

        self.line_ending: Integer = 1
        """Bytes of a line ending of a formatted file."""

        try:
            self.detect(formatted=formatted)
            self.scan()
        except BaseException:
            self.source.close()
            raise

        if not self.is_complete:
            logger.warning(
                "The file %s is cut off after %s bytes: %s bytes after its last whole record "
                "were left out.",
                self.path,
                f"{self.valid_end:,}",
                f"{self.source.size - self.valid_end:,}",
            )

    def detect(self, *, formatted: Boolean | None) -> None:
        """
        Finds out whether the file is text and, if not, its byte order.

        :param formatted: What the caller says, `None` to detect.
        :raises OutputFormatError: If the file does not begin as a record file does, or not as
            the caller said.
        """
        head = self.source.read_bytes(offset=0, size=MARKER_BYTES)
        if not head:
            self.formatted = bool(formatted)
            return

        if head[:2] == FORMATTED_START:
            found = True
        elif head in BINARY_START:
            found = False
            self.byte_order = BINARY_START[head]
        elif len(head) < MARKER_BYTES and (
            BIG_ENDIAN_PREFIX.startswith(head) or LITTLE_ENDIAN_PREFIX.startswith(head)
        ):
            found = bool(formatted)
        else:
            raise OutputFormatError(f"The file {str(self.path)!r} is not a record file.")

        if formatted is not None and bool(formatted) != found:
            raise OutputFormatError(
                f"The file {str(self.path)!r} is {'text' if found else 'binary'}, not "
                f"{'text' if formatted else 'binary'}."
            )
        self.formatted = found

    def scan(self) -> None:
        """Indexes the records from where the last whole one ended."""
        result = scan_records(
            source=self.source,
            start=self.valid_end,
            size=self.source.size,
            formatted=self.formatted,
            byte_order=self.byte_order,
        )
        self.entries.extend(result.index)
        self.valid_end = result.end
        self.is_complete = result.complete
        self.line_ending = max(self.line_ending, result.line_ending)

    def refresh(self) -> Integer:
        """
        Indexes what a live run has added since the file was opened or last refreshed.

        :returns: How many records were added.
        """
        before = len(self.entries)
        self.scan()
        return len(self.entries) - before

    def __getitem__(self, name: str) -> "RecordView":
        """
        Finds the first record of a name.

        :param name: The name.
        :returns: A view of it.
        :raises KeyError: If the file has no such record.
        """
        return self.find(name)

    def __contains__(self, name: object) -> Boolean:
        return isinstance(name, str) and bool(self.entries.positions(name).shape[0])

    def find(self, name: str, *, occurrence: Integer = 0) -> "RecordView":
        """
        Finds a record by its name.

        :param name: The name.
        :param occurrence: Which of the records of that name, counted from 0.
        :returns: A view of it.
        :raises KeyError: If the file has no such record.
        """
        positions = self.entries.positions(name)
        if not 0 <= occurrence < positions.shape[0]:
            raise KeyError(f"The file has no record {name!r} (occurrence {occurrence}).")
        return RecordView(file=self, entry=self.entries[int(positions[int(occurrence)])])

    def require(
        self,
        name: str,
        *,
        types: typing.Collection[ElementType],
        at_least: Integer = 1,
        position: Integer | None = None,
    ) -> RecordEntry:
        """
        Finds a record that a reader depends on, and checks that it is what the reader takes it
        for, as the file may be damaged or not be what it claims.

        :param name: The name.
        :param types: The element types it may be of.
        :param at_least: The fewest elements it may hold.
        :param position: The position of the record among the records, if the caller knows it,
            which saves the search for the first of the name.
        :returns: The record.
        :raises OutputFormatError: If it is not there, of another type or too short.
        """
        if position is None:
            positions = self.entries.positions(name)
            if not positions.shape[0]:
                raise OutputFormatError(f"The file {str(self.path)!r} has no {name} record.")
            position = positions[0]

        entry = self.entries[int(position)]  # type: ignore[arg-type]
        if entry.element_type not in types or entry.count < at_least:
            raise OutputFormatError(
                f"The record {name} of {str(self.path)!r} is not what it should be: "
                f"{entry.count} elements of type {entry.element_type.name}."
            )
        return entry

    def read(
        self,
        entry: RecordEntry,
        *,
        start: Integer = 0,
        stop: Integer | None = None,
        out: NumberArray[OneDimension] | None = None,
    ) -> RecordElements:
        """
        Reads the elements of a record, or a part of them.

        A part of a numeric binary record is read from its own blocks only: the position of
        element `e` is `data_offset + 4 + e * size + (e // 1000) * 8`.

        :param entry: The record, from `entries`.
        :param start: The first element to read.
        :param stop: Where to stop, the end of the record if `None`.
        :param out: An array to read into, of the native type of the record and as long as the
            elements asked for. One is made if none is given.
        :returns: An `int32`, `float32` or `float64` array, a boolean array for a logical, a list
            of strings for a string record, an empty array for a message.
        :raises ValidationError: If the range is not within the record, or `out` does not fit.
        :raises UnsafeDataError: If the elements would take more memory than the limit allows.
        :raises OutputFormatError: If a marker is wrong or the file is shorter than its index.
        """
        end = entry.count if stop is None else int(stop)
        first = int(start)
        if not 0 <= first <= end <= entry.count:
            raise ValidationError(
                f"Cannot read elements {first} to {end} of the record {entry.name!r}, which has "
                f"{entry.count}."
            )

        wanted = end - first
        if entry.element_type is ElementType.MESSAGE:
            return np.empty(0, dtype=np.int32)

        if entry.element_type in (ElementType.CHARACTER, ElementType.STRING):
            return typing.cast("list[str]", self.read_whole(entry)[first:end])

        dtype = native_dtype(entry.element_type)
        if wanted * dtype.itemsize > get_array_limit():
            raise UnsafeDataError(
                f"The record {entry.name!r} would take {wanted * dtype.itemsize:,} bytes to read, "
                f"over the limit of {get_array_limit():,}."
            )

        if out is None:
            out = np.empty(wanted, dtype=dtype)
        elif out.shape != (wanted,) or out.dtype != dtype:
            raise ValidationError(
                f"`out` for the record {entry.name!r} must be {wanted} elements of {dtype}, not "
                f"{out.shape} of {out.dtype}."
            )

        if self.formatted or not entry.regular:
            out[...] = typing.cast("NumberArray[OneDimension]", self.read_whole(entry))[first:end]  # type: ignore[assignment]
        elif wanted:
            self.read_blocks(entry, first=first, end=end, out=out)  # type: ignore[arg-type]
        return out  # type: ignore[return-value]

    def read_whole(self, entry: RecordEntry) -> RecordElements:
        """
        Reads every element of a record that is text, a string, or cut into odd blocks.

        :param entry: The record.
        :returns: The elements, as `read` gives them.
        :raises OutputFormatError: If the file is shorter than its index, or a marker is wrong.
        :raises UnsafeDataError: If the record would take more memory than the limit allows.
        """
        needed = entry.end - entry.data_offset
        limit = get_array_limit()
        if entry.element_type in (ElementType.CHARACTER, ElementType.STRING):
            # Each element becomes a `str`, many times its bytes in the file
            needed = max(needed, entry.count * (STRING_OVERHEAD_BYTES + entry.element_size))
            limit = min(limit, STRING_LIMIT_BYTES)

        if needed > limit:
            raise UnsafeDataError(
                f"The record {entry.name!r} would take {needed:,} bytes to read, over the limit "
                f"of {limit:,}."
            )

        raw = self.source.read_bytes(offset=entry.data_offset, size=entry.end - entry.data_offset)
        if len(raw) != entry.end - entry.data_offset:
            raise OutputFormatError(f"The file ends inside the record {entry.name!r}.")

        if self.formatted:
            return decode_values(
                text=raw,
                element_type=entry.element_type,
                element_size=entry.element_size,
                count=entry.count,
                name=entry.name,
            )

        data = join_blocks(
            raw=raw,
            count=entry.count,
            element_size=entry.element_size,
            byte_order=self.byte_order,
            name=entry.name,
        )
        if entry.element_type in (ElementType.CHARACTER, ElementType.STRING):
            width = entry.element_size
            return [
                data[at : at + width].decode("ascii", errors="replace").rstrip(" ")
                for at in range(0, len(data), width)
            ]

        code = f"{self.byte_order}{STRUCT_CODES[entry.element_type]}"
        values = np.frombuffer(data, dtype=code)
        if entry.element_type is ElementType.LOGICAL:
            return typing.cast("BooleanArray[OneDimension]", values != 0)
        return typing.cast(
            "NumberArray[OneDimension]", values.astype(native_dtype(entry.element_type))
        )

    def read_blocks(
        self,
        entry: RecordEntry,
        *,
        first: Integer,
        end: Integer,
        out: NumberArray[OneDimension],
    ) -> None:
        """
        Reads the elements of a numeric binary record with standard blocks, a buffer at a time,
        so that however long the record is, it needs about a megabyte beyond `out`.

        :param entry: The record.
        :param first: The first element.
        :param end: Where to stop.
        :param out: Where the elements go.
        :raises OutputFormatError: If the file is shorter than its index, or a marker is wrong.
        """
        limit = block_elements(entry.element_type)
        size = element_bytes(element_type=entry.element_type, element_size=entry.element_size)
        stride = limit * size + 2 * MARKER_BYTES
        first_block = first // limit
        last_block = (end - 1) // limit
        blocks_here = min(BLOCKS_PER_BUFFER, last_block - first_block + 1)
        buffer = np.empty(blocks_here * stride, dtype=np.uint8)
        dtype = native_dtype(entry.element_type)
        scratch: NumberArray[OneDimension] | None = None

        for chunk_first in range(first_block, last_block + 1, BLOCKS_PER_BUFFER):
            chunk_last = min(chunk_first + BLOCKS_PER_BUFFER, last_block + 1)
            low = chunk_first * limit
            high = min(entry.count, chunk_last * limit)
            blocks = chunk_last - chunk_first
            length = (high - low) * size + 2 * MARKER_BYTES * blocks
            raw = buffer[:length]
            got = self.source.read_into(
                offset=entry.data_offset + chunk_first * stride, buffer=raw
            )
            if got != length:
                raise OutputFormatError(f"The file ends inside the record {entry.name!r}.")

            if low >= first and high <= end:
                target = as_number_vector(out[low - first : high - first])
                decode_numeric(
                    raw=raw,
                    element_type=entry.element_type,
                    byte_order=self.byte_order,
                    elements=high - low,
                    out=target,
                    name=entry.name,
                )
            else:
                if scratch is None or scratch.shape[0] < high - low:
                    scratch = np.empty(min(entry.count, limit * BLOCKS_PER_BUFFER), dtype=dtype)

                decode_numeric(
                    raw=raw,
                    element_type=entry.element_type,
                    byte_order=self.byte_order,
                    elements=high - low,
                    out=scratch[: high - low],  # type: ignore[arg-type]
                    name=entry.name,
                )
                lo, hi = max(low, first), min(high, end)
                out[lo - first : hi - first] = scratch[lo - low : hi - low]  # type: ignore[index]

    def close(self) -> None:
        """Closes the file. Closing it again does nothing."""
        self.source.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception: typing.Any) -> None:
        self.close()


class RecordView:
    """One record that is read when asked for: `view.read()`, `view[10:20]`, `len(view)`."""

    __slots__ = ("entry", "file")

    def __init__(self, *, file: RecordFile, entry: RecordEntry) -> None:
        """
        :param file: The file the record is in.
        :param entry: The record.
        """
        self.file = file
        """The file the record is in."""

        self.entry = entry
        """Where the record is, and what it holds."""

    def __len__(self) -> int:
        return int(self.entry.count)

    def read(self, *, out: NumberArray[OneDimension] | None = None) -> RecordElements:
        """
        Reads every element.

        :param out: An array to read into, as `RecordFile.read` takes.
        :returns: The elements, as `RecordFile.read` gives them.
        """
        return self.file.read(self.entry, out=out)

    def __getitem__(self, selection: slice | int) -> typing.Any:
        """
        Reads a part of the record, from its own blocks only.

        :param selection: A slice with a step of 1, or the position of one element.
        :returns: The elements of the slice, or the one element.
        :raises ValidationError: If the step is not 1.
        :raises IndexError: If a position is out of range.
        """
        if isinstance(selection, slice):
            first, stop, step = selection.indices(len(self))
            if step != 1:
                raise ValidationError("A slice of a record must have a step of 1.")
            return self.file.read(self.entry, start=first, stop=max(first, stop))

        position = int(selection) + len(self) if selection < 0 else int(selection)
        if not 0 <= position < len(self):
            raise IndexError("An element of a record is out of range.")
        return self.file.read(self.entry, start=position, stop=position + 1)[0]
