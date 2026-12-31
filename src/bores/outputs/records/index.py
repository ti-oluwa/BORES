"""
The index of a record file: where each record is, found by hopping from header to header.

Building the index reads only the headers. A header says how many elements follow and of what
type, so the size of the data is known and the next header is one hop away. The hop trusts that
the blocks have the standard sizes and checks the markers at the two ends of the data. If they do
not fit, the blocks of that record are followed one by one, so a file that was cut into other
blocks still reads.
"""

import array
import struct
import typing

import attrs
import numpy as np

from bores.errors import OutputFormatError
from bores.outputs.records.binary import decode_header
from bores.outputs.records.formatted import (
    HEADER_LINE_CHARACTERS,
    decode_header_line,
    formatted_data_bytes,
)
from bores.outputs.records.source import PositionalFile
from bores.outputs.records.types import (
    HEADER_BYTES,
    MARKER_BYTES,
    MAXIMUM_RECORDS,
    NAME_WIDTH,
    ElementType,
    RecordEntry,
    block_elements,
    data_bytes,
    element_bytes,
    parse_tag,
)
from bores.types import Boolean, BooleanArray, IntArray, Integer, OneDimension

__all__ = ["RecordIndex", "ScanResult", "scan_records"]

WINDOW_BYTES: Integer = 65536
"""How many bytes the scan reads at once, so that small records cost one read for many headers."""

ELEMENT_TYPES: tuple[ElementType, ...] = tuple(ElementType)
"""The element types, in the order of the codes an index keeps."""

TYPE_CODES: dict[ElementType, int] = {kind: code for code, kind in enumerate(ELEMENT_TYPES)}
"""The code an index keeps for each element type."""

EXTENDED_COUNT_TAG = "X231"
"""The tag of the header that comes before a record of 2^31 elements or more."""


def empty_column(dtype: typing.Any) -> typing.Any:
    """
    Makes an empty column of an index.

    :param dtype: The NumPy type of the column.
    :returns: A one-dimensional array with no element.
    """
    return np.empty(0, dtype=dtype)


@attrs.define(kw_only=True, slots=True)
class RecordIndex:
    """
    Where the records of a file are, kept as columns of NumPy arrays.

    A long summary file has 100,000 records, and an object for each would cost more than the
    data, so a `RecordEntry` is made only when one is asked for.
    """

    names: typing.Any = attrs.field(factory=lambda: empty_column("S8"))
    """The names, as 8 bytes padded with blanks."""

    codes: IntArray[OneDimension] = attrs.field(factory=lambda: empty_column(np.uint8))
    """The element type of each record, as its position in `ELEMENT_TYPES`."""

    sizes: IntArray[OneDimension] = attrs.field(factory=lambda: empty_column(np.int16))
    """Bytes of one element of each record."""

    counts: IntArray[OneDimension] = attrs.field(factory=lambda: empty_column(np.int64))
    """How many elements each record has."""

    offsets: IntArray[OneDimension] = attrs.field(factory=lambda: empty_column(np.int64))
    """Where the header of each record is."""

    data_offsets: IntArray[OneDimension] = attrs.field(factory=lambda: empty_column(np.int64))
    """Where the first data block of each record is."""

    ends: IntArray[OneDimension] = attrs.field(factory=lambda: empty_column(np.int64))
    """Where each record ends."""

    regular: BooleanArray[OneDimension] = attrs.field(factory=lambda: empty_column(np.bool_))
    """Whether the blocks of each record have the standard sizes."""

    def __len__(self) -> int:
        return int(self.counts.shape[0])

    def __getitem__(self, position: int) -> RecordEntry:
        """
        Builds the entry of one record.

        :param position: Its position in the file, counted from 0. Negative counts from the end.
        :returns: The entry.
        :raises IndexError: If there is no such record.
        """
        total = len(self)
        at = position + total if position < 0 else position
        if not 0 <= at < total:
            raise IndexError("A record index is out of range.")
        return RecordEntry(
            name=bytes(self.names[at]).decode("ascii").rstrip(" "),
            element_type=ELEMENT_TYPES[int(self.codes[at])],
            element_size=int(self.sizes[at]),
            count=int(self.counts[at]),
            offset=int(self.offsets[at]),
            data_offset=int(self.data_offsets[at]),
            end=int(self.ends[at]),
            regular=bool(self.regular[at]),
        )

    def __iter__(self) -> typing.Iterator[RecordEntry]:
        return (self[position] for position in range(len(self)))

    def positions(self, name: str) -> IntArray[OneDimension]:
        """
        Finds every record of a name.

        :param name: The name, without trailing blanks.
        :returns: Their positions in the file, in order.
        """
        padded = name.ljust(NAME_WIDTH).encode("ascii", errors="replace")
        return typing.cast("IntArray[OneDimension]", np.flatnonzero(self.names == padded))

    def extend(self, other: "RecordIndex") -> None:
        """
        Adds the records of an index that was built from where this one ends.

        :param other: The records to add.
        """
        if not len(other):
            return
        self.names = np.concatenate((self.names, other.names))
        self.codes = np.concatenate((self.codes, other.codes))  # type: ignore[arg-type]
        self.sizes = np.concatenate((self.sizes, other.sizes))  # type: ignore[arg-type]
        self.counts = np.concatenate((self.counts, other.counts))  # type: ignore[arg-type]
        self.offsets = np.concatenate((self.offsets, other.offsets))  # type: ignore[arg-type]
        self.data_offsets = np.concatenate((self.data_offsets, other.data_offsets))  # type: ignore[arg-type]
        self.ends = np.concatenate((self.ends, other.ends))  # type: ignore[arg-type]
        self.regular = np.concatenate((self.regular, other.regular))  # type: ignore[arg-type]

    def truncate(self, *, records: Integer) -> None:
        """
        Drops every record after the first ones.

        :param records: How many records to keep.
        """
        keep = int(records)
        self.names = self.names[:keep]
        self.codes = self.codes[:keep]  # type: ignore[arg-type]
        self.sizes = self.sizes[:keep]  # type: ignore[arg-type]
        self.counts = self.counts[:keep]  # type: ignore[arg-type]
        self.offsets = self.offsets[:keep]  # type: ignore[arg-type]
        self.data_offsets = self.data_offsets[:keep]  # type: ignore[arg-type]
        self.ends = self.ends[:keep]  # type: ignore[arg-type]
        self.regular = self.regular[:keep]  # type: ignore[arg-type]


@attrs.frozen(kw_only=True, slots=True)
class ScanResult:
    """What a scan of a file found from a given position."""

    index: RecordIndex
    """The records that were whole."""

    end: Integer
    """Where the last whole record ends, or the position the scan began at if there was none."""

    complete: Boolean
    """`False` if bytes were left after the last whole record: a record that was cut off."""

    line_ending: Integer = 1
    """Bytes of a line ending in a formatted file, 1 or 2."""


class ReadWindow:
    """A stretch of the file that was read at once, so that nearby headers cost no more reads."""

    __slots__ = ("data", "source", "start")

    def __init__(self, source: PositionalFile) -> None:
        """
        :param source: The file to read from.
        """
        self.source = source
        """The file."""

        self.start: Integer = 0
        """Where the window begins in the file."""

        self.data: bytes = b""
        """The bytes of the window."""

    def get(self, *, offset: Integer, length: Integer) -> bytes:
        """
        Reads bytes at a position, from the window when it holds them.

        :param offset: Where to start.
        :param length: How many bytes.
        :returns: The bytes, fewer than asked for if the file ends first.
        """
        first = int(offset) - self.start
        if 0 <= first and first + length <= len(self.data):
            return self.data[first : first + length]

        self.data = self.source.read_bytes(offset=offset, size=max(int(length), WINDOW_BYTES))
        self.start = int(offset)
        return self.data[:length]


def scan_records(
    *,
    source: PositionalFile,
    start: Integer,
    size: Integer,
    formatted: Boolean,
    byte_order: str,
    maximum_records: Integer = MAXIMUM_RECORDS,
) -> ScanResult:
    """
    Indexes the whole records of a file from a position, reading only their headers.

    :param source: The file.
    :param start: Where a record begins, 0 for the first.
    :param size: The size of the file to scan up to.
    :param formatted: Whether the file is text.
    :param byte_order: `">"` or `"<"` for a binary file.
    :param maximum_records: The most records to take.
    :returns: The records, and where the last whole one ends.
    :raises OutputFormatError: If a header or a block marker is not what it must be, a type is
        unknown or a count is negative, or there are more records than `maximum_records`.
    """
    window = ReadWindow(source)
    # Typed arrays keep one machine number for each value, where a list keeps an object
    names = bytearray()
    codes = array.array("B")
    sizes = array.array("h")
    counts = array.array("q")
    offsets = array.array("q")
    data_offsets = array.array("q")
    ends = array.array("q")
    regular = array.array("B")
    position = int(start)
    line_ending = 1
    complete = True

    while position < size:
        if len(counts) >= maximum_records:
            raise OutputFormatError(f"The file has more than {maximum_records:,} records.")

        if formatted:
            head = window.get(offset=position, length=HEADER_LINE_CHARACTERS + 2)
            if len(head) < HEADER_LINE_CHARACTERS + 1:
                complete = False
                break

            name, count, tag = decode_header_line(head[:HEADER_LINE_CHARACTERS])
            if head[HEADER_LINE_CHARACTERS : HEADER_LINE_CHARACTERS + 2] == b"\r\n":
                line_ending = 2
            elif head[HEADER_LINE_CHARACTERS : HEADER_LINE_CHARACTERS + 1] != b"\n":
                raise OutputFormatError("A header line is not followed by a line ending.")
            data_offset = position + HEADER_LINE_CHARACTERS + line_ending
        else:
            head = window.get(offset=position, length=HEADER_BYTES)
            if len(head) < HEADER_BYTES:
                complete = False
                break

            name, count, tag = decode_header(header=head, byte_order=byte_order)
            data_offset = position + HEADER_BYTES
            if tag == EXTENDED_COUNT_TAG:
                second = window.get(offset=data_offset, length=HEADER_BYTES)
                if len(second) < HEADER_BYTES:
                    complete = False
                    break

                again, low, tag = decode_header(header=second, byte_order=byte_order)
                if count >= 0 or again != name or low < 0:
                    raise OutputFormatError(f"The record {name!r} has a bad extended count.")

                count = -count * 2**31 + low
                data_offset += HEADER_BYTES

        if count < 0:
            raise OutputFormatError(f"The record {name!r} has {count} elements.")
        element_type, element_size = parse_tag(tag)

        is_regular = True
        if formatted:
            end = data_offset + formatted_data_bytes(
                count=count,
                element_type=element_type,
                element_size=element_size,
                line_ending=line_ending,
            )
            if end > size:
                complete = False
                break
        else:
            end = data_offset + data_bytes(
                count=count, element_type=element_type, element_size=element_size
            )
            if end > size:
                complete = False
                break

            if count and not markers_fit(
                window=window,
                data_offset=data_offset,
                end=end,
                count=count,
                element_type=element_type,
                element_size=element_size,
                byte_order=byte_order,
            ):
                is_regular = False
                end = follow_blocks(
                    window=window,
                    data_offset=data_offset,
                    count=count,
                    element_size=element_bytes(
                        element_type=element_type, element_size=element_size
                    ),
                    size=size,
                    byte_order=byte_order,
                    name=name,
                )
                if end is None:
                    complete = False
                    break

        names += name.ljust(NAME_WIDTH).encode("ascii")
        codes.append(TYPE_CODES[element_type])
        sizes.append(element_bytes(element_type=element_type, element_size=element_size))
        counts.append(count)
        offsets.append(position)
        data_offsets.append(data_offset)
        ends.append(end)
        regular.append(1 if is_regular else 0)
        position = end

    index = RecordIndex(
        names=np.frombuffer(bytes(names), dtype="S8"),
        codes=np.frombuffer(codes, dtype=np.uint8),  # type: ignore[arg-type]
        sizes=np.frombuffer(sizes, dtype=np.int16),  # type: ignore[arg-type]
        counts=np.frombuffer(counts, dtype=np.int64),  # type: ignore[arg-type]
        offsets=np.frombuffer(offsets, dtype=np.int64),  # type: ignore[arg-type]
        data_offsets=np.frombuffer(data_offsets, dtype=np.int64),  # type: ignore[arg-type]
        ends=np.frombuffer(ends, dtype=np.int64),  # type: ignore[arg-type]
        regular=np.frombuffer(regular, dtype=np.bool_),  # type: ignore[arg-type]
    )
    return ScanResult(
        index=index,
        end=int(ends[-1]) if ends else int(start),
        complete=complete,
        line_ending=line_ending,
    )


def markers_fit(
    *,
    window: ReadWindow,
    data_offset: Integer,
    end: Integer,
    count: Integer,
    element_type: ElementType,
    element_size: Integer,
    byte_order: str,
) -> Boolean:
    """
    Checks the markers at the two ends of a record's data against the standard block sizes.

    :param window: The reader of the file.
    :param data_offset: Where the first block begins.
    :param end: Where the last block ends, as the standard sizes put it.
    :param count: How many elements the record has.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :param byte_order: `">"` or `"<"`.
    :returns: Whether the first block begins with the length of a full block (or of all the
        elements, if fewer) and the last block ends with the length of the elements it holds.
    """
    limit = block_elements(element_type)
    each = element_bytes(element_type=element_type, element_size=element_size)
    first = min(int(count), limit) * each
    last = (int(count) % limit or limit) * each
    format_code = f"{byte_order}i"
    opening = window.get(offset=data_offset, length=MARKER_BYTES)
    closing = window.get(offset=end - MARKER_BYTES, length=MARKER_BYTES)

    if len(opening) < MARKER_BYTES or len(closing) < MARKER_BYTES:
        return False
    if struct.unpack(format_code, opening)[0] != first:
        return False
    if struct.unpack(format_code, closing)[0] != last:
        return False

    # The leading marker of the last block, which stands one block's length before its trailing one
    begin = window.get(offset=end - 2 * MARKER_BYTES - last, length=MARKER_BYTES)
    return len(begin) == MARKER_BYTES and struct.unpack(format_code, begin)[0] == last


def follow_blocks(
    *,
    window: ReadWindow,
    data_offset: Integer,
    count: Integer,
    element_size: Integer,
    size: Integer,
    byte_order: str,
    name: str,
) -> Integer | None:
    """
    Finds where a record ends by following its blocks one by one, for a record that another
    program cut into blocks of other sizes.

    :param window: The reader of the file.
    :param data_offset: Where the first block begins.
    :param count: How many elements the record has.
    :param element_size: Bytes of one element.
    :param size: The size of the file.
    :param byte_order: `">"` or `"<"`.
    :param name: The name of the record, for the errors.
    :returns: Where the record ends, or `None` if the file ends before it does.
    :raises OutputFormatError: If a block is not a whole number of elements, holds more than the
        record has left, or does not end with the length it began with.
    """
    format_code = f"{byte_order}i"
    remaining = int(count)
    position = int(data_offset)
    if element_size <= 0:
        raise OutputFormatError(f"The record {name!r} has blocks that cannot be followed.")

    while remaining > 0:
        opening = window.get(offset=position, length=MARKER_BYTES)
        if len(opening) < MARKER_BYTES:
            return None

        length = struct.unpack(format_code, opening)[0]
        if length <= 0 or length % element_size or length // element_size > remaining:
            raise OutputFormatError(
                f"The record {name!r} has a block of {length} bytes that does not fit its elements."
            )

        position += 2 * MARKER_BYTES + length
        if position > size:
            return None

        closing = window.get(offset=position - MARKER_BYTES, length=MARKER_BYTES)
        if struct.unpack(format_code, closing)[0] != length:
            raise OutputFormatError(
                f"A block of the record {name!r} does not end with the length it began with."
            )
        remaining -= length // element_size
    return position
