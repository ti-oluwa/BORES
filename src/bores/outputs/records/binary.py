"""
Encoding and decoding of the blocks of a binary record file, with NumPy and no Python loop over
the elements.

A numeric record is written as whole blocks that fill a reused buffer of about a megabyte, so the
conversion from `float64` to the `float32` of the file happens in the assignment into the buffer
and no second copy of the array is made. Reading is the reverse, and checks the markers of every
block in a buffer at once.
"""

import functools
import struct
import typing

import numpy as np

from bores.errors import OutputFormatError, ValidationError
from bores.outputs.records.types import (
    HEADER_PAYLOAD_BYTES,
    MARKER_BYTES,
    MAXIMUM_ELEMENTS_PER_HEADER,
    NAME_WIDTH,
    ElementType,
    block_elements,
    element_bytes,
    format_tag,
)
from bores.types import Integer, NumberArray, OneDimension

__all__ = [
    "BIG_ENDIAN",
    "BLOCKS_PER_BUFFER",
    "LITTLE_ENDIAN",
    "check_blocks",
    "decode_header",
    "decode_numeric",
    "encode_header",
    "encode_strings",
    "iter_encoded_blocks",
    "join_blocks",
    "new_buffer",
    "prepare_numeric",
]

BIG_ENDIAN = ">"
"""The byte order of a record file by convention."""

LITTLE_ENDIAN = "<"
"""The byte order of a record file that a program on a little-endian machine wrote its own way."""

BLOCKS_PER_BUFFER: Integer = 256
"""How many full blocks one buffer holds, which is about a megabyte for numbers."""

STRUCT_CODES: dict[ElementType, str] = {
    ElementType.INTEGER: "i4",
    ElementType.REAL: "f4",
    ElementType.DOUBLE: "f8",
    ElementType.LOGICAL: "i4",
}
"""The NumPy code of each numeric type as the file holds it, without the byte order."""

INTEGER_RANGE = np.iinfo(np.int32)
"""The range of the integers a record can hold."""


@functools.lru_cache(maxsize=32)
def block_dtype(*, element_type: ElementType, elements: Integer, byte_order: str) -> typing.Any:
    """
    Builds the NumPy type of one block of a numeric record: the marker, the elements, the marker.

    :param element_type: The type of the elements.
    :param elements: How many elements the block holds.
    :param byte_order: `">"` or `"<"`.
    :returns: A structured type with the fields `head`, `data` and `tail`.
    """
    code = STRUCT_CODES[element_type]
    return np.dtype([
        ("head", f"{byte_order}i4"),
        ("data", f"{byte_order}{code}", (int(elements),)),
        ("tail", f"{byte_order}i4"),
    ])


def encode_header(
    *, name: str, count: Integer, element_type: ElementType, element_size: Integer
) -> bytes:
    """
    Builds the header of a record, markers included, in big-endian order.

    :param name: The name, of up to 8 ASCII characters.
    :param count: How many elements the record has.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :returns: The 24 bytes of the header.
    :raises ValidationError: If the name is too long or not ASCII, or the count is more than a
        header can hold.
    """
    if len(name) > NAME_WIDTH or not name.isascii() or not name.isprintable():
        raise ValidationError(
            f"The name {name!r} of a record must have at most {NAME_WIDTH} printable ASCII "
            "characters."
        )
    if not 0 <= count <= MAXIMUM_ELEMENTS_PER_HEADER:
        raise ValidationError(
            f"The record {name!r} has {count:,} elements, but a record has at most "
            f"{MAXIMUM_ELEMENTS_PER_HEADER:,}."
        )
    tag = format_tag(element_type=element_type, element_size=element_size)
    return struct.pack(
        ">i8si4si",
        HEADER_PAYLOAD_BYTES,
        name.ljust(NAME_WIDTH).encode("ascii"),
        int(count),
        tag.encode("ascii"),
        HEADER_PAYLOAD_BYTES,
    )


def decode_header(
    *, header: bytes | memoryview, byte_order: str = BIG_ENDIAN
) -> tuple[str, int, str]:
    """
    Reads a header of 24 bytes.

    :param header: The 24 bytes, markers included.
    :param byte_order: `">"` or `"<"`.
    :returns: The name without its trailing blanks, the count as the header holds it, and the
        four-character tag.
    :raises OutputFormatError: If a marker is not 16, or the name or tag is not ASCII.
    """
    head, name, count, tag, tail = struct.unpack(f"{byte_order}i8si4si", bytes(header))
    if head != HEADER_PAYLOAD_BYTES or tail != HEADER_PAYLOAD_BYTES:
        raise OutputFormatError(
            f"A record header must be {HEADER_PAYLOAD_BYTES} bytes between its markers, not "
            f"{head} and {tail}."
        )
    try:
        return name.decode("ascii").rstrip(" "), count, tag.decode("ascii")
    except UnicodeDecodeError as error:
        raise OutputFormatError("A record header holds characters that are not ASCII.") from error


def prepare_numeric(
    *, values: typing.Any, element_type: ElementType, name: str
) -> NumberArray[OneDimension]:
    """
    Turns the values of a numeric record into a flat array, and checks that the file can hold them.

    The type of the file is never guessed from the array: a `float64` array is written as `REAL`
    when the caller says `REAL`, never as `DOUB`.

    :param values: The elements.
    :param element_type: The type they are written as.
    :param name: The name of the record, for the error.
    :returns: A one-dimensional array that shares the memory of `values` when it can.
    :raises ValidationError: If an `INTEGER` record is given floats, or a value does not fit in
        the type of the file.
    """
    array = np.asarray(values)
    if array.ndim != 1:
        array = array.reshape(-1)
    kind = array.dtype.kind
    if kind not in "biuf":
        raise ValidationError(
            f"The record {name!r} needs numbers, but got an array of {array.dtype}."
        )
    if element_type is ElementType.INTEGER:
        if kind == "f":
            raise ValidationError(
                f"The record {name!r} is an INTE record, but got floating-point numbers."
            )
        wide = array.dtype.itemsize > 4 or (kind == "u" and array.dtype.itemsize == 4)
        if array.size and kind != "b" and wide:
            low, high = int(array.min()), int(array.max())
            if low < INTEGER_RANGE.min or high > INTEGER_RANGE.max:
                raise ValidationError(
                    f"The record {name!r} is an INTE record, but holds {low} to {high}, which "
                    "does not fit in 32 bits."
                )
    return typing.cast("NumberArray[OneDimension]", array)


def encode_strings(*, values: typing.Sequence[str], element_size: Integer, name: str) -> bytes:
    """
    Joins strings into the bytes of a string record, each padded with blanks to its width.

    :param values: The strings.
    :param element_size: The characters of one element.
    :param name: The name of the record, for the error.
    :returns: `len(values) * element_size` bytes.
    :raises ValidationError: If a string is longer than the width or is not ASCII.
    """
    pieces: list[bytes] = []
    for value in values:
        text = str(value)
        if len(text) > element_size or not text.isascii():
            raise ValidationError(
                f"The record {name!r} holds {text!r}, which is not ASCII or has more than "
                f"{element_size} characters."
            )
        pieces.append(text.ljust(element_size).encode("ascii"))
    return b"".join(pieces)


def iter_encoded_blocks(
    *,
    values: typing.Any,
    element_type: ElementType,
    element_size: Integer,
    name: str,
    buffer: typing.Any | None = None,
) -> typing.Iterator[typing.Any]:
    """
    Encodes the data blocks of a record, big-endian, one buffer at a time.

    The buffers that are yielded are reused: write each before asking for the next.

    :param values: The elements: an array for a numeric type, strings for a string type.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :param name: The name of the record, for the errors.
    :param buffer: An array of `BLOCKS_PER_BUFFER` blocks to reuse across records, from
        `new_buffer`. One is made if none is given.
    :yields: Buffers of bytes, in file order, markers included.
    :raises ValidationError: If a value does not fit the type of the file: an integer over 32
        bits, a number too large for a `REAL`, a string too long.
    """
    if element_type is ElementType.MESSAGE:
        return

    if element_type in (ElementType.CHARACTER, ElementType.STRING):
        width = element_bytes(element_type=element_type, element_size=element_size)
        data = encode_strings(values=values, element_size=width, name=name)
        limit = block_elements(element_type)
        step = limit * width
        for start in range(0, len(data), step):
            piece = data[start : start + step]
            marker = struct.pack(">i", len(piece))
            yield marker + piece + marker
        return

    array = prepare_numeric(values=values, element_type=element_type, name=name)
    count = int(array.shape[0])
    limit = block_elements(element_type)
    size = element_bytes(element_type=element_type, element_size=element_size)
    full, remainder = divmod(count, limit)

    if full:
        dtype = block_dtype(element_type=element_type, elements=limit, byte_order=BIG_ENDIAN)
        blocks = buffer if buffer is not None else np.empty(BLOCKS_PER_BUFFER, dtype=dtype)
        for first in range(0, full, BLOCKS_PER_BUFFER):
            chunk = min(BLOCKS_PER_BUFFER, full - first)
            view = blocks[:chunk]
            source = array[first * limit : (first + chunk) * limit].reshape(chunk, limit)
            fill_blocks(view=view, source=source, element_type=element_type, size=size, name=name)
            yield memoryview(view.reshape(-1).view(np.uint8))

    if remainder:
        dtype = block_dtype(element_type=element_type, elements=remainder, byte_order=BIG_ENDIAN)
        last = np.empty(1, dtype=dtype)
        source = array[full * limit :].reshape(1, remainder)
        fill_blocks(view=last, source=source, element_type=element_type, size=size, name=name)
        yield memoryview(last.view(np.uint8))


def new_buffer(element_type: ElementType) -> typing.Any:
    """
    Makes a buffer that `iter_encoded_blocks` can reuse for every record of one numeric type.

    :param element_type: The type of the elements.
    :returns: An uninitialised structured array of `BLOCKS_PER_BUFFER` full blocks.
    """
    dtype = block_dtype(
        element_type=element_type,
        elements=block_elements(element_type),
        byte_order=BIG_ENDIAN,
    )
    return np.empty(BLOCKS_PER_BUFFER, dtype=dtype)


def fill_blocks(
    *,
    view: typing.Any,
    source: typing.Any,
    element_type: ElementType,
    size: Integer,
    name: str,
) -> None:
    """
    Fills blocks with the markers and the converted elements.

    :param view: A structured array of blocks to fill.
    :param source: The elements, shaped `(blocks, elements)`.
    :param element_type: The type of the elements.
    :param size: Bytes of one element.
    :param name: The name of the record, for the error.
    :raises ValidationError: If a finite value overflows a `REAL` into infinity.
    """
    length = size * source.shape[1]
    view["head"] = length
    view["tail"] = length
    data = view["data"]
    if element_type is ElementType.LOGICAL:
        data[...] = source != 0
        np.negative(data, out=data)
        return
    with np.errstate(over="ignore", invalid="ignore"):
        data[...] = source
    if element_type is ElementType.REAL and np.isinf(data).any():
        made = int(np.isinf(data).sum())
        had = int(np.isinf(source).sum()) if source.dtype.kind == "f" else 0
        if made != had:
            raise ValidationError(
                f"The record {name!r} holds a value too large for a REAL, which would become "
                "infinite in the file. Write it as DOUB."
            )


def check_blocks(*, view: typing.Any, elements: Integer, size: Integer, name: str) -> None:
    """
    Checks that every block of a buffer starts and ends with its length.

    :param view: A structured array of blocks.
    :param elements: How many elements each block must hold.
    :param size: Bytes of one element.
    :param name: The name of the record, for the error.
    :raises OutputFormatError: If a marker is not the length of its block.
    """
    length = int(elements) * int(size)
    if (view["head"] != length).any() or (view["tail"] != length).any():
        raise OutputFormatError(
            f"A block of the record {name!r} does not begin and end with its length of "
            f"{length} bytes."
        )


def decode_numeric(
    *,
    raw: typing.Any,
    element_type: ElementType,
    byte_order: str,
    elements: Integer,
    out: NumberArray[OneDimension],
    name: str,
) -> None:
    """
    Decodes blocks that were read into a buffer, into an array, after checking every marker.

    The blocks are all full, except the last, which may hold fewer elements: the number of
    elements to decode says how many. The first element of `raw` is the marker of the first block.

    :param raw: The bytes of the blocks, markers included, as a NumPy array of bytes.
    :param element_type: The type of the elements.
    :param byte_order: `">"` or `"<"`.
    :param elements: How many elements `raw` holds.
    :param out: Where the elements go, of the native type and `elements` long.
    :param name: The name of the record, for the errors.
    :raises OutputFormatError: If a marker is not the length of its block, or `raw` is not as
        long as the blocks need.
    """
    limit = block_elements(element_type)
    size = element_bytes(element_type=element_type, element_size=0)
    full, remainder = divmod(int(elements), limit)
    stride = limit * size + 2 * MARKER_BYTES
    needed = full * stride + (remainder * size + 2 * MARKER_BYTES if remainder else 0)
    if raw.shape[0] != needed:
        raise OutputFormatError(
            f"The record {name!r} has {raw.shape[0]} bytes of blocks where {needed} are needed."
        )
    if full:
        dtype = block_dtype(element_type=element_type, elements=limit, byte_order=byte_order)
        blocks = raw[: full * stride].view(dtype)
        check_blocks(view=blocks, elements=limit, size=size, name=name)
        store(
            data=blocks["data"],
            out=out[: full * limit].reshape(full, limit),
            element_type=element_type,
        )
    if remainder:
        dtype = block_dtype(element_type=element_type, elements=remainder, byte_order=byte_order)
        last = raw[full * stride :].view(dtype)
        check_blocks(view=last, elements=remainder, size=size, name=name)
        store(
            data=last["data"],
            out=out[full * limit :].reshape(1, remainder),
            element_type=element_type,
        )


def store(*, data: typing.Any, out: typing.Any, element_type: ElementType) -> None:
    """
    Copies decoded elements into the output array, turning a logical into a boolean.

    :param data: The elements as the file holds them.
    :param out: The destination, of the same shape.
    :param element_type: The type of the elements.
    """
    if element_type is ElementType.LOGICAL:
        np.not_equal(data, 0, out=out)
    else:
        out[...] = data


def join_blocks(
    *, raw: bytes, count: Integer, element_size: Integer, byte_order: str, name: str
) -> bytes:
    """
    Joins the data of a record's blocks, whatever sizes they have, after checking every marker.

    :param raw: The bytes of all the blocks of the record, markers included.
    :param count: How many elements the record has.
    :param element_size: Bytes of one element.
    :param byte_order: `">"` or `"<"`.
    :param name: The name of the record, for the errors.
    :returns: The bytes of the elements, `count * element_size` of them.
    :raises OutputFormatError: If a block is not a whole number of elements, holds more than the
        record has left, is cut off, or does not end with the length it began with.
    """
    code = f"{byte_order}i"
    pieces: list[bytes] = []
    position = 0
    remaining = int(count)
    while remaining > 0:
        if element_size <= 0 or position + MARKER_BYTES > len(raw):
            raise OutputFormatError(f"The record {name!r} ends before its elements do.")
        length = struct.unpack_from(code, raw, position)[0]
        if length <= 0 or length % element_size or length // element_size > remaining:
            raise OutputFormatError(
                f"The record {name!r} has a block of {length} bytes that does not fit its elements."
            )
        stop = position + MARKER_BYTES + length
        if stop + MARKER_BYTES > len(raw) or struct.unpack_from(code, raw, stop)[0] != length:
            raise OutputFormatError(
                f"A block of the record {name!r} does not end with the length it began with."
            )
        pieces.append(raw[position + MARKER_BYTES : stop])
        position = stop + MARKER_BYTES
        remaining -= length // element_size
    if position != len(raw):
        raise OutputFormatError(f"The record {name!r} has bytes after its last block.")
    return b"".join(pieces)
