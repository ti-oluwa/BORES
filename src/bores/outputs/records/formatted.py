"""
The text twin of a record file: the same records, written as fixed-width Fortran lines.

A header is one line, `' NAME    '  COUNT 'TYPE'`. The elements follow, a fixed number to a line, in
fields of a fixed width, so the size of a record in bytes is known from its header and an index can
hop from record to record as it does in a binary file. The lines also break after every 1000
numbers (105 strings), like the blocks of a binary file.
"""

import math
import re
import typing

import numpy as np

from bores.errors import OutputFormatError, ValidationError
from bores.outputs.records.types import (
    MAXIMUM_ELEMENTS_PER_HEADER,
    NAME_WIDTH,
    ElementType,
    RecordElements,
    block_elements,
    format_tag,
    native_dtype,
)
from bores.types import BooleanArray, Integer, Number, NumberArray, OneDimension

__all__ = [
    "HEADER_LINE_CHARACTERS",
    "decode_header_line",
    "decode_values",
    "encode_header_line",
    "encode_values",
    "field_layout",
    "format_number",
    "formatted_data_bytes",
]

HEADER_LINE_CHARACTERS: Integer = 30
"""Characters of a header line, without its line ending."""

NUMBER_CHARACTERS = b" 0123456789.+-EeDdNaIinfty"
"""The characters a number field may hold: digits, signs, exponent letters, and NaN and infinity."""

DROPPED_EXPONENT = re.compile(rb"(?<=\d)([+-]\d{3})")
"""A three-digit exponent, which is written without its letter: `0.1D-100` is `0.1-100`."""

INTEGER_RANGE = np.iinfo(np.int32)
"""The range of the integers a record can hold."""


def field_layout(*, element_type: ElementType, element_size: Integer) -> tuple[int, int]:
    """
    Gives how the elements of a record sit in its lines.

    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :returns: How many elements a line holds, and the characters of one field.
    """
    match element_type:
        case ElementType.INTEGER:
            return 6, 12
        case ElementType.REAL:
            return 4, 17
        case ElementType.DOUBLE:
            return 3, 23
        case ElementType.LOGICAL:
            return 25, 3
        case ElementType.CHARACTER:
            return 7, 11
        case ElementType.STRING:
            width = int(element_size) + 3
            return 80 // width, width
    return 1, 0


def formatted_data_bytes(
    *,
    count: Integer,
    element_type: ElementType,
    element_size: Integer,
    line_ending: Integer = 1,
) -> Integer:
    """
    Gives the bytes the lines of a record's elements take.

    :param count: How many elements the record has.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :param line_ending: Bytes of a line ending: 1 for `\\n`, 2 for `\\r\\n`.
    :returns: The size of all lines of elements, `0` for a record with none.
    """
    per_line, width = field_layout(element_type=element_type, element_size=element_size)
    limit = block_elements(element_type)
    full, remainder = divmod(int(count), int(limit))
    lines_per_block = -(-limit // per_line)
    lines = full * lines_per_block + (-(-remainder // per_line) if remainder else 0)
    return int(count) * width + lines * int(line_ending)


def encode_header_line(
    *, name: str, count: Integer, element_type: ElementType, element_size: Integer
) -> bytes:
    """
    Builds the header line of a record.

    :param name: The name, of up to 8 ASCII characters.
    :param count: How many elements the record has.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :returns: The line, with its line ending.
    :raises ValidationError: If the name is too long or not ASCII, or the count is too large.
    """
    if len(name) > NAME_WIDTH or not name.isascii() or not name.isprintable() or "'" in name:
        raise ValidationError(
            f"The name {name!r} of a record must have at most {NAME_WIDTH} printable ASCII "
            "characters and no quote."
        )
    if not 0 <= count <= MAXIMUM_ELEMENTS_PER_HEADER:
        raise ValidationError(f"The record {name!r} has {count:,} elements, which is too many.")

    tag = format_tag(element_type=element_type, element_size=element_size)
    return f" '{name.ljust(NAME_WIDTH)}' {int(count):11d} '{tag}'\n".encode("ascii")


def decode_header_line(line: bytes | memoryview) -> tuple[str, int, str]:
    """
    Reads a header line.

    :param line: The 30 characters of the line, without its line ending.
    :returns: The name without its trailing blanks, the count and the four-character tag.
    :raises OutputFormatError: If the line is not laid out as a header.
    """
    data = bytes(line)
    if (
        len(data) != HEADER_LINE_CHARACTERS
        or data[0:2] != b" '"
        or data[10:12] != b"' "
        or data[23:25] != b" '"
        or data[29:30] != b"'"
    ):
        raise OutputFormatError("A line that should hold a record header does not.")

    try:
        name = data[2:10].decode("ascii").rstrip(" ")
        tag = data[25:29].decode("ascii")
        count = int(data[12:23])
    except (UnicodeDecodeError, ValueError) as error:
        raise OutputFormatError(
            "A record header line holds a name, count or type it cannot read."
        ) from error
    return name, count, tag


def format_number(*, value: Number, digits: Integer, letter: str) -> str:
    """
    Writes a number as Fortran does: the mantissa starts with `0.`, and a three-digit exponent
    drops its letter.

    :param value: The number.
    :param digits: How many digits the mantissa has.
    :param letter: The exponent letter, `"E"` or `"D"`.
    :returns: The text, such as `0.12345678E+01`.
    """
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"

    sign = "-" if math.copysign(1.0, value) < 0 else ""
    if value == 0.0:
        return f"{sign}0.{'0' * int(digits)}{letter}+00"

    body = f"{abs(value):.{int(digits) - 1}E}"
    mantissa, exponent = body.split("E")
    shifted = int(exponent) + 1
    digits_text = mantissa.replace(".", "")
    if abs(shifted) < 100:
        return f"{sign}0.{digits_text}{letter}{'-' if shifted < 0 else '+'}{abs(shifted):02d}"
    return f"{sign}0.{digits_text}{'-' if shifted < 0 else '+'}{abs(shifted):03d}"


def encode_values(
    *,
    values: typing.Any,
    element_type: ElementType,
    element_size: Integer,
    name: str,
) -> typing.Iterator[bytes]:
    """
    Writes the elements of a record as lines, one block at a time.

    :param values: The elements: numbers, or strings for a string type.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :param name: The name of the record, for the errors.
    :yields: The text of each block, with its line endings.
    :raises ValidationError: If a value does not fit its field: an integer over 32 bits, a string
        that is too long, has a quote, or is not ASCII.
    """
    if element_type is ElementType.MESSAGE:
        return

    per_line, width = field_layout(element_type=element_type, element_size=element_size)
    limit = block_elements(element_type)

    if element_type in (ElementType.CHARACTER, ElementType.STRING):
        size = 8 if element_type is ElementType.CHARACTER else int(element_size)
        fields = []
        for value in values:
            text = str(value)
            if len(text) > size or not text.isascii() or "'" in text or not text.isprintable():
                raise ValidationError(
                    f"The record {name!r} holds {text!r}, which is too long, not ASCII or has a "
                    "quote."
                )
            fields.append(f" '{text.ljust(size)}'")
    else:
        array = np.asarray(values).reshape(-1)
        if array.dtype.kind not in "biuf":
            raise ValidationError(f"The record {name!r} needs numbers.")

        if element_type is ElementType.INTEGER:
            if array.dtype.kind == "f":
                raise ValidationError(f"The record {name!r} is an INTE record, but got floats.")
            if array.size and (
                int(array.min()) < INTEGER_RANGE.min or int(array.max()) > INTEGER_RANGE.max
            ):
                raise ValidationError(f"The record {name!r} holds an integer over 32 bits.")

            fields = [f"{int(value):12d}" for value in array.tolist()]
        elif element_type is ElementType.LOGICAL:
            fields = ["  T" if value else "  F" for value in (array != 0).tolist()]
        else:
            digits, letter = (8, "E") if element_type is ElementType.REAL else (14, "D")
            fields = [
                format_number(value=float(value), digits=digits, letter=letter).rjust(width)
                for value in array.tolist()
            ]

    for start in range(0, len(fields), limit):
        block = fields[start : start + limit]
        lines = ("".join(block[at : at + per_line]) for at in range(0, len(block), per_line))
        yield ("\n".join(lines) + "\n").encode("ascii")


def decode_values(
    *,
    text: bytes,
    element_type: ElementType,
    element_size: Integer,
    count: Integer,
    name: str,
) -> RecordElements:
    """
    Reads the elements of a record out of its lines.

    :param text: The lines of the elements, with their line endings, of the whole record.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :param count: How many elements the record has.
    :param name: The name of the record, for the errors.
    :returns: An array of the native type for a number, a list of strings for a string type, an
        empty array for a message.
    :raises OutputFormatError: If the text does not hold exactly `count` fields of the right
        width, or a field is not a number of the type.
    """
    if element_type is ElementType.MESSAGE:
        return np.empty(0, dtype=np.int32)

    _, width = field_layout(element_type=element_type, element_size=element_size)
    clean = text.replace(b"\r", b"").replace(b"\n", b"")
    if len(clean) != int(count) * width:
        raise OutputFormatError(
            f"The record {name!r} has {len(clean)} characters in its fields where "
            f"{int(count) * width} are needed."
        )

    if element_type in (ElementType.CHARACTER, ElementType.STRING):
        size = width - 3
        grid = np.frombuffer(clean, dtype=np.uint8).reshape(int(count), width)
        if count and (
            (grid[:, 0] != ord(" ")).any()
            or (grid[:, 1] != ord("'")).any()
            or (grid[:, -1] != ord("'")).any()
        ):
            raise OutputFormatError(f"A string of the record {name!r} is not between quotes.")

        try:
            return [bytes(row[2 : 2 + size]).decode("ascii").rstrip(" ") for row in grid]
        except UnicodeDecodeError as error:
            raise OutputFormatError(
                f"The record {name!r} holds characters that are not ASCII."
            ) from error

    if element_type is ElementType.LOGICAL:
        grid = np.frombuffer(clean, dtype=np.uint8).reshape(int(count), width)
        letters = grid[:, -1]
        if count and not np.isin(letters, (ord("T"), ord("F"))).all():
            raise OutputFormatError(f"The record {name!r} has a logical that is not T or F.")
        return typing.cast("BooleanArray[OneDimension]", letters == ord("T"))

    if clean.translate(None, NUMBER_CHARACTERS):
        raise OutputFormatError(f"The record {name!r} has characters that are not in a number.")
    if element_type is ElementType.DOUBLE:
        clean = clean.replace(b"D", b"E").replace(b"d", b"E")
    if element_type in (ElementType.REAL, ElementType.DOUBLE):
        clean = DROPPED_EXPONENT.sub(rb"E\1", clean)

    tokens = clean.split()
    if len(tokens) != int(count):
        raise OutputFormatError(f"The record {name!r} has {len(tokens)} numbers, not {count}.")

    # The array below makes every element as wide as the longest token, so one long token among
    # many short ones would take `count` times its length. One over for a restored `E`.
    if tokens and max(map(len, tokens)) > width + 1:
        raise OutputFormatError(f"The record {name!r} has a number wider than its field.")

    fields = np.array(tokens, dtype="S") if tokens else np.empty(0, dtype="S1")
    try:
        if element_type is ElementType.INTEGER:
            numbers = fields.astype(np.int64)
            if count and (numbers.min() < INTEGER_RANGE.min or numbers.max() > INTEGER_RANGE.max):
                raise OutputFormatError(f"The record {name!r} has an integer over 32 bits.")
        else:
            numbers = fields.astype(np.float64)
    except ValueError as error:
        raise OutputFormatError(
            f"The record {name!r} has a field that is not a number."
        ) from error
    return typing.cast("NumberArray[OneDimension]", numbers.astype(native_dtype(element_type)))
