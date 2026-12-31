"""
The vocabulary of a record file: the element types, the sizes of the blocks and headers, and the
parts of a record.

A record file is a sequence of records. Each record has a name of up to 8 characters, a count, a
type and that many elements of that type. In a binary file every block is framed by its length as
a 32-bit integer on both sides, in big-endian order by convention. In a formatted file the same
records are text.
"""

import enum
import typing

import attrs
import numpy as np

from bores.errors import OutputFormatError
from bores.types import Boolean, BooleanArray, Integer, Number, NumberArray, OneDimension

__all__ = [
    "HEADER_BYTES",
    "HEADER_PAYLOAD_BYTES",
    "MARKER_BYTES",
    "MAXIMUM_ELEMENTS_PER_HEADER",
    "MAXIMUM_RECORDS",
    "MAXIMUM_STRING_WIDTH",
    "NAME_WIDTH",
    "NUMERIC_BLOCK_ELEMENTS",
    "STRING_BLOCK_ELEMENTS",
    "ElementType",
    "Record",
    "RecordEntry",
    "block_elements",
    "data_bytes",
    "element_bytes",
    "format_tag",
    "native_dtype",
    "parse_tag",
]

NAME_WIDTH: Integer = 8
"""How many characters the name of a record has. A shorter name is padded with blanks."""

TAG_WIDTH: Integer = 4
"""How many characters the type tag of a record has."""

MARKER_BYTES: Integer = 4
"""Bytes of the length that stands before and after every block of a binary file."""

HEADER_PAYLOAD_BYTES: Integer = 16
"""Bytes inside the markers of a record header: the name, the count and the type tag."""

HEADER_BYTES: Integer = HEADER_PAYLOAD_BYTES + 2 * MARKER_BYTES
"""Bytes a record header takes in a binary file, markers included."""

NUMERIC_BLOCK_ELEMENTS: Integer = 1000
"""Most elements of a number or a logical in one block of a binary file."""

STRING_BLOCK_ELEMENTS: Integer = 105
"""Most elements of a string in one block of a binary file."""

MAXIMUM_ELEMENTS_PER_HEADER: Integer = 2**31 - 1
"""Most elements a single record header can count. A record with more has a leading `X231` header."""

MAXIMUM_STRING_WIDTH: Integer = 99
"""Most characters one element of a `C0nn` record may have."""

MAXIMUM_RECORDS: Integer = 50_000_000
"""Most records an index takes, so that a file made of empty records cannot fill the memory."""


class ElementType(enum.Enum):
    """The type of the elements of a record."""

    INTEGER = "INTE"
    """A 32-bit signed integer."""

    REAL = "REAL"
    """A 32-bit floating-point number."""

    DOUBLE = "DOUB"
    """A 64-bit floating-point number."""

    LOGICAL = "LOGI"
    """A 32-bit logical: true is written as -1, and any value that is not 0 reads as true."""

    CHARACTER = "CHAR"
    """A string of 8 characters, padded with blanks."""

    STRING = "C0"
    """A string of 1 to 99 characters, chosen by the record (`C0nn` in its tag)."""

    MESSAGE = "MESS"
    """A marker with no data, such as `STARTSOL`."""


FIXED_ELEMENT_BYTES: dict[ElementType, Integer] = {
    ElementType.INTEGER: 4,
    ElementType.REAL: 4,
    ElementType.DOUBLE: 8,
    ElementType.LOGICAL: 4,
    ElementType.CHARACTER: 8,
    ElementType.MESSAGE: 0,
}
"""Bytes of one element of each type whose size is not chosen by the record."""

NATIVE_DTYPES: dict[ElementType, typing.Any] = {
    ElementType.INTEGER: np.dtype(np.int32),
    ElementType.REAL: np.dtype(np.float32),
    ElementType.DOUBLE: np.dtype(np.float64),
    ElementType.LOGICAL: np.dtype(np.bool_),
}
"""The NumPy type a numeric record is read into, in the byte order of the machine."""

TAGS: dict[str, ElementType] = {
    "INTE": ElementType.INTEGER,
    "REAL": ElementType.REAL,
    "DOUB": ElementType.DOUBLE,
    "LOGI": ElementType.LOGICAL,
    "CHAR": ElementType.CHARACTER,
    "MESS": ElementType.MESSAGE,
}
"""The type each fixed tag stands for."""


def parse_tag(tag: str) -> tuple[ElementType, Integer]:
    """
    Reads the type of a record out of its four-character tag.

    :param tag: The tag of the header, such as `"REAL"` or `"C011"`.
    :returns: The element type and the bytes of one element.
    :raises OutputFormatError: If the tag is not a type of record, or its string width is not
        from 1 to 99.
    """
    element_type = TAGS.get(tag)
    if element_type is not None:
        return element_type, FIXED_ELEMENT_BYTES[element_type]

    if len(tag) == TAG_WIDTH and tag.startswith("C0") and tag[2:].isdigit() and tag.isascii():
        width = int(tag[2:])
        if 1 <= width <= MAXIMUM_STRING_WIDTH:
            return ElementType.STRING, width
    raise OutputFormatError(f"{tag!r} is not the type of a record.")


def format_tag(*, element_type: ElementType, element_size: Integer) -> str:
    """
    Builds the four-character tag of a record's type.

    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record. Not used for the
        other types.
    :returns: The tag, such as `"INTE"` or `"C011"`.
    :raises OutputFormatError: If a `STRING` width is not from 1 to 99.
    """
    if element_type is ElementType.STRING:
        if not 1 <= element_size <= MAXIMUM_STRING_WIDTH:
            raise OutputFormatError(
                f"A string of a record has 1 to {MAXIMUM_STRING_WIDTH} characters, not "
                f"{element_size}."
            )
        return f"C0{int(element_size):02d}"
    return element_type.value


def element_bytes(*, element_type: ElementType, element_size: Integer) -> Integer:
    """
    Gives the bytes one element takes in a binary file.

    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :returns: The bytes of one element.
    """
    if element_type is ElementType.STRING:
        return element_size
    return FIXED_ELEMENT_BYTES[element_type]


def block_elements(element_type: ElementType) -> Integer:
    """
    Gives the most elements a block of a binary file holds.

    :param element_type: The type of the elements.
    :returns: 105 for a string, 1000 for anything else.
    """
    if element_type in (ElementType.CHARACTER, ElementType.STRING):
        return STRING_BLOCK_ELEMENTS
    return NUMERIC_BLOCK_ELEMENTS


def data_bytes(*, count: Integer, element_type: ElementType, element_size: Integer) -> Integer:
    """
    Gives the bytes the data blocks of a record take in a binary file, markers included.

    :param count: How many elements the record has.
    :param element_type: The type of the elements.
    :param element_size: The characters of one element of a `STRING` record.
    :returns: The size of all blocks. `0` for a record with no elements.
    """
    if count == 0:
        return 0

    limit = block_elements(element_type)
    blocks = -(-int(count) // limit)
    return (
        int(count) * element_bytes(element_type=element_type, element_size=element_size)
        + 2 * MARKER_BYTES * blocks
    )


def native_dtype(element_type: ElementType) -> typing.Any:
    """
    Gives the NumPy type a numeric record is read into.

    :param element_type: A `INTEGER`, `REAL`, `DOUBLE` or `LOGICAL` type.
    :returns: `int32`, `float32`, `float64` or `bool`.
    :raises OutputFormatError: If the type is a string or a message, which are not numbers.
    """
    dtype = NATIVE_DTYPES.get(element_type)
    if dtype is None:
        raise OutputFormatError(f"The elements of a {element_type.value} record are not numbers.")
    return dtype


@attrs.frozen(kw_only=True, slots=True)
class RecordEntry:
    """Where one record of a file is, and what it holds."""

    name: str
    """The name, without its trailing blanks."""

    element_type: ElementType
    """The type of its elements."""

    element_size: Integer
    """Bytes of one element. Only a `STRING` record chooses its own."""

    count: Integer
    """How many elements it has."""

    offset: Integer
    """Byte offset of its header."""

    data_offset: Integer
    """Byte offset of its first data block."""

    end: Integer
    """Byte offset just after the record."""

    regular: Boolean = True
    """
    Whether its blocks have the standard sizes, so that the position of any element is known
    without reading. A record that another program cut into other blocks is `False`, and is read
    whole.
    """


RecordValues = (
    NumberArray[OneDimension]
    | BooleanArray[OneDimension]
    | typing.Sequence[Number]
    | typing.Sequence[Boolean]
    | typing.Sequence[str]
)
"""What the elements of a record may be given as: an array or a sequence of numbers or logicals, or strings."""


RecordElements = NumberArray[OneDimension] | BooleanArray[OneDimension] | list[str]
"""What the elements of a record are read as: numbers, logicals (booleans) or strings."""


@attrs.frozen(kw_only=True, slots=True)
class Record:
    """One record to be written."""

    name: str
    """The name, of up to 8 ASCII characters."""

    element_type: ElementType
    """The type its elements are written as."""

    values: RecordValues | None = None
    """The elements. Numbers for a numeric type, strings for a string type, `None` for a message."""

    element_size: Integer = 0
    """The characters of one element of a `STRING` record. Not used for the other types."""
