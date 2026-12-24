"""Shared helpers for array-backed store backends (`hdf5.py`, `zarr.py`)."""

import base64
import math
import re
import typing
from collections.abc import Mapping, Sequence

import numpy as np
import orjson

from bores.errors import StorageError
from bores.serde.utils import (
    NDARRAY_SENTINEL,
    AnyArray,
    deserialize_ndarray,
    serialize_ndarray,
)
from bores.types import Integer

__all__ = [
    "DEFAULT_CHUNK_BYTES",
    "DOCUMENT_NAME",
    "LAYOUT_VERSION",
    "NATIVE_ARRAY_MIN_SIZE",
    "NONE_SENTINEL",
    "SEQUENCE_LAYOUT",
    "build_document",
    "check_layout",
    "denormalize_from_storage",
    "find_in_document",
    "follow_path",
    "from_storable",
    "get_chunk_shape",
    "is_none_sentinel",
    "load_document",
    "normalize_loaded_value",
    "select_from_array",
    "to_storable",
]

LAYOUT_VERSION = 3
"""
Version of the on-disk entry layout, written to every entry by the array-backed stores.

- Version 3 keeps an entry as one JSON document plus one dataset for each large array.
- Version 2 kept large arrays as datasets, and every other value as an attribute of its own.
- Entries without the marker are version 1, which kept arrays as text.

Entries of every version can be read. Only the newest is written.
"""

SEQUENCE_LAYOUT = 2
"""First layout that marks which groups hold a sequence."""

DOCUMENT_NAME = "_document"
"""Name of the dataset that holds an entry's JSON document. No array can be given this name."""

NATIVE_ARRAY_MIN_SIZE: Integer = 4096
"""
Smallest number of cells for an array to be stored as a dataset of its own. A smaller one goes in
the entry's document, because a dataset costs about as much as thousands of cells.
"""

DEFAULT_CHUNK_BYTES: Integer = 4 * 1024 * 1024
"""
Largest chunk an array is split into, in bytes before compression. A chunk is the least that can be
read or written, and what has to be held in memory to compress it. Smaller chunks mean more files in
a Zarr store and more overhead in both. The arrays of a grid with half a million cells fit in one.
"""

# Sentinel for None values to avoid object dtype issues
NONE_SENTINEL = "__NONE_SENTINEL__"


def is_none_sentinel(value: typing.Any) -> bool:
    """Checks if value is the None sentinel."""
    return isinstance(value, str) and value == NONE_SENTINEL


def denormalize_from_storage(value: typing.Any) -> typing.Any:
    """Denormalizes values from storage (replace sentinel with None)."""
    if is_none_sentinel(value):
        return None
    elif isinstance(value, list):
        return [denormalize_from_storage(v) for v in value]
    elif isinstance(value, dict):
        return {k: denormalize_from_storage(v) for k, v in value.items()}
    return value


def normalize_loaded_value(value: typing.Any) -> typing.Any:
    """Normalizes values loaded from an array-backed dataset."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ("U", "S", "O", "T"):
            # "T" = numpy's variable-length StringDType (numpy >= 2.0),
            # native to zarr v3 although not present in older numpy, but the
            # `.kind` check is safe either way since older numpy simply
            # never produces it.
            result = value.astype(str).tolist()
            return denormalize_from_storage(result)
        return value
    return denormalize_from_storage(value)


_NONFINITE_TAG = "__nonfinite__"
_BYTES_TAG = "__bytes__"
_MAPPING_TAG = "__mapping__"
_INTEGER_TAG = "__integer__"
_COMPLEX_TAG = "__complex__"
_ARRAY_TAG = "__array__"
"""Marks an array that is written in the document itself, in the wire format."""
_DATASET_TAG = "__dataset__"
"""Marks an array that is stored apart from the document, under the name that follows."""
_TAGS = frozenset({
    _NONFINITE_TAG,
    _BYTES_TAG,
    _MAPPING_TAG,
    _INTEGER_TAG,
    _COMPLEX_TAG,
    _ARRAY_TAG,
    _DATASET_TAG,
})

ArrayHandler = typing.Callable[[AnyArray, tuple[str, ...]], typing.Any]
"""Replaces an array, found at a path of keys and positions, by what the document will hold."""


def to_storable(
    value: typing.Any,
    *,
    path: tuple[str, ...] = (),
    replace_array: ArrayHandler | None = None,
) -> typing.Any:
    """
    Returns `value` with everything JSON cannot hold tagged, so a JSON round trip is exact.

    Non-finite floats (JSON writes them as `null`), integers of more than 64 bits, complex numbers,
    `bytes`, and mappings whose keys are not all strings are replaced by single-key tagged
    mappings, numpy scalars become Python scalars, and tuples become lists. A mapping that looks
    like a tag itself is tagged too, so it is not taken for one. `from_storable` undoes it.

    :param value: A value made of mappings, sequences, scalars and arrays.
    :param path: The keys and positions that lead to `value`.
    :param replace_array: What to put in the place of a numpy array. Arrays pass through untouched
        if it is not given.
    :returns: The same value with the tags applied.
    :raises TypeError: If `replace_array` is given and the value holds an object of a type that
        would not load as what it was, such as a date.
    """
    kind = type(value)
    if kind is float:
        if math.isfinite(value):
            return value
        return {_NONFINITE_TAG: "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
    if value is None or kind is str or kind is bool:
        return value
    if kind is int:
        return value if -(1 << 63) <= value < 1 << 64 else {_INTEGER_TAG: str(value)}
    if isinstance(value, np.ndarray):
        return value if replace_array is None else replace_array(value, path)
    if isinstance(value, np.generic):
        return to_storable(value.item()) if kind is not type(value.item()) else value
    if isinstance(value, float):
        return to_storable(float(value))
    if isinstance(value, (str, int)):
        return value
    if isinstance(value, complex):
        return {_COMPLEX_TAG: [to_storable(value.real), to_storable(value.imag)]}
    if isinstance(value, bytes):
        return {_BYTES_TAG: base64.b64encode(value).decode("ascii")}
    if isinstance(value, Mapping):
        if NDARRAY_SENTINEL in value:
            return value  # the wire format of an array, which holds nothing JSON cannot
        if all(isinstance(key, str) for key in value) and not (
            len(value) == 1 and next(iter(value)) in _TAGS
        ):
            return {
                key: to_storable(item, path=(*path, key), replace_array=replace_array)
                for key, item in value.items()
            }
        return {
            _MAPPING_TAG: [
                [
                    to_storable(key),
                    to_storable(item, path=(*path, str(key)), replace_array=replace_array),
                ]
                for key, item in value.items()
            ]
        }
    if isinstance(value, Sequence):
        return [
            to_storable(item, path=(*path, str(position)), replace_array=replace_array)
            for position, item in enumerate(value)
        ]
    if replace_array is not None:
        # The JSON writer would turn a date or a UUID into text, which loads as a string
        raise TypeError(f"Type is not storable: {kind.__name__}, at {'.'.join(path)!r}")
    return value


def from_storable(
    value: typing.Any, *, read_array: typing.Callable[[str], AnyArray] | None = None
) -> typing.Any:
    """
    Undoes `to_storable`: tagged mappings become the floats, bytes and mappings they stand for.

    :param value: A value read back from JSON or YAML.
    :param read_array: Reads the array stored under a name, for a document that refers to arrays
        stored apart from it.
    :returns: The original value, with sequence keys turned back into tuples.
    """
    if isinstance(value, list):
        return [from_storable(item, read_array=read_array) for item in value]
    if not isinstance(value, dict):
        return value
    if len(value) == 1:
        (tag, payload), *_ = value.items()
        if tag == _NONFINITE_TAG:
            return float(payload)
        if tag == _BYTES_TAG:
            return base64.b64decode(payload)
        if tag == _INTEGER_TAG:
            return int(payload)
        if tag == _COMPLEX_TAG:
            return complex(*from_storable(payload))
        if tag == _MAPPING_TAG:
            return {
                _hashable(from_storable(key)): from_storable(item, read_array=read_array)
                for key, item in payload
            }
        if tag == _ARRAY_TAG:
            return deserialize_ndarray(payload)
        if tag == _DATASET_TAG and read_array is not None:
            return read_array(payload)
    return {key: from_storable(item, read_array=read_array) for key, item in value.items()}


def _hashable(key: typing.Any) -> typing.Any:
    """A mapping key read back from a list, as the tuple it was."""
    return tuple(_hashable(item) for item in key) if isinstance(key, list) else key


_UNSAFE_CHARACTERS = re.compile(r'[%./\\:*?"<>|\x00-\x1f\u2192]')
"""Characters that separate the parts of a name, or that a file name cannot have on every system."""


def build_array_name(
    path: tuple[str, ...], *, separator: str, taken: typing.Container[str]
) -> str:
    """
    Builds the name an array is stored under.

    :param path: The keys and positions that lead to the array.
    :param separator: What goes between them.
    :param taken: Names in use, in lower case. File systems that ignore case would otherwise keep
        only one of two arrays whose keys differ by case.
    :returns: A name that is not taken and that every file system accepts.
    """
    name = separator.join(
        _UNSAFE_CHARACTERS.sub(lambda match: f"%{ord(match.group()):02X}", key) or "%"
        for key in path
    )
    candidate, attempt = name, 0
    while candidate.casefold() in taken:
        attempt += 1
        candidate = f"{name}%-{attempt}"
    return candidate


def build_document(
    data: Mapping[str, typing.Any],
    *,
    separator: str,
    native_array_min_size: Integer | None,
) -> tuple[AnyArray, dict[str, AnyArray]]:
    """
    Splits a dumped item into one JSON document and the arrays that are stored apart from it.

    :param data: The dumped item.
    :param separator: What goes between the parts of an array's name.
    :param native_array_min_size: Smallest number of cells for an array to be stored on its own,
        or `None` to keep every array in the document.
    :returns: The document's bytes, and the arrays by name.
    :raises TypeError: If an array holds Python objects or the data something JSON cannot.
    """
    arrays: dict[str, AnyArray] = {}
    taken = {DOCUMENT_NAME.casefold()}

    def replace_array(array: AnyArray, path: tuple[str, ...]) -> dict[str, typing.Any]:
        if (
            native_array_min_size is None
            or array.size < native_array_min_size
            or array.dtype.kind not in "biuf"
        ):
            return {_ARRAY_TAG: serialize_ndarray(array)}
        name = build_array_name(path, separator=separator, taken=taken)
        taken.add(name.casefold())
        arrays[name] = array
        return {_DATASET_TAG: name}

    text = orjson.dumps(to_storable(data, replace_array=replace_array))
    return np.frombuffer(text, dtype=np.uint8), arrays


def load_document(
    document: AnyArray, *, read_array: typing.Callable[[str], AnyArray]
) -> dict[str, typing.Any]:
    """
    Puts a dumped item back together from its document and the arrays stored apart from it.

    :param document: The document's bytes.
    :param read_array: Reads the array stored under a name.
    :returns: The dumped item.
    """
    return from_storable(
        orjson.loads(typing.cast(typing.Any, document).data), read_array=read_array
    )


def select_from_array(
    value: typing.Any, *, path: typing.Sequence[str | Integer], selection: typing.Any
) -> AnyArray:
    """
    Takes part of an array that was read back whole, whatever form it was stored in.

    :param value: The array, or its wire format.
    :param path: The keys that led to it, for the error message.
    :param selection: Anything that indexes a numpy array.
    :returns: The selected cells.
    :raises KeyError: If `value` is not an array.
    """
    if isinstance(value, Mapping) and NDARRAY_SENTINEL in value:
        value = deserialize_ndarray(value)
    if not isinstance(value, np.ndarray):
        raise KeyError(f"{'.'.join(map(str, path))} is not an array")
    return value[selection]


def find_in_document(
    document: AnyArray, *, path: typing.Sequence[str | Integer]
) -> tuple[str | None, typing.Any]:
    """
    Looks up one value of a document without reading any array.

    :param document: The document's bytes.
    :param path: The keys and positions that lead to the value.
    :returns: The name the array is stored under and `None`, or `None` and the value itself if it
        is in the document.
    :raises KeyError: If there is nothing at `path`.
    """
    # Only what the path leads to is converted, which is a small part of a document
    value = orjson.loads(typing.cast(typing.Any, document).data)
    for position, key in enumerate(path):
        if isinstance(value, dict) and len(value) == 1 and _MAPPING_TAG in value:
            value = {_hashable(from_storable(name)): item for name, item in value[_MAPPING_TAG]}
        value = follow_path(value, path=(key,), parents=path[:position])
    if isinstance(value, dict) and len(value) == 1 and _DATASET_TAG in value:
        return value[_DATASET_TAG], None
    return None, from_storable(value)


def follow_path(
    value: typing.Any,
    *,
    path: typing.Sequence[str | Integer],
    parents: typing.Sequence[str | Integer] = (),
) -> typing.Any:
    """
    Follows keys and positions into nested mappings and lists.

    :param value: The outermost mapping.
    :param path: The keys and positions to follow.
    :param parents: Those that led to `value`, for the error message.
    :returns: What is there.
    :raises KeyError: If there is nothing at `path`.
    """
    for position, key in enumerate(path):
        try:
            value = value[key]
        except (KeyError, IndexError, TypeError):
            missing = ".".join(map(str, (*parents, *path[: position + 1])))
            raise KeyError(f"The entry holds nothing at {missing!r}") from None
    return value


def get_chunk_shape(
    shape: tuple[int, ...], *, item_size: Integer, chunk_bytes: Integer
) -> tuple[int, ...]:
    """
    Chooses the chunks an array is stored in.

    The array is split along its first axis into equal parts that are no larger than
    `chunk_bytes`, and along the next axis only if one row of the first is still too large. So a
    layer of a grid is read from as few chunks as possible, and no chunk is mostly padding.

    :param shape: Shape of the array.
    :param item_size: Bytes in one cell.
    :param chunk_bytes: Largest chunk, in bytes before compression.
    :returns: Shape of a chunk.
    """
    chunks = [max(1, size) for size in shape]
    for axis, size in enumerate(chunks):
        total = math.prod(chunks) * item_size
        if total <= chunk_bytes:
            break
        parts = min(size, math.ceil(total / chunk_bytes))
        chunks[axis] = math.ceil(size / parts)
    return tuple(chunks)


def check_layout(layout: int) -> int:
    """
    Refuses an entry that a newer version of BORES wrote.

    :param layout: Layout version of the entry.
    :returns: The same version.
    :raises StorageError: If this version of BORES cannot read it.
    """
    if layout > LAYOUT_VERSION:
        raise StorageError(
            f"The entry has layout {layout}, but this version of BORES reads layouts up to "
            f"{LAYOUT_VERSION}. Update BORES to read it."
        )
    return layout
