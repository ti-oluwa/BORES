"""Shared helpers for array-backed store backends (`hdf5.py`, `zarr.py`)."""

import base64
import math
import typing
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt

from bores.serde.utils import serialize_ndarray

__all__ = [
    "LAYOUT_VERSION",
    "NONE_SENTINEL",
    "denormalize_from_storage",
    "from_storable",
    "is_none_sentinel",
    "normalize_for_storage",
    "normalize_loaded_value",
    "sequence_to_ndarray",
    "to_storable",
    "wire_encode_arrays",
    "wire_encode_sequence_arrays",
]

LAYOUT_VERSION = 2
"""
Version of the on-disk entry layout, written to every entry by the array-backed stores.

Version 2 keeps large arrays as native datasets, tags groups that hold a sequence of
mappings, and stores each entry's bulk data apart from its metadata. Entries without the
marker were written by version 1 and are read with the original rules.
"""

# Sentinel for None values to avoid object dtype issues
NONE_SENTINEL = "__NONE_SENTINEL__"

StringArrayFactory = typing.Callable[[typing.Sequence[str]], npt.NDArray]


def is_none_sentinel(value: typing.Any) -> bool:
    """Checks if value is the None sentinel."""
    return isinstance(value, str) and value == NONE_SENTINEL


def sequence_to_ndarray(
    value: Sequence,
    path: str,
    string_array_factory: StringArrayFactory,
) -> npt.NDArray:
    """
    Converts a (possibly nested) sequence into a NumPy array safe for the
    calling backend's storage.

    Raises if the sequence would produce dtype=object for anything other
    than the string case (`string_array_factory` is the one sanctioned
    object-dtype exception, and only the caller's factory decides how that's
    represented on disk).

    :param value: Sequence to convert.
    :param path: Dotted/encoded path, for error messages only.
    :param string_array_factory: Builds the array for an all-`str` sequence.
        HDF5 and Zarr each have a different "correct" native representation
        for variable-length strings, so this is supplied by the caller
        rather than hardcoded here.
    """
    if not value:
        return np.empty((0,), dtype=np.int8)

    if any(isinstance(v, Mapping) for v in value):
        raise TypeError(f"Sequence of mappings must be stored as groups, not datasets: {path}")

    if isinstance(value[0], Sequence) and not isinstance(value[0], (str, bytes)):
        arrays = [sequence_to_ndarray(v, path, string_array_factory) for v in value]
        try:
            array = np.stack(arrays)
        except ValueError as exc:
            raise TypeError(f"Inconsistent nested sequence shapes at {path}") from exc
        return array

    if all(isinstance(v, (bool, np.bool_)) for v in value):
        return np.asarray(value, dtype=bool)

    if all(
        isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in value
    ):
        return np.asarray(value)

    if all(isinstance(v, (int, float, np.integer, np.floating)) for v in value):
        return np.asarray(value)

    if all(isinstance(v, str) for v in value):
        return string_array_factory(value)

    raise TypeError(
        f"Unsupported or mixed sequence contents at {path}: {set(type(v).__name__ for v in value)}"
    )


def normalize_for_storage(value: typing.Any) -> typing.Any:
    """Normalizes Python values for storage (replace None with sentinel)."""
    if value is None:
        return NONE_SENTINEL
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, np.ndarray)):
        return [normalize_for_storage(v) for v in value]
    elif isinstance(value, Mapping):
        return {k: normalize_for_storage(v) for k, v in value.items()}
    return value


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


def wire_encode_arrays(value: typing.Any) -> typing.Any:
    """
    Replaces every numpy array inside `value` (mappings and sequences are searched) with its
    wire format, so the result can be written as JSON without losing dtype or shape.
    """
    if isinstance(value, np.ndarray):
        return serialize_ndarray(value)
    if isinstance(value, Mapping):
        return {key: wire_encode_arrays(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [wire_encode_arrays(item) for item in value]
    return value


def wire_encode_sequence_arrays(data: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """
    Returns `data` with the arrays that sit inside sequences replaced by their wire format.

    Arrays that are direct values of a mapping can become native datasets, but a list of arrays
    has no dataset to live in, so those travel as wire-format entries of the sequence instead.
    """
    result: dict[str, typing.Any] = {}
    for key, value in data.items():
        if isinstance(value, Mapping):
            result[key] = wire_encode_sequence_arrays(value)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            result[key] = wire_encode_arrays(value)
        else:
            result[key] = value
    return result


_NONFINITE_TAG = "__nonfinite__"
_BYTES_TAG = "__bytes__"
_MAPPING_TAG = "__mapping__"


def to_storable(value: typing.Any) -> typing.Any:
    """
    Returns `value` with everything JSON cannot hold tagged, so a JSON round trip is exact.

    Non-finite floats (JSON writes them as `null`), `bytes`, and mappings whose keys are not all
    strings are replaced by single-key tagged mappings, numpy scalars become Python scalars, and
    tuples become lists. Numpy arrays pass through untouched, so a backend can still store them
    natively (and compressed) instead of as text. Plain values are returned as they are, so data
    that needs no tags is not changed. `from_storable` undoes it.

    :param value: A value made of mappings, sequences, scalars and arrays.
    :returns: The same value with the tags applied.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int, np.ndarray)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {_NONFINITE_TAG: "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")}
    if isinstance(value, bytes):
        return {_BYTES_TAG: base64.b64encode(value).decode("ascii")}
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return {key: to_storable(item) for key, item in value.items()}
        return {
            _MAPPING_TAG: [[to_storable(key), to_storable(item)] for key, item in value.items()]
        }
    if isinstance(value, Sequence):
        return [to_storable(item) for item in value]
    return value


def from_storable(value: typing.Any) -> typing.Any:
    """
    Undoes `to_storable`: tagged mappings become the floats, bytes and mappings they stand for.

    :param value: A value read back from JSON or YAML.
    :returns: The original value, with sequence keys turned back into tuples.
    """
    if isinstance(value, list):
        return [from_storable(item) for item in value]
    if not isinstance(value, dict):
        return value
    if len(value) == 1:
        (tag, payload), *_ = value.items()
        if tag == _NONFINITE_TAG:
            return float(payload)
        if tag == _BYTES_TAG:
            return base64.b64decode(payload)
        if tag == _MAPPING_TAG:
            return {_hashable(from_storable(key)): from_storable(item) for key, item in payload}
    return {key: from_storable(item) for key, item in value.items()}


def _hashable(key: typing.Any) -> typing.Any:
    """A mapping key read back from a list, as the tuple it was."""
    return tuple(_hashable(item) for item in key) if isinstance(key, list) else key
