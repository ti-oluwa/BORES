"""Checks of the metadata of a Zarr store, made before Zarr acts on it."""

import typing

import numpy as np
import orjson
import zarr.storage  # type: ignore[import-untyped]

from bores.errors import UnsafeDataError
from bores.serde.limits import check_array_size
from bores.types import Boolean

__all__ = ["N5_CODEC", "SAFE_CODECS", "TEXT_CODEC", "CheckedStore", "check_array_metadata"]

SAFE_CODECS: frozenset[str] = frozenset({"blosc", "zlib", "gzip", "bz2", "lzma", "zstd", "lz4"})
"""
Ids of the codecs a store may name for its arrays. They only decompress. `numcodecs` registers
others that run code on the bytes they are given (`pickle`), and Zarr takes the codec of an array
from the store that holds it.
"""

TEXT_CODEC = "vlen-utf8"
"""The one filter a store may name: variable-length text, which older entries hold as `|O` arrays."""

N5_CODEC = "n5_wrapper"
"""
The id Zarr gives the compressor of an N5 array. It wraps the codec N5 names, which is checked in
its place; "raw" names no compression.
"""

N5_UNCOMPRESSED = "raw"
"""The id N5 gives an array it does not compress."""

FORBIDDEN_CODECS: frozenset[str] = frozenset({"pickle"})
"""Ids that are refused even when the user passes a codec of that id."""

_DATA_KINDS = frozenset("biufcSUmM")
"""Kinds of numpy dtype a store may declare: numbers, text and times, never objects or records."""

_ARRAY_KEY = ".zarray"
"""Name of the file that describes an array in a Zarr 2 store."""


def _is_text_array(*, dtype: typing.Any, filters: typing.Any, fill_value: typing.Any) -> Boolean:
    """True for an `|O` array that holds text: the one `vlen-utf8` filter and no fill value."""
    return (
        dtype == "|O"
        and isinstance(filters, list)
        and len(filters) == 1
        and isinstance(filters[0], dict)
        and filters[0].get("id") == TEXT_CODEC
        and fill_value is None
    )


def check_array_metadata(content: bytes, *, key: str, allowed_codecs: frozenset[str]) -> None:
    """
    Refuses the description of an array that asks for code, or for more memory than the limits.

    Content that is not a JSON object is left to Zarr, which refuses it itself.

    :param content: The bytes of the `.zarray` file.
    :param key: Where it was read, for the message.
    :param allowed_codecs: Ids of the codecs the store may name.
    :raises UnsafeDataError: If the array names a codec that is not allowed, a dtype that is not
        numbers, text or times, or declares more than `MAXIMUM_ARRAY_BYTES`.
    """
    try:
        metadata = orjson.loads(content)
    except orjson.JSONDecodeError:
        return
    if not isinstance(metadata, dict):
        return

    allowed = allowed_codecs - FORBIDDEN_CODECS
    compressor = metadata.get("compressor")
    if isinstance(compressor, dict) and compressor.get("id") == N5_CODEC:
        compressor = _unwrap_n5_compressor(compressor, key=key)
    if compressor is not None:
        codec = compressor.get("id") if isinstance(compressor, dict) else None
        if codec not in allowed:
            raise UnsafeDataError(
                f"{key!r} names the compressor {codec!r}, which this store does not run: a "
                f"store may only name {sorted(allowed)}. Pass the codec as `compressor=` to read it."
            )

    dtype = metadata.get("dtype")
    filters = metadata.get("filters")
    if filters:
        if not _is_text_array(dtype=dtype, filters=filters, fill_value=metadata.get("fill_value")):
            names = [
                one.get("id") if isinstance(one, dict) else one
                for one in (filters if isinstance(filters, list) else [filters])
            ]
            raise UnsafeDataError(
                f"{key!r} names the filters {names!r}, which this store does not run: only "
                f"{TEXT_CODEC!r} on a text array is read."
            )
    elif not isinstance(dtype, str) or dtype[1:2] not in _DATA_KINDS:
        raise UnsafeDataError(
            f"{key!r} declares the dtype {dtype!r}, which is not numbers, text or times."
        )

    shape, chunks = metadata.get("shape"), metadata.get("chunks")
    if not isinstance(shape, list) or not isinstance(chunks, list) or len(shape) != len(chunks):
        raise UnsafeDataError(f"{key!r} declares the shape {shape!r} and the chunks {chunks!r}.")
    if any(
        isinstance(length, bool) or not isinstance(length, int) or length < 1 for length in chunks
    ):
        raise UnsafeDataError(f"{key!r} declares the chunks {chunks!r}.")
    itemsize = _get_itemsize(dtype, key=key)
    check_array_size(shape=shape, itemsize=itemsize, name=key)
    check_array_size(shape=chunks, itemsize=itemsize, name=f"a chunk of {key}")


def _unwrap_n5_compressor(compressor: dict[str, typing.Any], *, key: str) -> typing.Any:
    """The compressor an N5 wrapper holds, which Zarr builds with `get_codec`, or `None` for none."""
    unknown = set(compressor) - {"id", "compressor_config", "dtype", "chunk_shape"}
    inner = compressor.get("compressor_config")
    if unknown or not (inner is None or isinstance(inner, dict)):
        raise UnsafeDataError(f"{key!r} declares the N5 compressor {compressor!r}.")
    if inner is None or inner.get("id") == N5_UNCOMPRESSED:
        return None
    return inner


def _get_itemsize(dtype: typing.Any, *, key: str) -> int:
    """Bytes of one cell of a declared dtype, without allocating anything."""
    try:
        return int(np.dtype(dtype).itemsize) or 1
    except (TypeError, ValueError) as exc:
        raise UnsafeDataError(f"{key!r} declares the dtype {dtype!r}.") from exc


class CheckedStore(zarr.storage.Store):
    """
    Wraps a Zarr store and checks every `.zarray` it hands out, so Zarr never builds an array from
    a description that names a codec that is not allowed. Every read of an array, a group listing
    and a fill value passes through `__getitem__`, so there is no way round the check.
    """

    def __init__(self, store: typing.Any, *, allowed_codecs: frozenset[str]) -> None:
        """
        :param store: The Zarr store to wrap.
        :param allowed_codecs: Ids of the codecs the store may name.
        """
        self._store = store
        self._allowed_codecs = allowed_codecs
        self._readable = getattr(store, "_readable", True)
        self._writeable = getattr(store, "_writeable", True)
        self._erasable = getattr(store, "_erasable", True)
        self._listable = getattr(store, "_listable", True)

    def __getitem__(self, key: str) -> typing.Any:
        content = self._store[key]
        if key.rsplit("/", 1)[-1] == _ARRAY_KEY:
            check_array_metadata(bytes(content), key=key, allowed_codecs=self._allowed_codecs)
        return content

    def __setitem__(self, key: str, value: typing.Any) -> None:
        self._store[key] = value

    def __delitem__(self, key: str) -> None:
        del self._store[key]

    def __contains__(self, key: object) -> bool:
        return bool(key in self._store)

    def __iter__(self) -> typing.Iterator[str]:
        return iter(self._store)

    def __len__(self) -> int:
        return len(self._store)

    def listdir(self, path: str = "") -> list[str]:
        return self._store.listdir(path)

    def rmdir(self, path: str = "") -> None:
        self._store.rmdir(path)

    def rename(self, src_path: str, dst_path: str) -> None:
        self._store.rename(src_path, dst_path)

    def getsize(self, path: str = "") -> int:
        return self._store.getsize(path)

    def clear(self) -> None:
        self._store.clear()

    def flush(self) -> None:
        if hasattr(self._store, "flush"):
            self._store.flush()

    def close(self) -> None:
        if hasattr(self._store, "close"):
            self._store.close()
