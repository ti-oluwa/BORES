"""Zarr storage backend"""

import logging
import sys
import typing
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from importlib.metadata import version
from os import PathLike
from pathlib import Path

import numpy as np
import numpy.typing as npt
import orjson
import zarr  # type: ignore[import-untyped]
import zarr.errors  # type: ignore[import-untyped]
from numcodecs.vlen import VLenUTF8
from packaging.version import Version
from zarr.storage import StoreLike  # type: ignore[import-untyped]

from bores.errors import StorageError
from bores.serde.base import SerializableT
from bores.serde.stores.base import (
    DataStore,
    DataValidator,
    EntryMeta,
    _get_group_name,
    _get_index_from_group_name,
    reraise_storage_error,
    validate_path,
)
from bores.serde.stores.utils import (
    LAYOUT_VERSION,
    denormalize_from_storage,
    from_storable,
    normalize_loaded_value,
    sequence_to_ndarray,
    to_storable,
    wire_encode_arrays,
)
from bores.serde.utils import NDARRAY_SENTINEL, native_ndarrays

__all__ = ["ZarrStore"]

IS_PYTHON_310_OR_LOWER = sys.version_info < (3, 11)
ZARR_VERSION_GTE_3 = Version(version("zarr")) >= Version("3.0.0")


logger = logging.getLogger(__name__)

_MISSING_GROUP_ERRORS: tuple[type[Exception], ...] = tuple(
    getattr(zarr.errors, name)
    for name in ("GroupNotFoundError", "PathNotFoundError")
    if hasattr(zarr.errors, name)
)
"""Errors zarr raises when the store holds no group yet."""

_PAYLOAD_GROUP = "payload"
"""Group inside an entry that holds the item's datasets and scalar attributes (layout 2)."""

_COMPRESSION_MIN_ELEMENTS = 1024
"""Arrays with fewer elements are stored uncompressed; a codec would only add overhead."""


# Sentinel for None values to avoid object dtype issues
_NONE_SENTINEL = "__NONE_SENTINEL__"


def _zarr_string_array(value: typing.Sequence[str]) -> npt.NDArray:
    """
    Returns Zarr's native variable-length string representation: plain
    `dtype=object`. No `h5py` dependency - `_create_dataset` recognizes
    `dtype=object` and routes it to `zarr`'s own string handling per
    version: `dtype=str` (zarr's own `StringDType` resolution) on Zarr 3,
    `object_codec=numcodecs.VLenUTF8()` (already a direct dependency via
    `Blosc`) on Zarr 2. Confirmed working on both, verified by testing -
    `h5py` was never actually required for this, it was carried over from
    sharing code with `hdf5.py`.
    """
    return np.asarray(value, dtype=object)


def _sequence_to_ndarray(value: Sequence, path: str) -> npt.NDArray:
    return sequence_to_ndarray(value, path, string_array_factory=_zarr_string_array)


"""
`DataStore` with flattened entry layout.

**Encoding contract**
Path segments are percent-encoded so that the separator character (``->``,
U+2192) and the escape character (``%``) can never appear unescaped in a
segment. This makes path encoding injective: two distinct nested paths can
never produce the same flat key.

    encode: "%" -> "%25",  "->" -> "%E2%86%92"
    decode: reverse of above

**Special value types**
The following non-array leaf types need extra round-trip help and are tagged
in a ``_vtypes`` attr dict stored once per entry group:

    "json" - list/dict that is not a numpy array (serialised via orjson)
    "none" - Python None  (stored as sentinel string, tagged for safety)
    "bool" - Python bool  (JSON round-trips fine but we tag for clarity)

Untagged scalars are int, float, or str and survive attrs round-trips natively.

**Empty sequences**
Written as a zero-length int8 dataset (same as the nested layout) so the
array-vs-scalar distinction is preserved.

**Collision detection**
A debug-mode assertion checks that no two source paths produce the same
encoded flat key. This is a safeguard; in practice attrs field names cannot
collide after encoding.
"""


_SEP = "\u2192"  # -> U+2192  RIGHTWARDS ARROW - path segment separator
_ESC = "%"  # percent  - escape character

_SEP_ENCODED = "%E2%86%92"
_ESC_ENCODED = "%25"


def _encode_segment(s: str) -> str:
    """Percent-encodes `%` and `->` so neither can appear raw in a segment."""
    return s.replace(_ESC, _ESC_ENCODED).replace(_SEP, _SEP_ENCODED)


def _decode_segment(s: str) -> str:
    """Reverses of `_encode_segment`."""
    return s.replace(_SEP_ENCODED, _SEP).replace(_ESC_ENCODED, _ESC)


def _join_path(*segments: str) -> str:
    return _SEP.join(_encode_segment(s) for s in segments)


def _split_path(flat_key: str) -> list[str]:
    return [_decode_segment(s) for s in flat_key.split(_SEP)]


_VTYPE_JSON = "json"  # list-of-mappings or arbitrary list/dict -> orjson
_VTYPE_NONE = "none"  # Python None
_VTYPE_BOOL = "bool"  # Python bool
_VTYPE_LIST = "list"  # an array that was a Python list, so it comes back as one
_VTYPE_SEQUENCE = "sequence"  # a sequence whose elements are stored as children `0`, `1`, ...
_VTYPE_NDARRAY = "ndarray"  # wire format of a small or compactly encoded array -> orjson

_INTERNAL = {"_vtypes", "_meta", "_index", "_group_name", "_layout"}
_LEGACY_INTERNAL = {*_INTERNAL, "count", "version"}
"""Attributes that layout 1 entries kept apart from the data. Those entries sit directly in the entry group."""


def _dumps_json(value: typing.Any) -> str:
    """JSON text for a value that has no array or attribute form, with what JSON lacks tagged."""
    return orjson.dumps(
        to_storable(wire_encode_arrays(value)), option=orjson.OPT_SERIALIZE_NUMPY
    ).decode()


def _holds_array(value: typing.Any) -> bool:
    """Whether a native array sits anywhere inside this mapping or sequence."""
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, Mapping):
        return any(_holds_array(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_holds_array(item) for item in value)
    return False


def _flatten(
    data: typing.Mapping[str, typing.Any],
    prefix: tuple[str, ...] = (),
    out_arrays: dict[str, npt.NDArray] | None = None,
    out_scalars: dict[str, typing.Any] | None = None,
    out_vtypes: dict[str, str] | None = None,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, typing.Any],
    dict[str, str],
]:
    """
    Recursively flattens *data* into three parallel flat dicts.

    :param data: Nested mapping to flatten.
    :param prefix: Current path prefix as a tuple of raw (unencoded) segments.
    :param out_arrays: Accumulator for `{flat_key: ndarray}` pairs.
    :param out_scalars: Accumulator for `{flat_key: scalar}` pairs.
    :param out_vtypes: Accumulator for `{flat_key: vtype_tag}` pairs
        (only entries that need a tag are included).
    :returns: `(arrays, scalars, vtypes)` flat dicts.
    """
    if out_arrays is None:
        out_arrays = {}
    if out_scalars is None:
        out_scalars = {}
    if out_vtypes is None:
        out_vtypes = {}

    for key, value in data.items():
        path = (*prefix, key)
        flat_key = _join_path(*path)

        if value is None:
            out_scalars[flat_key] = _NONE_SENTINEL
            out_vtypes[flat_key] = _VTYPE_NONE
            continue

        if isinstance(value, Mapping):
            if NDARRAY_SENTINEL in value:
                # An array in wire format is one opaque value, not a nest of tiny fields
                out_scalars[flat_key] = orjson.dumps(dict(value)).decode()
                out_vtypes[flat_key] = _VTYPE_NDARRAY
                continue
            if not all(isinstance(name, str) for name in value):
                out_scalars[flat_key] = _dumps_json(value)
                out_vtypes[flat_key] = _VTYPE_JSON
                continue
            _flatten(value, path, out_arrays, out_scalars, out_vtypes)
            continue

        if isinstance(value, np.ndarray):
            if value.dtype == object:
                raise TypeError(f"Cannot store object-dtype array at path {flat_key!r}")
            out_arrays[flat_key] = value
            continue

        # Convert numpy scalars to Python native
        if isinstance(value, (np.integer, np.floating)):
            out_scalars[flat_key] = value.item()
            continue

        if isinstance(value, np.bool_):
            out_scalars[flat_key] = bool(value)
            out_vtypes[flat_key] = _VTYPE_BOOL
            continue

        if isinstance(value, bytes):
            out_scalars[flat_key] = _dumps_json(value)
            out_vtypes[flat_key] = _VTYPE_JSON
            continue

        if isinstance(value, Sequence) and not isinstance(value, str):
            if not value:
                # Empty sequence -> zero-length dataset
                out_arrays[flat_key] = np.empty((0,), dtype=np.int8)
                out_vtypes[flat_key] = _VTYPE_LIST
                continue

            if _holds_array(value):
                # An array in a list stays a native, compressed array: each element is stored
                # as a child of the list's own path
                out_vtypes[flat_key] = _VTYPE_SEQUENCE
                _flatten(
                    {str(position): element for position, element in enumerate(value)},
                    path,
                    out_arrays,
                    out_scalars,
                    out_vtypes,
                )
                continue

            if any(isinstance(element, Mapping) for element in value):
                # Lists of small mappings (well perforations, schedule entries, ...) are one
                # JSON value rather than a nest of tiny attributes
                out_scalars[flat_key] = _dumps_json([dict(item) for item in value])
                out_vtypes[flat_key] = _VTYPE_JSON
                continue

            # Homogeneous sequence of scalars -> ndarray; anything else is JSON
            try:
                array = _sequence_to_ndarray(value, path=flat_key)
            except TypeError:
                out_scalars[flat_key] = _dumps_json(value)
                out_vtypes[flat_key] = _VTYPE_JSON
                continue
            out_arrays[flat_key] = array
            out_vtypes[flat_key] = _VTYPE_LIST
            continue

        if isinstance(value, bool):
            out_scalars[flat_key] = value
            out_vtypes[flat_key] = _VTYPE_BOOL
            continue

        # other scalars, int, float, str, etc.
        out_scalars[flat_key] = value

    return out_arrays, out_scalars, out_vtypes


def _unflatten(
    arrays: dict[str, npt.NDArray],
    scalars: dict[str, typing.Any],
    vtypes: dict[str, str],
) -> dict[str, typing.Any]:
    """
    Reconstructs a nested dict from the three flat dicts produced by `_flatten`.

    :param arrays: `{flat_key: ndarray}` - from zarr array datasets.
    :param scalars: `{flat_key: scalar}` - from zarr group attrs.
    :param vtypes: `{flat_key: vtype_tag}` - from the `_vtypes` attr.
    :returns: Reconstructed nested dict.
    """
    result: dict[str, typing.Any] = {}

    def _set_nested(d: dict, parts: list[str], value: typing.Any) -> None:
        for part in parts[:-1]:
            if part not in d:
                d[part] = {}
            elif not isinstance(d[part], dict):
                # A scalar was registered at a prefix that is also a path
                # prefix for deeper keys. This should never happen with
                # well-formed attrs classes, but we should guard anyway.
                raise StorageError(
                    f"Path conflict at segment {part!r}: "
                    f"expected dict, got {type(d[part]).__name__}"
                )
            d = d[part]
        d[parts[-1]] = value

    for flat_key, array in arrays.items():
        parts = _split_path(flat_key)
        value = normalize_loaded_value(array)
        if isinstance(value, np.ndarray) and vtypes.get(flat_key) == _VTYPE_LIST:
            value = value.tolist()
        _set_nested(result, parts, value)

    for flat_key, raw in scalars.items():
        parts = _split_path(flat_key)
        vtype = vtypes.get(flat_key)

        if vtype == _VTYPE_NONE:
            value = None
        elif vtype == _VTYPE_JSON:
            value = denormalize_from_storage(from_storable(orjson.loads(raw)))
        elif vtype == _VTYPE_NDARRAY:
            value = orjson.loads(raw)
        elif vtype == _VTYPE_BOOL:
            value = bool(raw)
        else:
            value = denormalize_from_storage(raw)

        _set_nested(result, parts, value)

    # Children `0`, `1`, ... of a sequence go back into a list, innermost sequence first
    sequence_paths = sorted(
        (_split_path(flat_key) for flat_key, vtype in vtypes.items() if vtype == _VTYPE_SEQUENCE),
        key=len,
        reverse=True,
    )
    for parts in sequence_paths:
        holder = result
        for part in parts[:-1]:
            holder = holder[part]
        children = holder[parts[-1]]
        holder[parts[-1]] = [children[str(position)] for position in range(len(children))]
    return result


def _read_complete_array(array: zarr.Array, *, name: str) -> np.ndarray:
    """
    Reads a Zarr array, refusing one with chunks missing from the store.

    A chunk that is gone (a partial copy, a crash, a deleted file) would otherwise read back as
    the fill value, and the entry would load with silent zeros in it.

    :param array: The array to read.
    :param name: Its name, for the error message.
    :returns: The array's data.
    :raises StorageError: If any chunk is missing.
    """
    if array.nchunks_initialized != array.nchunks:
        raise StorageError(
            f"Array '{name}' is missing {array.nchunks - array.nchunks_initialized} of "
            f"{array.nchunks} chunks; the store is incomplete or damaged."
        )
    return array[:]


class ZarrStore(DataStore[SerializableT, zarr.Group]):
    """
    Zarr-based storage.

    Fast, efficient compression with lazy loading.
    Good for large 3D numpy arrays.

    **Layout**

    ```mermaid
    <root.zarr>/
        entry_0000000000/          <- one group per item
            attrs:
                _meta:             <- user metadata
                _index:            <- insertion index, written last (commits the entry)
                _group_name:       <- group name
                _layout:           <- layout version
            payload/               <- the item's data, apart from the metadata
                <encoded->path>     <- zarr dataset  (large dense numpy arrays)
                attrs:
                    <encoded->path> <- scalar values, small or compactly encoded arrays (JSON)
                    _vtypes:       <- type tags for non-trivial scalars
        entry_0000000001/
        ...
        attrs:
            count: N
    ```

    All nesting from the original `Serializable.dump()` dict is
    encoded into flat dataset/attr names using `->`-separated percent-encoded
    path segments. No sub-groups are created inside the payload, so every
    `append` performs exactly `(number of arrays)` `create_dataset` calls
    plus two `attrs.update` calls.

    Keeping the metadata apart from the payload means `entries()` and predicate filtering
    only read a few bytes per entry, however much data the entry holds.

    An entry only exists once its `_index` attribute is written, which is the last thing
    `append` does. A crash halfway through an entry leaves a group that is ignored when
    reading and rewritten by the next `append`.

    **Arrays**

    Dense arrays with at least `native_array_min_size` cells are written as chunked, compressed
    zarr arrays. Arrays that are uniform, layered or sparse keep their compact encoding, and
    small arrays stay inline, because both are smaller than a zarr array would be.

    **Persistent-handle notes**

    Same as the nested layout. `open(mode="a")` stores the root group in
    `self._handle`; `close()` flushes `_pending_count` and releases it.
    `consolidate` defaults to `False`; pass `close(consolidate=True)`
    when you want fast subsequent reads.
    """

    can_append: bool = True

    def __init__(
        self,
        store: StoreLike | PathLike | str,
        compressor: typing.Literal["zstd", "lz4", "blosclz"] = "lz4",
        compression_level: int = 1,
        chunks: tuple[int, ...] | None = None,
        *,
        native_arrays: bool = True,
        native_array_min_size: int = 4096,
    ) -> None:
        """
        Initialises the store.

        :param store: Zarr store (file path, directory, or `Store` object).
        :param compressor: Compression algorithm - `'lz4'`, `'zstd'`, or
            `'blosclz'`.
        :param compression_level: Compression level (1-9).
        :param chunks: Optional explicit chunk shape. Only used for arrays of the same rank;
            every other array gets a chunk shape chosen by zarr.
        :param native_arrays: Write large dense arrays as zarr arrays. If `False` every array
            is written in the base64 wire format, as the first versions of this store did.
        :param native_array_min_size: Smallest number of cells for an array to become a zarr array.
        :raises StorageError: If the path is invalid or has an incompatible
            extension.
        """
        super().__init__()
        self.store = (
            validate_path(store, is_directory=True, create_if_not_exists=True)
            if isinstance(store, (str, PathLike))
            else store
        )
        self.chunks = chunks
        self.native_arrays = native_arrays
        self.native_array_min_size = native_array_min_size
        # Index the next appended entry gets. Seeded when a handle is opened and kept in memory
        # so appends do not have to look at the store.
        self._pending_count: int = 0

        # if IS_PYTHON_310_OR_LOWER:
        from numcodecs import Blosc

        self.compressor = Blosc(
            cname=compressor, clevel=compression_level, shuffle=Blosc.BITSHUFFLE
        )
        # else:
        #     from zarr.codecs import BloscCodec, BloscShuffle  # type: ignore[import]

        #     self.compressor = BloscCodec(
        #         cname=compressor,
        #         clevel=compression_level,
        #         shuffle=BloscShuffle.bitshuffle,
        #     )

    @staticmethod
    def _next_index(root: zarr.Group) -> int:
        """
        Returns the index the next entry should get.

        The `count` attribute is only a hint, because it is written when the store is closed
        and a crash leaves it behind. Existing entries beyond it are skipped, and a last entry
        that was never committed (no `_index` attribute) is reused so it gets rewritten.
        """
        index = int(root.attrs.get("count", 0))  # type: ignore[arg-type]
        while _get_group_name(index) in root:
            index += 1
        if index > 0 and "_index" not in root[_get_group_name(index - 1)].attrs:  # type: ignore[index]
            index -= 1
        return index

    def open(self, mode: str = "a", **kwargs: typing.Any) -> None:
        """
        Opens the Zarr root group and attaches it to `self._handle`.

        :param mode: Zarr open mode - `"a"` (append/create), `"r"`
            (read-only), `"w"` (truncate).
        :raises StorageError: If the group cannot be opened.
        """
        if self._handle is not None:
            return
        try:
            handle = zarr.open_group(
                store=self.store,
                mode=mode,  # type: ignore[arg-type]
                zarr_version=2,
            )
            self._pending_count = 0 if mode == "r" else self._next_index(handle)
        except Exception as exc:
            raise StorageError(f"Failed to open {self.__class__.__name__}: {exc}") from exc
        self._handle = handle
        logger.debug(f"{self.__class__.__name__} opened (mode={mode!r}): {self.store!s}")

    def close(self, consolidate: bool = False) -> None:
        """
        Writes the entry count and releases the open Zarr handle.

        :param consolidate: If `True`, call `zarr.consolidate_metadata`
            before releasing. False by default. Pass `True` when you want
            faster subsequent reads and are willing to pay the one-time
            directory scan cost.
        :raises StorageError: If the count cannot be written. The handle is released either way.
        """
        if self._handle is None:
            return

        handle, self._handle = self._handle, None
        next_index, self._pending_count = self._pending_count, 0
        try:
            if not handle.read_only:
                handle.attrs["count"] = next_index
        except Exception as exc:
            raise StorageError(f"Failed to close {self.__class__.__name__}: {exc}") from exc

        if consolidate and isinstance(self.store, Path) and self.store.exists():
            try:
                zarr.consolidate_metadata(self.store)  # type: ignore[arg-type]
            except Exception as exc:
                logger.error(
                    f"An error occurred while consolidating metadata: {exc}",
                    exc_info=True,
                )

    @contextmanager
    def _released_handle(self) -> typing.Generator[None, None, None]:
        """Closes the persistent handle (if any) for the block and reopens it in append mode."""
        had_open_handle = self._handle is not None
        if had_open_handle:
            self.close()
        try:
            yield
        finally:
            if had_open_handle:
                self.open(mode="a")

    def _get_chunks(self, shape: tuple[int, ...]) -> tuple[int, ...] | bool:
        """The configured chunk shape if it fits this rank, otherwise `True` (zarr decides)."""
        if 0 in shape:
            # A chunk can not be empty, even for an array that has no elements along an axis.
            return tuple(max(1, size) for size in shape)
        if self.chunks and len(self.chunks) == len(shape):
            return tuple(
                max(1, min(chunk, size)) for chunk, size in zip(self.chunks, shape, strict=True)
            )
        return True

    def _create_dataset(self, group: zarr.Group, name: str, data: np.ndarray) -> zarr.Array:
        chunks = self._get_chunks(data.shape)
        is_string_array = data.dtype == object
        compressor = self.compressor if data.size >= _COMPRESSION_MIN_ELEMENTS else None
        # `_sequence_to_ndarray`/`_zarr_string_array` only ever produce
        # `dtype=object` for the "sequence of str" case (every other path
        # raises rather than falling back to `object`), so this is an
        # unambiguous signal, not a heuristic.
        if ZARR_VERSION_GTE_3:
            return group.create_array(  # type: ignore
                name=name,
                data=data,
                dtype=str if is_string_array else data.dtype,
                chunks="auto" if chunks is True else chunks,
                compressor=compressor,
                # No fill value, so a chunk that was never written cannot pass for zeros
                fill_value=None,
                overwrite=True,
            )
        return group.create_dataset(
            name=name,
            data=data,
            shape=data.shape,
            dtype=object if is_string_array else data.dtype,
            object_codec=VLenUTF8() if is_string_array else None,
            chunks=chunks,
            compressor=compressor,
            fill_value=None,
            overwrite=True,
        )

    def _open_root(self, mode: str) -> zarr.Group:
        """
        Returns the active root group.

        Reuses the persistent handle when open; otherwise opens a transient
        group for this call only.
        """
        if self._handle is not None:
            return self._handle
        return zarr.open_group(store=self.store, mode=mode, zarr_version=2)  # type: ignore[arg-type]

    def _existing_root(self) -> zarr.Group | None:
        """The root group for reading, or None if nothing has been written to the store yet."""
        try:
            return self._open_root("r")
        except _MISSING_GROUP_ERRORS:
            return None

    def _dump_item(self, item: SerializableT) -> Mapping[str, typing.Any]:
        if not self.native_arrays:
            return item.dump()
        with native_ndarrays(min_size=self.native_array_min_size):
            dumped = item.dump()
        return dumped

    def _write_entry(
        self,
        root: zarr.Group,
        index: int,
        item: SerializableT,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        """
        Writes one `Serializable` into *root* at position *index*.

        The payload group contains only flat datasets and one `attrs.update` call for all
        scalar values (keyed by encoded path). No sub-groups are created below it.
        """
        group_name = _get_group_name(index)
        # `overwrite` clears whatever a crashed write left behind under this name
        item_group = root.create_group(group_name, overwrite=True)
        payload_group = item_group.create_group(_PAYLOAD_GROUP)

        arrays, scalars, vtypes = _flatten(self._dump_item(item))

        # Collision guard. Two paths must never produce the same key
        assert len(arrays) + len(scalars) == len(set(list(arrays) + list(scalars))), (
            "Flat key collision detected in entry. Field names contain the "
            "separator character after encoding. This is a bug."
        )

        # Write all arrays as flat datasets
        for flat_key, array in arrays.items():
            self._create_dataset(payload_group, name=flat_key, data=array)
        payload_group.attrs.update({**scalars, "_vtypes": vtypes})

        entry_meta = meta(item) if meta is not None else {}
        item_group.attrs.update({
            "_meta": entry_meta,
            "_group_name": group_name,
            "_layout": LAYOUT_VERSION,
            "_index": index,  # Written last: this is what makes the entry exist for readers
        })
        return EntryMeta(idx=index, group_name=group_name, meta=entry_meta)

    def _read_entry(self, item_group: zarr.Group) -> dict[str, typing.Any]:
        """
        Reconstructs a nested dict from a flat entry group.

        Strips internal metadata keys before returning.
        """
        layout = int(item_group.attrs.get("_layout", 1))  # type: ignore[arg-type]
        if layout >= LAYOUT_VERSION:
            source, internal = item_group[_PAYLOAD_GROUP], _INTERNAL  # type: ignore[index]
        else:
            source, internal = item_group, _LEGACY_INTERNAL

        # Collect flat arrays
        arrays = {
            key: _read_complete_array(source[key], name=key)  # type: ignore[index]
            for key in source.array_keys()  # type: ignore[attr-defined]
        }

        # Collect flat scalars, stripping internal keys
        scalars: dict[str, typing.Any] = {
            k: v for k, v in source.attrs.items() if k not in internal
        }
        vtypes: dict[str, str] = dict(source.attrs.get("_vtypes", {}))
        return _unflatten(arrays, scalars, vtypes)  # type: ignore[arg-type]

    @staticmethod
    def _entry_meta(group: zarr.Group, name: str) -> EntryMeta | None:
        """The metadata record of an entry group, or None if `name` is not a committed entry."""
        idx = _get_index_from_group_name(name)
        if idx is None or "_index" not in group.attrs:
            return None
        return EntryMeta(idx=idx, group_name=name, meta=dict(group.attrs.get("_meta", {})))  # type: ignore[arg-type]

    @reraise_storage_error
    def dump(
        self,
        data: typing.Iterable[SerializableT],
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> None:
        """
        Persists *data*, always overwriting any existing content.

        :param data: Iterable of `Serializable` instances.
        :param validator: Optional per-item validator/transformer.
        :param meta: Optional callable returning a metadata dict for each item.
        """
        with self._released_handle():
            root = zarr.open_group(store=self.store, mode="w", zarr_version=2)  # type: ignore[arg-type]
            count = 0
            for index, item in enumerate(data):
                if validator is not None:
                    item = validator(item)
                self._write_entry(root=root, index=index, item=item, meta=meta)
                count += 1

            root.attrs["count"] = count
        logger.debug(
            f"{self.__class__.__name__}: dump complete, {count} entries -> {self.store!s}"
        )

    @reraise_storage_error
    def append(
        self,
        item: SerializableT,
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        """
        Appends a single item without rewriting existing entries.

        :param item: The `Serializable` instance to persist.
        :param validator: Optional validator/transformer applied before writing.
        :param meta: Optional callable returning a metadata dict.
        :returns: The `EntryMeta` record for the appended item.
        """
        root = self._open_root("a")
        index = self._pending_count if self._handle is not None else self._next_index(root)

        if validator is not None:
            item = validator(item)

        entry = self._write_entry(root=root, index=index, item=item, meta=meta)
        if self._handle is not None:
            self._pending_count = index + 1  # Written to the store on `close()`
        else:
            root.attrs["count"] = index + 1

        logger.debug(f"{self.__class__.__name__}: appended entry {entry.idx}")
        return entry

    @reraise_storage_error
    def entries(self) -> list[EntryMeta]:
        """
        Returns metadata for every stored item in insertion order.

        Does not deserialise any payload data.

        :returns: List of `EntryMeta` instances in insertion order.
        """
        root = self._existing_root()
        if root is None:
            return []

        metas = []
        for name in sorted(root.group_keys()):  # type: ignore[attr-defined]
            entry_meta = self._entry_meta(group=root[name], name=name)  # type: ignore[arg-type,index]
            if entry_meta is not None:
                metas.append(entry_meta)
        return metas

    @reraise_storage_error
    def load(
        self,
        typ: type[SerializableT],
        indices: typing.Sequence[int] | None = None,
        predicate: typing.Callable[[EntryMeta], bool] | None = None,
        validator: DataValidator[SerializableT] | None = None,
    ) -> typing.Generator[SerializableT, None, None]:
        """
        Loads and yield items from the store in insertion order.

        Filtering is applied before any array data is deserialised.

        :param typ: The `Serializable` subclass to deserialise into.
        :param indices: If given, load only entries at these positions, in the order given.
            Unknown positions raise `IndexError`.
        :param predicate: If given (and `indices` is `None`), yield only
            entries for which `predicate(entry_meta)` returns `True`.
        :param validator: Optional post-load callable applied before yielding.
        :returns: Generator of deserialised items.
        """
        root = self._existing_root()
        if root is None:
            if indices:
                raise IndexError(f"Entry index {indices[0]} is out of range")
            return

        if indices is not None:
            names = []
            for index in indices:
                name = _get_group_name(index)
                if index < 0 or name not in root or "_index" not in root[name].attrs:  # type: ignore[index]
                    raise IndexError(f"Entry index {index} is out of range")
                names.append(name)
        else:
            names = []
            for name in sorted(root.group_keys()):  # type: ignore[attr-defined]
                entry_meta = self._entry_meta(group=root[name], name=name)  # type: ignore[arg-type,index]
                if entry_meta is None:
                    continue
                if predicate is None or predicate(entry_meta):
                    names.append(name)

        for name in names:
            loaded = typ.load(self._read_entry(root[name]))  # type: ignore[arg-type,index]
            yield validator(loaded) if validator is not None else loaded

    def flush(self) -> None:
        """Clears every data item stored (destructive)."""
        with self._released_handle():
            zarr.open_group(store=self.store, mode="w", zarr_version=2)  # type: ignore[arg-type]

    def __repr__(self) -> str:
        cname = getattr(self.compressor, "cname", str(self.compressor))
        return f"{self.__class__.__name__}(store={self.store!r}, compressor={cname!r})"
