"""HDF5 storage backend"""

import logging
import typing
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from os import PathLike

import h5py  # type: ignore[import-untyped]
import numpy as np
import numpy.typing as npt
import orjson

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
    normalize_for_storage,
    normalize_loaded_value,
    sequence_to_ndarray,
    to_storable,
)
from bores.serde.utils import NDARRAY_SENTINEL, native_ndarrays

__all__ = ["HDF5Store"]

logger = logging.getLogger(__name__)


def _hdf5_string_array(value: typing.Sequence[str]) -> npt.NDArray:
    """
    Returns HDF5's native variable-length string representation
    (`h5py.string_dtype`), falling back to fixed-width unicode (`'U'`) on
    older `h5py` that lacks it.
    """
    if hasattr(h5py, "string_dtype"):
        return np.asarray(value, dtype=h5py.string_dtype(encoding="utf-8"))
    return np.asarray(value, dtype="U")


def _sequence_to_ndarray(value: Sequence, path: str) -> npt.NDArray:
    return sequence_to_ndarray(value, path, string_array_factory=_hdf5_string_array)


_SEQUENCE_ATTR = "_sequence"
"""Attribute that marks a group as a sequence of mappings (its children are named `0`, `1`, ...)."""

_JSON_KEYS_ATTR = "_json_keys"
"""Group attribute listing the attributes that hold JSON text, for values no dataset can hold."""

_LIST_ATTR = "_list"
"""Dataset attribute marking an array that was a Python list, so it comes back as one."""

_ENTRY_ATTRS = ("_meta", "_index", "_group_name", "_layout")
"""Attributes the store adds to every entry group. They never reach the deserialiser."""

_COMPRESSION_MIN_ELEMENTS = 1024
"""Datasets with fewer elements stay contiguous and uncompressed; filters would only add overhead."""


def _normalize_loaded_mapping_sequence(value: typing.Any) -> typing.Any:
    """
    Detects if a loaded mapping represents a sequence and converts it back.

    Only used for entries written before groups were tagged (layout version 1), where a
    group whose keys are all digits could not be told apart from a sequence.
    """
    if (
        isinstance(value, dict)
        and value
        and all(isinstance(k, str) and k.isdigit() for k in value)
    ):
        max_idx = max(int(k) for k in value)
        result = []
        for i in range(max_idx + 1):
            key = str(i)
            if key in value:
                result.append(value[key])
            else:
                result.append(None)
        return result
    return value


class HDF5Store(DataStore[SerializableT, h5py.File]):
    """
    HDF5-based storage.

    Industry standard, good compression, wide tool support.
    May be faster than Zarr for non-parallel workloads.

    Layout:
    ```mermaid
    <file.h5>
        /entry_0000000000      <- one group per item
            <field>            <- dataset  (large dense numpy arrays, chunked and compressed)
            <small array>/     <- group whose attrs hold a small or compactly encoded array
            <nested>/          <- subgroup (mappings / sequences of mappings)
                                    attrs hold scalars, strings, None sentinels
            attrs: _meta, _group_name, _layout, _index
        /entry_0000000001
        ...
        (file attrs: count)
    ```

    An entry only exists once its `_index` attribute is written, which is the last thing
    `append` does. A crash halfway through an entry therefore leaves a group that is ignored
    when reading and rewritten by the next `append`, instead of a corrupt entry.

    **Arrays**

    Dense arrays with at least `native_array_min_size` cells are written as native HDF5
    datasets: no base64 text, no extra copy, chunked, compressed and readable by any HDF5
    tool. Arrays that are uniform, layered or sparse keep their compact encoding, and small
    arrays stay inline, because both are smaller than a dataset would be.

    **Persistent-handle notes**

    `open(mode="a")` opens the HDF5 file once via `h5py.File` and stores
    the file object in `self._handle`. All subsequent `append` /
    `load` / `entries` calls reuse the same open file descriptor, avoiding
    the open/close cost on every call. `close()` flushes and closes the
    `h5py.File` and sets `self._handle = None`.

    Typical high-throughput usage:

    ```python
    with store(mode="a"):
        for state in simulation():
            store.append(state)
    ```

    Note: Calling `dump()` while a handle is open will temporarily close the
    handle (to safely truncate the file), perform the write, then reopen
    it in `"a"` mode so subsequent `append` calls continue to work.
    """

    can_append: bool = True

    def __init__(
        self,
        filepath: PathLike | str,
        compression: typing.Literal["gzip", "lzf", "szip"] | None = "gzip",
        compression_opts: int = 3,
        chunks: tuple[int, ...] | None = None,
        *,
        shuffle: bool = True,
        native_arrays: bool = True,
        native_array_min_size: int = 4096,
    ):
        """
        Initializes the store

        :param filepath: Path to the HDF5 file
        :param compression: Compression algorithm - 'gzip', 'lzf', 'szip', or `None` for none.
            Writing a 9 MB array takes roughly 8 ms uncompressed, 60 ms with `lzf` and
            100-190 ms with `gzip`, for 0-70% smaller files depending on the data.
        :param compression_opts: Compression level (1-9). Only used for gzip.
        :param chunks: Custom chunk shape for datasets. Only used for datasets of the same
            rank; every other dataset gets a chunk shape chosen by HDF5.
        :param shuffle: Apply the HDF5 shuffle filter before compressing. On by default: it halves
            the time and size for floating point fields (about 2.7 s to 1.3 s for a 1.5M-cell state).
        :param native_arrays: Write large dense arrays as HDF5 datasets. If `False` every array
            is written in the base64 wire format, as the first versions of this store did.
        :param native_array_min_size: Smallest number of cells for an array to become a dataset.
        :raises StorageError: If filepath is invalid or has wrong extension
        """
        super().__init__()
        self.filepath = validate_path(
            filepath, expected_extension=".h5", create_if_not_exists=True
        )
        self.compression = compression
        self.compression_opts = compression_opts
        self.chunks = chunks
        self.shuffle = shuffle
        self.native_arrays = native_arrays
        self.native_array_min_size = native_array_min_size
        # Index the next appended entry gets. Seeded when a handle is opened and kept in memory
        # so appends do not have to look at the file.
        self._pending_count: int = 0

    def _is_blank_file(self) -> bool:
        """True if the file is missing or empty (the constructor creates an empty file)."""
        return not self.filepath.exists() or self.filepath.stat().st_size == 0

    @staticmethod
    def _next_index(file: h5py.File) -> int:
        """
        Returns the index the next entry should get.

        The `count` attribute is only a hint, because it is written when the file is closed
        and a crash leaves it behind. Existing entries beyond it are skipped, and a last entry
        that was never committed (no `_index` attribute) is reused so it gets rewritten.
        """
        index = int(file.attrs.get("count", 0))
        while _get_group_name(index) in file:
            index += 1
        if index > 0 and "_index" not in file[_get_group_name(index - 1)].attrs:
            index -= 1
        return index

    def open(self, mode: str = "a", **kwargs: typing.Any) -> None:
        """
        Opens the HDF5 file and attaches the `h5py.File` to `self._handle`.

        :param mode: h5py open mode - `"a"` (append/create), `"r"`
            (read-only), `"w"` (truncate).
        :raises StorageError: If the file cannot be opened.
        """
        if self._handle is not None:
            logger.debug(
                f"`{self.__class__.__name__}.open()` called while handle already open; ignored."
            )
            return

        try:
            handle = h5py.File(str(self.filepath), mode=mode, **kwargs)
        except Exception as exc:
            raise StorageError(f"Failed to open {self.__class__.__name__}: {exc}") from exc

        try:
            self._pending_count = 0 if mode == "r" else self._next_index(handle)
        except Exception as exc:
            handle.close()
            raise StorageError(f"Failed to open {self.__class__.__name__}: {exc}") from exc
        self._handle = handle
        logger.debug(f"{self.__class__.__name__} opened (mode={mode!r}): {self.filepath!r}")

    def close(self) -> None:
        """
        Writes the entry count and closes the open `h5py.File`.

        Idempotent. Safe to call when no handle is open.

        :raises StorageError: If the file cannot be flushed or closed. The handle is released
            either way.
        """
        if self._handle is None:
            return

        handle, self._handle = self._handle, None
        next_index, self._pending_count = self._pending_count, 0
        try:
            if handle.mode != "r":
                handle.attrs["count"] = next_index
            handle.flush()
        except Exception as exc:
            raise StorageError(f"Failed to close {self.__class__.__name__}: {exc}") from exc
        finally:
            handle.close()
        logger.debug(f"{self.__class__.__name__} closed: {self.filepath}")

    @contextmanager
    def _get_file(self, mode: str) -> typing.Generator[h5py.File, None, None]:
        """
        Yields an open `h5py.File.`

        If a persistent handle is open, yield it directly (ignoring *mode*).
        Otherwise open a transient file, yield it, and close it on exit.
        """
        if self._handle is not None:
            yield self._handle
            return  # Caller owns the handle, hence we must not close it
        else:
            f = h5py.File(str(self.filepath), mode=mode)
            try:
                yield f
            finally:
                f.close()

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
        """The configured chunk shape if it fits this rank, otherwise `True` (HDF5 decides)."""
        if self.chunks and len(self.chunks) == len(shape):
            return tuple(
                max(1, min(chunk, size)) for chunk, size in zip(self.chunks, shape, strict=True)
            )
        return True

    def _create_dataset(self, group: h5py.Group, name: str, data: np.ndarray):
        if name in group:
            del group[name]
        if data.ndim == 0 or data.size < _COMPRESSION_MIN_ELEMENTS:
            return group.create_dataset(name=name, data=data)

        filters: dict[str, typing.Any] = {}
        if self.compression is not None:
            filters["compression"] = self.compression
            filters["shuffle"] = self.shuffle
            if self.compression == "gzip":
                # `lzf` takes no options and `szip` takes a tuple, so only gzip gets the level
                filters["compression_opts"] = self.compression_opts

        # Chunking only pays for filters or when asked for. Without either the dataset is stored
        # contiguously, which is smaller (HDF5 pads the edge chunks) and faster to write and read.
        chunks = self._get_chunks(data.shape)
        wants_chunks = self.compression is not None or isinstance(chunks, tuple)
        return group.create_dataset(
            name=name,
            data=data,
            chunks=chunks if wants_chunks else None,
            **filters,
        )

    @staticmethod
    def _write_array_payload(group: h5py.Group, key: str, payload: Mapping[str, typing.Any]):
        """Writes the wire format of an array as the attributes of its own group."""
        array_group = group.create_group(key)
        for field, field_value in payload.items():
            if field == "shape":
                field_value = np.asarray(field_value, dtype=np.int64)
            array_group.attrs[field] = field_value

    @staticmethod
    def _write_json_value(group: h5py.Group, key: str, value: typing.Any) -> None:
        """Stores a value no dataset can hold (bytes, mixed lists, non-string keys) as JSON text."""
        group.attrs[key] = orjson.dumps(
            to_storable(value), option=orjson.OPT_SERIALIZE_NUMPY
        ).decode()
        keys = orjson.loads(group.attrs.get(_JSON_KEYS_ATTR, "[]"))
        group.attrs[_JSON_KEYS_ATTR] = orjson.dumps([*keys, key]).decode()

    def _write_data(self, group: h5py.Group, data: Mapping[str, typing.Any]) -> None:
        """Writes `data`, which must already be normalized by `normalize_for_storage`."""
        for key, value in data.items():
            if "/" in key:
                raise ValueError(f"HDF5 cannot store the key {key!r}: '/' is reserved")

            if isinstance(value, Mapping):
                if NDARRAY_SENTINEL in value:
                    self._write_array_payload(group=group, key=key, payload=value)
                elif not all(isinstance(name, str) for name in value):
                    self._write_json_value(group=group, key=key, value=value)
                else:
                    self._write_data(group=group.create_group(key), data=value)

            elif isinstance(value, np.ndarray):
                if value.dtype == object:
                    raise TypeError(f"HDF5 cannot store object-dtype arrays: {group.name}/{key}")
                self._create_dataset(group=group, name=key, data=value)

            elif isinstance(value, (np.integer, np.floating)):
                group.attrs[key] = value.item()
            elif isinstance(value, np.bool_):
                group.attrs[key] = bool(value)
            elif isinstance(value, bytes):
                self._write_json_value(group=group, key=key, value=value)

            elif isinstance(value, Sequence) and not isinstance(value, str):
                if not value:
                    dataset = self._create_dataset(
                        group=group, name=key, data=np.empty((0,), dtype=np.int8)
                    )
                    dataset.attrs[_LIST_ATTR] = True
                    continue
                if any(isinstance(element, (Mapping, np.ndarray)) for element in value):
                    # Each element is written as its own child, so an array in a list is still a
                    # native, compressed dataset and a mapping is still a group
                    sequence_group = group.create_group(key)
                    sequence_group.attrs[_SEQUENCE_ATTR] = True
                    self._write_data(
                        group=sequence_group,
                        data={str(position): element for position, element in enumerate(value)},
                    )
                    continue
                try:
                    array = _sequence_to_ndarray(value=value, path=f"{group.name}/{key}")
                except TypeError:
                    self._write_json_value(group=group, key=key, value=value)
                    continue
                dataset = self._create_dataset(group=group, name=key, data=array)
                dataset.attrs[_LIST_ATTR] = True

            else:
                group.attrs[key] = value

    def _dump_item(self, item: SerializableT) -> Mapping[str, typing.Any]:
        if not self.native_arrays:
            return normalize_for_storage(item.dump())
        with native_ndarrays(min_size=self.native_array_min_size):
            dumped = item.dump()
        return normalize_for_storage(dumped)

    def _write_entry(
        self,
        f: h5py.File,
        index: int,
        item: SerializableT,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        group_name = _get_group_name(index)
        if group_name in f:
            del f[group_name]  # Left over from a crashed write; never merge with new data
        item_group = f.create_group(group_name)
        self._write_data(group=item_group, data=self._dump_item(item))
        entry_meta = meta(item) if meta is not None else {}
        item_group.attrs["_meta"] = orjson.dumps(entry_meta)
        item_group.attrs["_group_name"] = group_name
        item_group.attrs["_layout"] = LAYOUT_VERSION
        # Written last: this is what makes the entry exist for readers
        item_group.attrs["_index"] = index
        return EntryMeta(idx=index, group_name=group_name, meta=entry_meta)

    def _read_group(self, group: h5py.Group, layout: int, *, is_entry: bool = False) -> typing.Any:
        data: dict[str, typing.Any] = {}
        for key in group:
            item = group[key]
            if isinstance(item, h5py.Dataset):
                # h5py reads strings as bytes, which only decode as ASCII downstream
                values = (
                    item.asstr()[()]
                    if h5py.check_string_dtype(item.dtype) is not None
                    else item[()]
                )
                value = normalize_loaded_value(values)
                if isinstance(value, np.ndarray) and item.attrs.get(_LIST_ATTR, False):
                    value = value.tolist()
                data[key] = value
            elif isinstance(item, h5py.Group):
                data[key] = self._read_group(group=item, layout=layout)

        is_sequence = layout >= LAYOUT_VERSION and bool(group.attrs.get(_SEQUENCE_ATTR, False))
        json_keys = frozenset(orjson.loads(group.attrs.get(_JSON_KEYS_ATTR, "[]")))
        for attr_name in group.attrs:
            if attr_name in (_SEQUENCE_ATTR, _JSON_KEYS_ATTR):
                continue
            if attr_name in json_keys:
                data[attr_name] = denormalize_from_storage(
                    from_storable(orjson.loads(group.attrs[attr_name]))
                )
                continue
            data[attr_name] = denormalize_from_storage(group.attrs[attr_name])

        if is_sequence:
            return [data[str(position)] for position in range(len(data))]
        if layout < LAYOUT_VERSION and not is_entry:
            return _normalize_loaded_mapping_sequence(data)
        return data

    def _read_entry(self, group: h5py.Group) -> dict[str, typing.Any]:
        layout = int(group.attrs.get("_layout", 1))
        data = self._read_group(group=group, layout=layout, is_entry=True)
        for name in _ENTRY_ATTRS:
            data.pop(name, None)
        return data

    @staticmethod
    def _entry_meta(group: h5py.Group, name: str) -> EntryMeta | None:
        """The metadata record of an entry group, or None if `name` is not a committed entry."""
        idx = _get_index_from_group_name(name)
        if idx is None or "_index" not in group.attrs:
            return None
        return EntryMeta(
            idx=idx,
            group_name=name,
            meta=orjson.loads(group.attrs.get("_meta", "{}")),
        )

    @reraise_storage_error
    def dump(
        self,
        data: typing.Iterable[SerializableT],
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> None:
        # `dump` always truncates, so it uses a dedicated truncating file and never reuses
        # a persistent append handle
        with self._released_handle(), h5py.File(str(self.filepath), mode="w") as f:
            count = 0
            for index, item in enumerate(data):
                if validator is not None:
                    item = validator(item)
                self._write_entry(f=f, index=index, item=item, meta=meta)
                logger.debug(f"{self.__class__.__name__}: wrote entry {index}")
                count += 1
            f.attrs["count"] = count
        logger.debug(
            f"{self.__class__.__name__}: dump complete, {count} entries -> {self.filepath}"
        )

    @reraise_storage_error
    def append(
        self,
        item: SerializableT,
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        with self._get_file("a") as f:
            index = self._pending_count if self._handle is not None else self._next_index(f)

            if validator is not None:
                item = validator(item)

            entry = self._write_entry(f=f, index=index, item=item, meta=meta)

            if self._handle is not None:
                self._pending_count = index + 1  # Written to disk on `close()`
                # An HDF5 file whose handle is killed unflushed cannot be opened at all, which
                # would lose every entry written so far, so each entry is flushed as it lands
                f.flush()
            else:
                f.attrs["count"] = index + 1

        logger.debug(f"{self.__class__.__name__}: appended entry {entry.idx}")
        return entry

    @reraise_storage_error
    def entries(self) -> list[EntryMeta]:
        if self._handle is None and self._is_blank_file():
            return []

        metas = []
        with self._get_file("r") as f:
            for name in sorted(f.keys()):
                entry_meta = self._entry_meta(group=f[name], name=name)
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
        if self._handle is None and self._is_blank_file():
            if indices:
                raise IndexError(f"Entry index {indices[0]} is out of range")
            return

        with self._get_file("r") as f:
            if indices is not None:
                names = []
                for index in indices:
                    name = _get_group_name(index)
                    if index < 0 or name not in f or "_index" not in f[name].attrs:
                        raise IndexError(f"Entry index {index} is out of range")
                    names.append(name)
            else:
                names = []
                for name in sorted(f.keys()):
                    entry_meta = self._entry_meta(group=f[name], name=name)
                    if entry_meta is None:
                        continue
                    if predicate is None or predicate(entry_meta):
                        names.append(name)

            for name in names:
                logger.debug(f"{self.__class__.__name__}: loading entry {name}")
                loaded = typ.load(self._read_entry(typing.cast(h5py.Group, f[name])))
                yield validator(loaded) if validator is not None else loaded

    def flush(self) -> None:
        with self._released_handle(), h5py.File(str(self.filepath), mode="w"):
            pass

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"filepath={self.filepath!r}, "
            f"compression={self.compression!r}, "
            f"compression_opts={self.compression_opts})"
        )
