"""HDF5 storage backend"""

import logging
import shutil
import sys
import time as clock
import typing
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from os import PathLike
from pathlib import Path

import h5py  # type: ignore[import-untyped]
import numpy as np
import orjson

from bores.errors import StorageError, UnsafeDataError, ValidationError
from bores.filesystem.files import OPEN_FILE_DELAYS, exists_now
from bores.serde.base import SerializableT
from bores.serde.limits import EntryBudget, check_array_size
from bores.serde.stores.base import (
    DEFAULT_WRITER_WAIT,
    DataStore,
    DataValidator,
    EntryMeta,
    _get_group_name,
    _get_index_from_group_name,
    get_partial_path,
    replace_file,
    reraise_storage_error,
    validate_path,
)
from bores.serde.stores.utils import (
    DEFAULT_CHUNK_BYTES,
    DOCUMENT_NAME,
    LAYOUT_VERSION,
    NATIVE_ARRAY_MIN_SIZE,
    SEQUENCE_LAYOUT,
    build_document,
    check_layout,
    denormalize_from_storage,
    find_in_document,
    follow_path,
    from_storable,
    get_chunk_shape,
    load_document,
    normalize_loaded_value,
    select_from_array,
)
from bores.serde.utils import AnyArray, native_ndarrays
from bores.types import Boolean, Integer, Number

__all__ = [
    "DEFAULT_HDF5_COMPRESSION",
    "DEFAULT_HDF5_COMPRESSION_LEVEL",
    "DEFAULT_HDF5_FLUSH_INTERVAL",
    "DEFAULT_HDF5_SHUFFLE",
    "HDF5Store",
]

logger = logging.getLogger(__name__)


HDF5Compression = typing.Literal["gzip", "lzf", "szip"]
"""Compression filters HDF5 has without a plugin."""

DEFAULT_HDF5_COMPRESSION: HDF5Compression | None = "gzip"
"""
Compression filter of `HDF5Store`. Every HDF5 tool reads `gzip`, and on the fields of a run it is as
fast as `lzf` with files 5 to 15% smaller.
"""

DEFAULT_HDF5_COMPRESSION_LEVEL: Integer = 1
"""
Level of the `gzip` filter. On the fields of a run, level 6 takes 1.5 to 2 times as long to write as
level 1 for files that are 3 to 5% smaller, because the last digits of a field do not compress.
"""

DEFAULT_HDF5_SHUFFLE: Boolean = True
"""
Whether to group the bytes of the numbers by significance before compressing. It takes no longer and
makes files 10 to 20% smaller.
"""

DEFAULT_HDF5_FLUSH_INTERVAL: Integer = 1
"""Entries appended to an open `HDF5Store` between flushes. One flushes each entry."""

DEFAULT_HDF5_MINIMUM_FREE_SPACE: Integer = 64 * 1024 * 1024
"""
Bytes that must stay free on the disk after an entry is written, as a margin for HDF5's own
bookkeeping and for other programs. HDF5 crashes the whole process when the disk fills in the
middle of a write, so `HDF5Store` refuses a write that would come closer than this. 64 MiB is
a few entries of a Norne-size state. `0` checks only that the entry itself fits.
"""

_SEQUENCE_ATTR = "_sequence"
"""Layout 2: marks a group as a sequence of mappings (its children are named `0`, `1`, ...)."""

_JSON_KEYS_ATTR = "_json_keys"
"""Layout 2: lists the attributes of a group that hold JSON text."""

_LIST_ATTR = "_list"
"""Layout 2: marks an array that was a Python list, so it comes back as one."""

_ENTRY_ATTRS = ("_meta", "_index", "_group_name", "_layout")
"""Attributes the store adds to every entry group. They never reach the deserialiser."""

_COMPRESSION_MIN_BYTES = 1024
"""Smaller datasets stay contiguous and uncompressed; filters would only add overhead."""


def _has_member(group: h5py.Group, name: str) -> Boolean:
    """
    Whether a group has a link of this name, without following it: `name in group` opens an
    external link, which reads the file it names.

    :param group: The group to look in.
    :param name: The name of one member.
    """
    return group.get(name, getlink=True) is not None


def _get_member(group: h5py.Group, name: str) -> h5py.Group | h5py.Dataset:
    """
    Opens a member of a group, only if it is stored in this file.

    HDF5 lets a group member be a link to another file (external or soft link), and a dataset take
    its bytes from any file (external storage) or from other HDF5 files (virtual dataset). BORES
    writes none of them, so a file that has one is not read.

    :param group: The group that holds the member.
    :param name: The name of the member, or a path of names separated by `/`.
    :returns: The group or dataset.
    :raises UnsafeDataError: If a part of the name is empty, `.` or `..`, or the member is not an
        ordinary link or is a dataset that reads other files.
    :raises KeyError: If there is no such member.
    """
    member: h5py.Group | h5py.Dataset = group
    for part in name.split("/"):
        if part in ("", ".", "..") or not isinstance(member, h5py.Group):
            raise UnsafeDataError(f"{name!r} is not a name of a member of the file.")
        link = member.get(part, getlink=True)
        if link is None:
            raise KeyError(name)
        if not isinstance(link, h5py.HardLink):
            raise UnsafeDataError(
                f"{part!r} of {group.name!r} is a {type(link).__name__}, a reference to "
                "somewhere else, which BORES does not follow."
            )
        member = member[part]
    if isinstance(member, h5py.Dataset) and (member.external or member.is_virtual):
        raise UnsafeDataError(
            f"Dataset {member.name!r} takes its data from other files, which BORES does not read."
        )
    return member


def _read_dataset(
    group: h5py.Group,
    name: str,
    *,
    selection: typing.Any = (),
    budget: EntryBudget | None = None,
) -> AnyArray:
    """
    Reads a dataset of a group, or part of it, straight into a new array.

    :param group: The group that holds the dataset.
    :param name: Name of the dataset, relative to the group.
    :param selection: The cells to read. All of them by default.
    :param budget: The bytes the entry has declared so far, which this dataset is added to.
    :returns: The selected cells.
    :raises UnsafeDataError: If the dataset is a reference to another file, or declares more than
        the limits allow.
    """
    dataset = typing.cast(h5py.Dataset, _get_member(group, name))
    size = check_array_size(shape=dataset.shape, itemsize=dataset.dtype.itemsize, name=name)
    if budget is not None:
        budget.spend(size, name=name)
    return np.asarray(dataset[selection])


_SEQUENCE_GAP_SLACK = 16
"""Positions a sequence of an old entry may skip beyond twice its items before it is refused."""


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
        if max_idx >= _SEQUENCE_GAP_SLACK + 2 * len(value):
            raise UnsafeDataError(
                f"A group holds {len(value)} items but names the position {max_idx}, which would "
                f"fill the sequence with {max_idx + 1 - len(value):,} empty items."
            )
        result = []
        for i in range(max_idx + 1):
            key = str(i)
            if key in value:
                result.append(value[key])
            else:
                result.append(None)
        return result
    return value


def is_open_refusal(exc: OSError, *, platform: str) -> Boolean:
    """
    Whether h5py could not open a file because another program has it, which is worth trying again:
    another writer holds its lock ("unable to lock file"), or, on Windows, another program has it
    open at the moment it is replaced (`errno = 13`, "Permission denied").

    :param exc: What `h5py.File` raised.
    :param platform: `sys.platform` of the machine.
    """
    message = str(exc)
    if "unable to lock" in message:
        return True
    return platform == "win32" and ("errno = 13" in message or "Permission denied" in message)


class HDF5Store(DataStore[SerializableT, h5py.File]):
    """
    HDF5-based storage.

    Industry standard, good compression, wide tool support.
    May be faster than Zarr for non-parallel workloads.

    Layout:
    ```mermaid
    <file.h5>
        /entry_0000000000      <- one group per item
            _document          <- everything but the large arrays, as JSON text in one dataset
            <field>            <- dataset for each large dense array, chunked and compressed
            <nested>/<field>   <- the same for an array inside a nested object
            attrs: _meta, _layout, _index
        /entry_0000000001
        ...
        (file attrs: count)
    ```

    An entry only exists once its `_index` attribute is written, which is the last thing
    `append` does. A crash halfway through an entry therefore leaves a group that is ignored
    when reading and rewritten by the next `append`, instead of a corrupt entry.

    **Network drives.** HDF5 locks the file it has open. If a drive has no locks, opening can fail
    with "unable to lock file". Write to a local disk and copy the file, or use Zarr. Setting
    `HDF5_USE_FILE_LOCKING=FALSE` turns the check off and does not make shared writing safe.

    **Arrays**

    Dense arrays with at least `native_array_min_size` cells are written as native HDF5
    datasets: no base64 text, no extra copy, chunked, compressed and readable by any HDF5
    tool. Arrays that are uniform, layered or sparse keep their compact encoding in the document,
    and small arrays go there too, because both are smaller than a dataset would be. `load_array`
    reads one array, or part of it, without the rest of the entry.

    Files written with the older layouts, which had a group or an attribute for every value, can
    still be read and appended to.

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
        compression: HDF5Compression | Mapping[str, typing.Any] | None = DEFAULT_HDF5_COMPRESSION,
        compression_opts: Integer = DEFAULT_HDF5_COMPRESSION_LEVEL,
        chunks: tuple[int, ...] | None = None,
        *,
        shuffle: Boolean = DEFAULT_HDF5_SHUFFLE,
        chunk_bytes: Integer = DEFAULT_CHUNK_BYTES,
        native_arrays: Boolean = True,
        native_array_min_size: Integer = NATIVE_ARRAY_MIN_SIZE,
        flush_interval: Integer = DEFAULT_HDF5_FLUSH_INTERVAL,
        minimum_free_space: Integer = DEFAULT_HDF5_MINIMUM_FREE_SPACE,
        writer_wait: Number = DEFAULT_WRITER_WAIT,
    ):
        """
        Initializes the store. No file is created until something is written.

        `"gzip"`, `"lzf"` and `"szip"` are lossless.

        :param filepath: Path to the HDF5 file
        :param compression: Compression filter: `"gzip"`, `"lzf"`, `"szip"`, or `None` for none. A
            filter of the `hdf5plugin` package is taken too, such as `hdf5plugin.Blosc(cname="zstd",
            clevel=1)`, which writes about 2.5 times as fast as `gzip` with files of the same size.
            Whoever reads such a file has to install and import `hdf5plugin` as well.
        :param compression_opts: Compression level (1-9). Only used for gzip.
        :param chunks: Custom chunk shape for datasets. Only used for datasets of the same
            rank; every other dataset gets a chunk shape that keeps within `chunk_bytes`.
        :param shuffle: Apply the HDF5 shuffle filter before compressing. A plugin filter has a
            shuffle of its own, so this does not apply to it.
        :param chunk_bytes: Largest chunk, in bytes before compression.
        :param native_arrays: Write large dense arrays as HDF5 datasets. If `False` every array
            is written as base64 text in the entry's document.
        :param native_array_min_size: Smallest number of cells for an array to become a dataset.
        :param flush_interval: Entries appended to the open store between flushes. A process that
            is killed can lose the whole file, not only the entries since the last flush, if it
            dies while HDF5 has written part of its changes, so raise this only for data that
            can be made again.
        :param minimum_free_space: Bytes that must stay free on the disk after an entry is
            written. A write that would leave less raises `StorageError`, because HDF5 crashes
            the whole process when the disk fills up. The check compares the uncompressed size
            of the entry with the free space of the directory, so it cannot see a disk quota,
            a file size limit (`ulimit -f`) or a network disk that fills later. `0` only checks
            that the entry fits.
        :param writer_wait: Seconds a single `append` or `dump` waits for another writer to
            finish. A store has one writer at a time: opening it for writing gets its claim or
            fails at once, and readers (`mode="r"`) never need it.
        :raises StorageError: If filepath is invalid or has wrong extension
        :raises ValidationError: If `chunk_bytes` or `flush_interval` is less than one, or
            `minimum_free_space` is negative.
        """
        if minimum_free_space < 0:
            raise ValidationError(
                f"`minimum_free_space` cannot be negative; got {minimum_free_space}."
            )
        if chunk_bytes < 1 or flush_interval < 1:
            raise ValidationError(
                "`chunk_bytes` and `flush_interval` must be at least 1; got "
                f"{chunk_bytes} and {flush_interval}."
            )
        super().__init__(writer_wait=writer_wait)
        self.filepath = validate_path(filepath, expected_extension=".h5")
        self.compression = compression
        self.compression_opts = compression_opts
        self.chunks = chunks
        self.shuffle = shuffle
        self.chunk_bytes = chunk_bytes
        self.flush_interval = flush_interval
        self.minimum_free_space = minimum_free_space
        self.native_arrays = native_arrays
        self.native_array_min_size = native_array_min_size
        # Index the next appended entry gets. Seeded when a handle is opened and kept in memory
        # so appends do not have to look at the file.
        self._pending_count: int = 0
        self._unflushed_count: int = 0

    def _get_claim_path(self) -> Path | None:
        return self.filepath

    def _is_read_only(self) -> bool:
        return self._handle is not None and self._handle.mode == "r"

    def _is_blank_file(self) -> bool:
        """True if the file is missing or empty (older versions created an empty file)."""
        return not exists_now(self.filepath) or self.filepath.stat().st_size == 0

    @staticmethod
    def _next_index(file: h5py.File) -> int:
        """
        Returns the index the next entry should get.

        The `count` attribute is only a hint, because it is written when the file is closed
        and a crash leaves it behind. Existing entries beyond it are skipped, and a last entry
        that was never committed (no `_index` attribute) is reused so it gets rewritten.
        """
        index = int(file.attrs.get("count", 0))
        while _has_member(file, _get_group_name(index)):
            index += 1
        if index > 0 and "_index" not in _get_member(file, _get_group_name(index - 1)).attrs:
            index -= 1
        return index

    def _open_file(self, mode: str, **kwargs: typing.Any) -> h5py.File:
        """Opens the file, creating its directory first if the mode can create the file."""
        if mode not in ("r", "r+"):
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
        for delay in (*OPEN_FILE_DELAYS, None):
            try:
                return h5py.File(str(self.filepath), mode=mode, **kwargs)
            except OSError as exc:
                if not is_open_refusal(exc, platform=sys.platform):
                    raise
                if delay is None:
                    if "unable to lock" not in str(exc):
                        raise
                    raise StorageError(
                        f"{self.filepath} is open for writing by another program, and HDF5 does "
                        "not let a second program read a file that is being written. Read it "
                        "after the writer has closed it, or keep the states of a run that is "
                        "read while it goes on in a Zarr store, which allows that."
                    ) from exc
                # A writer that is not open appends in short bursts, so a try again may get in
                clock.sleep(delay)
        raise AssertionError("unreachable")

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

        claim = None if mode == "r" else self._take_claim(timeout=0)
        try:
            handle = self._open_file(mode, **kwargs)
        except Exception as exc:
            if claim is not None:
                claim.release()
            raise StorageError(f"Failed to open {self.__class__.__name__}: {exc}") from exc

        try:
            self._pending_count = 0 if mode == "r" else self._next_index(handle)
        except Exception as exc:
            handle.close()
            if claim is not None:
                claim.release()
            raise StorageError(f"Failed to open {self.__class__.__name__}: {exc}") from exc
        self._handle = handle
        self._claim = claim
        self._unflushed_count = 0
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
            self._release_claim()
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
            f = self._open_file(mode)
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

    def _get_chunks(self, data: AnyArray) -> tuple[int, ...]:
        """The configured chunk shape if it fits this rank, otherwise one within `chunk_bytes`."""
        if self.chunks and len(self.chunks) == data.ndim:
            return tuple(
                max(1, min(chunk, size))
                for chunk, size in zip(self.chunks, data.shape, strict=True)
            )
        return get_chunk_shape(
            data.shape, item_size=data.dtype.itemsize, chunk_bytes=self.chunk_bytes
        )

    def _create_dataset(self, group: h5py.Group, name: str, data: AnyArray) -> None:
        # Without a filter the dataset is stored contiguously, which is smaller and faster to
        # write and read, unless chunks were asked for
        is_small = data.nbytes < _COMPRESSION_MIN_BYTES or data.ndim == 0
        if is_small or (self.compression is None and not self.chunks):
            group.create_dataset(name=name, data=data)
            return

        filters: dict[str, typing.Any] = {}
        if self.compression is not None:
            filters["compression"] = self.compression
            is_builtin = isinstance(self.compression, str)
            filters["shuffle"] = is_builtin and self.shuffle and data.dtype.itemsize > 1
            if self.compression == "gzip":
                # `lzf` takes no options and `szip` takes a tuple, so only gzip gets the level
                filters["compression_opts"] = self.compression_opts
        group.create_dataset(name=name, data=data, chunks=self._get_chunks(data), **filters)

    def _dump_item(self, item: SerializableT) -> Mapping[str, typing.Any]:
        if not self.native_arrays:
            return item.dump()
        with native_ndarrays(min_size=self.native_array_min_size):
            return item.dump()

    def _check_free_space(self, size: Integer) -> None:
        """
        Refuses a write that would leave less than `minimum_free_space` on the disk.

        :param size: Bytes about to be written, before compression.
        :raises StorageError: If the disk has too little room.
        """
        free = shutil.disk_usage(self.filepath.parent).free
        if free - size < self.minimum_free_space:
            raise StorageError(
                f"Not enough free space to write {size:,} bytes to {self.filepath}: "
                f"{free:,} bytes are free and {self.minimum_free_space:,} must stay free"
            )

    def _write_entry(
        self,
        f: h5py.File,
        index: int,
        item: SerializableT,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        group_name = _get_group_name(index)
        if _has_member(f, group_name):
            del f[group_name]  # Left over from a crashed write; never merge with new data
        document, arrays = build_document(
            self._dump_item(item),
            separator="/",
            native_array_min_size=self.native_array_min_size if self.native_arrays else None,
        )
        self._check_free_space(sum(array.nbytes for array in arrays.values()) + document.nbytes)
        item_group = f.create_group(group_name)
        for name, array in arrays.items():
            self._create_dataset(group=item_group, name=name, data=array)
        self._create_dataset(group=item_group, name=DOCUMENT_NAME, data=document)
        entry_meta = meta(item) if meta is not None else {}
        item_group.attrs["_meta"] = orjson.dumps(entry_meta)
        item_group.attrs["_layout"] = LAYOUT_VERSION
        # Written last: this is what makes the entry exist for readers
        item_group.attrs["_index"] = index
        return EntryMeta(idx=index, group_name=group_name, meta=entry_meta)

    def _read_group(self, group: h5py.Group, layout: int, *, is_entry: bool = False) -> typing.Any:
        """Reads a group of an entry written with layout 1 or 2, one object for each value."""
        data: dict[str, typing.Any] = {}
        for key in group:
            item = _get_member(group, key)
            if isinstance(item, h5py.Dataset):
                check_array_size(shape=item.shape, itemsize=item.dtype.itemsize, name=key)
                # h5py reads strings as bytes, which only decode as ASCII downstream
                values = (
                    item.asstr()[()]
                    if h5py.check_string_dtype(item.dtype) is not None
                    else item[()]
                )
                value = normalize_loaded_value(values)
                if isinstance(value, np.ndarray) and item.attrs.get(_LIST_ATTR, False):
                    value = value.tolist()
                data[key] = value  # type: ignore[arg-type]
            elif isinstance(item, h5py.Group):
                data[key] = self._read_group(group=item, layout=layout)  # type: ignore[arg-type]

        is_sequence = layout >= SEQUENCE_LAYOUT and bool(group.attrs.get(_SEQUENCE_ATTR, False))
        json_keys = frozenset(orjson.loads(group.attrs.get(_JSON_KEYS_ATTR, "[]")))
        for attr_name in group.attrs:
            if attr_name in (_SEQUENCE_ATTR, _JSON_KEYS_ATTR):
                continue
            if attr_name in json_keys:
                data[attr_name] = denormalize_from_storage(
                    from_storable(orjson.loads(group.attrs[attr_name]))  # type: ignore[arg-type]
                )
                continue
            data[attr_name] = denormalize_from_storage(group.attrs[attr_name])

        if is_sequence:
            return [data[str(position)] for position in range(len(data))]
        if layout < SEQUENCE_LAYOUT and not is_entry:
            return _normalize_loaded_mapping_sequence(data)
        return data

    def _read_entry(self, group: h5py.Group) -> dict[str, typing.Any]:
        layout = check_layout(int(group.attrs.get("_layout", 1)))
        if layout > SEQUENCE_LAYOUT:
            budget = EntryBudget()
            return load_document(
                _read_dataset(group, DOCUMENT_NAME, budget=budget),
                read_array=lambda name: _read_dataset(group, name, budget=budget),
            )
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
        """
        Persists *data*, replacing what the store holds.

        The entries are written to a new file next to the store, which takes the place of the
        old one in one step when all of them are written. If `data` or the validator raises, or
        the disk fills, the old file is untouched, so `store.dump(store.load(...))` is safe too.
        An open handle is closed for the call and opened again after it. It needs room for the
        old and the new file at once.

        :param data: Iterable of `Serializable` instances.
        :param validator: Optional per-item validator/transformer.
        :param meta: Optional callable returning a metadata dict for each item.
        :raises StorageError: If the store is open in read mode, or an entry cannot be written.
        """
        self._check_writable()
        with self._released_handle(), self._writing():
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            temporary = get_partial_path(self.filepath)
            try:
                with h5py.File(str(temporary), mode="w") as f:
                    count = 0
                    for index, item in enumerate(data):
                        if validator is not None:
                            item = validator(item)
                        self._write_entry(f=f, index=index, item=item, meta=meta)
                        logger.debug(f"{self.__class__.__name__}: wrote entry {index}")
                        count += 1
                    f.attrs["count"] = count
                replace_file(source=temporary, destination=self.filepath)
            except BaseException:
                with suppress(OSError):
                    temporary.unlink()
                raise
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
        self._check_writable()
        with self._writing():
            with self._get_file("a") as f:
                index = self._pending_count if self._handle is not None else self._next_index(f)

                if validator is not None:
                    item = validator(item)

                entry = self._write_entry(f=f, index=index, item=item, meta=meta)

                if self._handle is not None:
                    self._pending_count = index + 1  # Written to disk on `close()`
                    # An HDF5 file whose handle is killed unflushed cannot be opened at all, which
                    # would lose every entry written so far, so each entry is flushed as it lands
                    self._unflushed_count += 1
                    if self._unflushed_count >= self.flush_interval:
                        f.flush()
                        self._unflushed_count = 0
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
                entry_meta = self._entry_meta(group=_get_member(f, name), name=name)  # type: ignore[arg-type]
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

        # The file is open while the names are listed and while one entry is read, never while
        # the caller holds an item, so a loop that stops early does not keep it locked
        with self._get_file("r") as f:
            if indices is not None:
                names = []
                for index in indices:
                    name = _get_group_name(index)
                    if (
                        index < 0
                        or not _has_member(f, name)
                        or "_index" not in _get_member(f, name).attrs
                    ):
                        raise IndexError(f"Entry index {index} is out of range")
                    names.append(name)
            else:
                names = []
                for name in sorted(f.keys()):
                    entry_meta = self._entry_meta(group=_get_member(f, name), name=name)  # type: ignore[arg-type]
                    if entry_meta is None:
                        continue
                    if predicate is None or predicate(entry_meta):
                        names.append(name)

        for name in names:
            logger.debug(f"{self.__class__.__name__}: loading entry {name}")
            with self._get_file("r") as f:
                loaded = typ.load(self._read_entry(typing.cast(h5py.Group, _get_member(f, name))))
            yield validator(loaded) if validator is not None else loaded

    def _get_committed_names(self) -> list[str]:
        """
        Names of the finished entries, in order.

        Only the last entries can be unfinished, because the next `append` rewrites them, so the
        others are not looked at.
        """
        if self._handle is None and self._is_blank_file():
            return []
        with self._get_file("r") as f:
            names = sorted(name for name in f if _get_index_from_group_name(name) is not None)  # type: ignore[arg-type]
            while names and "_index" not in _get_member(f, names[-1]).attrs:
                names.pop()
        return names

    @reraise_storage_error
    def count(self) -> int:
        return len(self._get_committed_names())

    @reraise_storage_error
    def max_index(self) -> int | None:
        names = self._get_committed_names()
        return _get_index_from_group_name(names[-1]) if names else None

    @reraise_storage_error
    def load_array(
        self,
        path: typing.Sequence[str | Integer],
        *,
        index: Integer,
        selection: typing.Any = (),
    ) -> AnyArray:
        """
        Reads one array of an entry, or part of it, without reading the rest of the entry.

        Only the chunks that hold the selected cells are read from the disk.

        :param path: The fields, keys and positions that lead to the array, such as
            `("reservoir", "pressure")`.
        :param index: Index of the entry.
        :param selection: The cells to read, as slices or integers. The whole array by default.
        :returns: The selected cells.
        :raises IndexError: If there is no such entry.
        :raises StorageError: If the entry has no array at `path`.
        """
        name = _get_group_name(int(index))
        if self._handle is None and self._is_blank_file():
            raise IndexError(f"Entry index {index} is out of range")
        with self._get_file("r") as f:
            if index < 0 or not _has_member(f, name) or "_index" not in _get_member(f, name).attrs:
                raise IndexError(f"Entry index {index} is out of range")
            group = typing.cast(h5py.Group, _get_member(f, name))
            if check_layout(int(group.attrs.get("_layout", 1))) <= SEQUENCE_LAYOUT:
                value = follow_path(self._read_entry(group), path=path)
            else:
                dataset, value = find_in_document(_read_dataset(group, DOCUMENT_NAME), path=path)
                if dataset is not None:
                    return _read_dataset(group, dataset, selection=selection)
            return select_from_array(value, path=path, selection=selection)

    def flush(self) -> None:
        self._check_writable()
        self.dump([])

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"filepath={self.filepath!r}, "
            f"compression={self.compression!r}, "
            f"compression_opts={self.compression_opts})"
        )
