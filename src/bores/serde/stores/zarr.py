"""Zarr storage backend"""

import glob
import logging
import os
import re
import shutil
import sys
import threading
import time as clock
import typing
import uuid
import zlib
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import numpy.typing as npt
import orjson
import zarr  # type: ignore[import-untyped]
import zarr.errors  # type: ignore[import-untyped]
import zarr.storage  # type: ignore[import-untyped]
from numcodecs import Blosc, blosc  # type: ignore[attr-defined]
from numcodecs.abc import Codec
from zarr.storage import StoreLike  # type: ignore[import-untyped]

from bores.errors import StorageError, UnsafeDataError, ValidationError
from bores.files.mounts import is_on_smb
from bores.files.names import to_path
from bores.files.operations import (
    OPEN_FILE_DELAYS,
    refresh_directory,
    retry_while_open,
    sync_directory,
)
from bores.serde.base import SerializableT
from bores.serde.limits import EntryBudget
from bores.serde.stores._zarr_metadata import (
    FORBIDDEN_CODECS,
    SAFE_CODECS,
    CheckedStore,
)
from bores.serde.stores.base import (
    DEFAULT_WRITER_WAIT,
    DataStore,
    DataValidator,
    EntryMeta,
    _get_group_name,
    _get_index_from_group_name,
    get_partial_path,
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
from bores.types import Boolean, Integer, Number, PathOrStr

__all__ = [
    "DEFAULT_ZARR_COMPRESSION_LEVEL",
    "DEFAULT_ZARR_COMPRESSION_THREADS",
    "DEFAULT_ZARR_COMPRESSOR",
    "DEFAULT_ZARR_SHUFFLE",
    "ZarrStore",
]

logger = logging.getLogger(__name__)

_MISSING_GROUP_ERRORS: tuple[type[Exception], ...] = tuple(
    getattr(zarr.errors, name)
    for name in ("GroupNotFoundError", "PathNotFoundError")
    if hasattr(zarr.errors, name)
)
"""Errors zarr raises when the store holds no group yet."""

_MISSING_ERRORS: tuple[type[Exception], ...] = (*_MISSING_GROUP_ERRORS, FileNotFoundError)
"""The same, and the error of a store directory that a `dump` has moved away at that moment."""

_ARCHIVE_SUFFIXES = (".zip", ".n5")
"""Paths that Zarr opens as one file, not as a directory of files. These are fixed facts of Zarr's
path handling, not settings: `dump` cannot build a second copy next to them and swap it in."""

_GENERATION_ATTRIBUTE = "_generation"
"""The root attribute that a `dump` sets to a new random value, so a reader can tell that the store
it began to read was replaced."""

_GONE = "<gone>"
"""What `_read_generation` gives for a store that is missing at that moment, as a dump has moved the
old one away and not yet put the new one in its place."""

_GROUP_FILE = ".zgroup"
"""The file that makes a Zarr 2 directory a group. A format fact of Zarr."""

_ROOT_FILES = frozenset({_GROUP_FILE, ".zattrs", ".zmetadata"})
"""Files that Zarr writes in the root of a store, besides the entry directories."""


def _is_written_by_zarr_store(name: str) -> Boolean:
    """True if `name`, found in a store directory, is something this store writes there."""
    return name in _ROOT_FILES or _get_index_from_group_name(name) is not None


_PAYLOAD_GROUP = "payload"
"""Group inside an entry that holds the item's datasets and scalar attributes (layout 2)."""

_COMPRESSION_MIN_BYTES = 1024
"""Smaller arrays are stored uncompressed; a codec would only add overhead."""

ZarrCompressor = typing.Literal["zstd", "lz4", "lz4hc", "blosclz", "zlib"]
"""Compression algorithms that Blosc offers."""

ZarrShuffle = typing.Literal["bit", "byte", "none"]
"""How Blosc regroups the numbers of an array before it compresses them."""

DEFAULT_ZARR_MINIMUM_FREE_SPACE: Integer = 64 * 1024 * 1024
"""
Bytes that must stay free on the disk after an entry is written, as a margin for the file system
and for other programs. `ZarrStore` refuses a write that would come closer than this, as
`HDF5Store` does.
"""

DEFAULT_ZARR_COMPRESSOR: ZarrCompressor = "zstd"
"""
Compression algorithm of `ZarrStore`. On the 17 fields of a Norne-size state (15.4 MB) `zstd` takes
77 ms for files of 34% of the data and `lz4` 27 ms for 40%. Pick `lz4` where the time matters more.
"""

DEFAULT_ZARR_COMPRESSION_LEVEL: Integer = 1
"""Level of the algorithm. With `zstd`, level 3 takes twice as long as 1 for files 2% smaller."""

DEFAULT_ZARR_SHUFFLE: ZarrShuffle = "byte"
"""
Regroup by byte. On the fields of a run the files are a fifth to a third smaller than with `"bit"`,
and reading them is faster.
"""

DEFAULT_ZARR_COMPRESSION_THREADS: Integer = 1
"""
Threads that compress one array. More would take cores from the solver, or from the other workers of
an ensemble. Four make writing about 1.7 times as fast.
"""

_BLOSC_SHUFFLES: dict[ZarrShuffle, int] = {
    "bit": Blosc.BITSHUFFLE,
    "byte": Blosc.SHUFFLE,
    "none": Blosc.NOSHUFFLE,
}

# Sentinel for None values to avoid object dtype issues
_NONE_SENTINEL = "__NONE_SENTINEL__"

# Layout 2 had no document. Every value was an attribute or an array of one flat `payload` group,
# named by the keys that lead to it. The keys are joined by an arrow, and percent-encoded where they
# hold the arrow or `%`. The `_vtypes` attribute says how to read the values that need it.


_SEP = "\u2192"  # -> U+2192  RIGHTWARDS ARROW - path segment separator
_ESC = "%"  # percent  - escape character

_SEP_ENCODED = "%E2%86%92"
_ESC_ENCODED = "%25"


def _decode_segment(s: str) -> str:
    """Undoes the percent-encoding of one key."""
    return s.replace(_SEP_ENCODED, _SEP).replace(_ESC_ENCODED, _ESC)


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


def _unflatten(
    arrays: dict[str, npt.NDArray],
    scalars: dict[str, typing.Any],
    vtypes: dict[str, str],
) -> dict[str, typing.Any]:
    """
    Reconstructs a nested dict from the three flat dicts of a layout 1 or 2 entry.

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


_CHUNK_NAME = re.compile(r"\d+([./]\d+)*")
"""
What the name of a chunk file looks like: its position, such as `0.0.0` in Zarr's own format or
`0/0/0` in the nested directories of an N5 store.
"""


def _count_chunks(array: zarr.Array) -> int:
    """
    Counts the chunks of an array that are in the store, by name.

    Zarr counts every file in the array's directory, so a leftover `*.partial` file or any other
    file would stand for a chunk that is not there.
    """
    names = array.store.listdir(array.path)  # type: ignore[attr-defined]
    return sum(1 for name in names if _CHUNK_NAME.fullmatch(name))


def get_checksum(array: AnyArray) -> int:
    """The CRC-32 of the bytes of an array, as stored in an entry. It takes about 0.4 ms a MB."""
    return zlib.crc32(np.ascontiguousarray(array).data.cast("B"))


def _get_group(root: zarr.Group, name: str) -> zarr.Group | None:
    """
    The group of an entry, or `None` if the directory is there without a group in it: a writer
    killed while it created the entry leaves only a temporary `.zgroup` file behind.
    """
    try:
        return root[name]  # type: ignore[return-value]
    except KeyError:
        return None


def _is_committed(group: zarr.Group | None) -> Boolean:
    """
    True if a group is a finished entry: its `_index` attribute is there.

    Attributes that cannot be read (an empty `.zattrs` after a power cut) make the entry
    unfinished, with a warning, so one damaged entry does not hide the rest of the store.
    """
    if group is None:
        return False
    try:
        return "_index" in group.attrs
    except ValueError as exc:  # json.JSONDecodeError
        logger.warning(f"Entry {group.path!r} has unreadable metadata and is skipped: {exc}")
        return False


def _read_complete_array(
    array: zarr.Array,
    *,
    name: str,
    selection: typing.Any = (),
    budget: EntryBudget | None = None,
) -> AnyArray:
    """
    Reads a Zarr array, refusing one with chunks missing from the store.

    A chunk that is gone (a partial copy, a crash, a deleted file) would otherwise read back as
    the fill value, and the entry would load with silent zeros in it.

    :param array: The array to read.
    :param name: Its name, for the error message.
    :param selection: The cells to read. All of them by default.
    :param budget: The bytes the entry has declared so far, which this array is added to before it
        is read.
    :returns: The array's data.
    :raises StorageError: If any chunk is missing.
    :raises UnsafeDataError: If the entry declares more than `MAXIMUM_ENTRY_BYTES`.
    """
    if budget is not None:
        budget.spend(array.nbytes, name=name)
    initialized = _count_chunks(array)
    if initialized != array.nchunks:
        raise StorageError(
            f"Array '{name}' is missing {array.nchunks - initialized} of "
            f"{array.nchunks} chunks; the store is incomplete or damaged."
        )
    return typing.cast(AnyArray, np.asarray(array[selection]))


def _read_verified_array(
    group: zarr.Group,
    name: str,
    *,
    checksums: typing.Mapping[str, int],
    budget: EntryBudget | None = None,
) -> AnyArray:
    """
    Reads a whole array of an entry and compares it with the checksum written with the entry.

    :param group: The entry.
    :param name: Name of the array in the entry.
    :param checksums: Checksums by array name. An entry written before they existed has none, and
        its arrays are read as they are.
    :param budget: The bytes the entry has declared so far.
    :returns: The array's data.
    :raises StorageError: If a chunk is missing or the data does not match its checksum.
    :raises UnsafeDataError: If the array names a codec the store does not run, or the entry
        declares more than the limits allow.
    """
    try:
        array = _read_complete_array(group[name], name=name, budget=budget)  # type: ignore[arg-type]
    except UnsafeDataError:
        raise
    except StorageError as exc:
        raise StorageError(f"Entry {group.name!r} is damaged: {exc}") from exc
    except Exception as exc:
        # A chunk that cannot be decoded (cut off, zero-filled or overwritten)
        raise StorageError(
            f"Entry {group.name!r} is damaged: array '{name}' cannot be read "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    expected = checksums.get(name)
    if expected is not None and get_checksum(array) != expected:
        raise StorageError(
            f"Entry {group.name!r} is damaged: array '{name}' does not match its checksum, so "
            "the data changed after it was written. The other entries can still be read by index."
        )
    return array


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
                _layout:           <- layout version
                _index:            <- insertion index, written last (commits the entry)
            _document              <- everything but the large arrays, as JSON text in one array
            <path.to.field>        <- zarr array for each large dense numpy array
        entry_0000000001/
        ...
        attrs:
            count: N
    ```

    Arrays inside nested objects are named by the keys that lead to them, joined by dots, so an
    entry has no groups below it and each array costs two files: its description and one chunk
    (more if it is larger than `chunk_bytes`).

    `entries()` and predicate filtering read the attributes only, a few bytes per entry, however
    much data the entry holds.

    An entry only exists once its `_index` attribute is written, which is the last thing
    `append` does. A crash halfway through an entry leaves a group that is ignored when
    reading and rewritten by the next `append`. Zarr writes each file under a temporary name and
    then renames it, so a file is never half there either.

    **Arrays**

    Dense arrays with at least `native_array_min_size` cells are written as chunked, compressed
    zarr arrays. Arrays that are uniform, layered or sparse keep their compact encoding in the
    document, and small arrays go there too, because both are smaller than a zarr array would be.
    `load_array` reads one array, or part of it, without the rest of the entry.

    Stores written with the older layouts can still be read and appended to.

    **Persistent-handle notes**

    `open(mode="a")` stores the root group in
    `self._handle`; `close()` flushes `_pending_count` and releases it.
    `consolidate` defaults to `False`; pass `close(consolidate=True)`
    once a store on a slow or remote file system is complete. On a local disk it saves only about
    2 ms per entry read.
    """

    can_append: bool = True

    def __init__(
        self,
        store: StoreLike | PathOrStr,
        compressor: ZarrCompressor | Codec | None = DEFAULT_ZARR_COMPRESSOR,
        compression_level: Integer = DEFAULT_ZARR_COMPRESSION_LEVEL,
        chunks: tuple[int, ...] | None = None,
        *,
        shuffle: ZarrShuffle = DEFAULT_ZARR_SHUFFLE,
        compression_threads: Integer = DEFAULT_ZARR_COMPRESSION_THREADS,
        chunk_bytes: Integer = DEFAULT_CHUNK_BYTES,
        native_arrays: Boolean = True,
        native_array_min_size: Integer = NATIVE_ARRAY_MIN_SIZE,
        minimum_free_space: Integer = DEFAULT_ZARR_MINIMUM_FREE_SPACE,
        writer_wait: Number = DEFAULT_WRITER_WAIT,
    ) -> None:
        """
        Initialises the store. Nothing is created until something is written.

        :param store: Zarr store (file path, directory, or `Store` object).
        :param compressor: Compression algorithm: `"zstd"`, `"lz4"`, `"lz4hc"`, `"zlib"` or
            `"blosclz"`, all lossless and all run by Blosc, or `None` for no compression. Any
            `numcodecs` codec is taken too, as it is; whether it is lossless is up to you. A store
            may only name the codecs BORES writes and this one, so a store written with another
            codec is read by giving the same `compressor`.
        :param compression_level: Compression level (1-9).
        :param chunks: Optional explicit chunk shape. Only used for arrays of the same rank;
            every other array gets a chunk shape that keeps within `chunk_bytes`.
        :param shuffle: Regroup the numbers before compressing: by `"bit"`, by `"byte"`, or
            `"none"`.
        :param compression_threads: Threads Blosc may use for one array. Only calls from the main
            thread use more than one, so a background writer always compresses with one.
        :param chunk_bytes: Largest chunk, in bytes before compression.
        :param native_arrays: Write large dense arrays as zarr arrays. If `False` every array
            is written as base64 text in the entry's document.
        :param native_array_min_size: Smallest number of cells for an array to become a zarr array.
        :param minimum_free_space: Bytes that must stay free on the disk after an entry is
            written. A store that is not a path is not checked.
        :param writer_wait: Seconds a single `append` or `dump` waits for another writer to
            finish. A store has one writer at a time: opening it for writing gets its claim or
            fails at once, and readers (`mode="r"`) never need it.
            A `Store` object that is not a path has no claim, so it is up to you to write to it
            from one place only.
        :raises StorageError: If the path is invalid or has an incompatible
            extension.
        :raises ValidationError: If `chunk_bytes` or `compression_threads` is less than one,
            `minimum_free_space` is negative, `shuffle` is none of the choices, or `compressor`
            is a codec that runs code.
        """
        if minimum_free_space < 0:
            raise ValidationError(
                f"`minimum_free_space` cannot be negative; got {minimum_free_space}."
            )
        if chunk_bytes < 1 or compression_threads < 1:
            raise ValidationError(
                "`chunk_bytes` and `compression_threads` must be at least 1; got "
                f"{chunk_bytes} and {compression_threads}."
            )
        if shuffle not in _BLOSC_SHUFFLES:
            raise ValidationError(
                f"`shuffle` must be one of {sorted(_BLOSC_SHUFFLES)}; got {shuffle!r}."
            )
        super().__init__(writer_wait=writer_wait)
        self.store = (
            validate_path(to_path(store), is_directory=True)
            if isinstance(store, (str, os.PathLike))
            else store
        )
        self.chunks = chunks
        self.chunk_bytes = chunk_bytes
        self.compression_threads = compression_threads
        self.native_arrays = native_arrays
        self.native_array_min_size = native_array_min_size
        self.minimum_free_space = minimum_free_space
        # Index the next appended entry gets. Seeded when a handle is opened and kept in memory
        # so appends do not have to look at the store.
        self._pending_count: int = 0

        self.compressor: Codec | None = (
            Blosc(cname=compressor, clevel=compression_level, shuffle=_BLOSC_SHUFFLES[shuffle])
            if isinstance(compressor, str)
            else compressor
        )
        codec_id = getattr(self.compressor, "codec_id", None)
        if codec_id in FORBIDDEN_CODECS:
            raise ValidationError(f"`compressor` {codec_id!r} runs code on the data it reads.")
        # Codecs the store may name: those BORES writes, and the one it was given
        self._allowed_codecs: frozenset[str] = (
            SAFE_CODECS | {codec_id} if isinstance(codec_id, str) else SAFE_CODECS
        )

    @contextmanager
    def _codec_threads(self) -> typing.Generator[None, None, None]:
        """
        Limits Blosc to `compression_threads` for the block.

        Blosc has one setting for the whole process and starts with a thread for each core, which
        would take cores from the other workers of an ensemble. Outside the main thread the codec
        always uses one, so the setting is left alone there.
        """
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        previous = blosc.set_nthreads(int(self.compression_threads))
        try:
            yield
        finally:
            blosc.set_nthreads(previous)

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
        if index > 0 and not _is_committed(root[_get_group_name(index - 1)]):  # type: ignore[index,arg-type]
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

        claim = None if mode == "r" else self._take_claim(timeout=0)
        try:
            handle = zarr.open_group(
                store=self._open_zarr_store(target=self.store, mode=mode),
                mode=mode,  # type: ignore[arg-type]
                zarr_version=2,
            )
            self._pending_count = 0 if mode == "r" else self._next_index(handle)
        except Exception as exc:
            if claim is not None:
                claim.release()
            raise StorageError(f"Failed to open {self.__class__.__name__}: {exc}") from exc

        self._handle = handle
        self._claim = claim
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
        finally:
            self._release_claim()

        if consolidate and isinstance(self.store, Path) and self.store.exists():
            try:
                zarr.consolidate_metadata(  # type: ignore[arg-type]
                    self._open_zarr_store(target=self.store, mode="a")
                )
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

    def _create_dataset(self, group: zarr.Group, name: str, data: AnyArray) -> None:
        group.create_dataset(
            name=name,
            data=data,
            shape=data.shape,
            dtype=data.dtype,
            chunks=self._get_chunks(data),
            compressor=self.compressor if data.nbytes >= _COMPRESSION_MIN_BYTES else None,
            # No fill value, so a chunk that was never written cannot pass for zeros
            fill_value=None,
        )

    def _open_zarr_store(self, *, target: typing.Any, mode: str) -> CheckedStore:
        """
        Builds the Zarr store for a path, or wraps the `Store` object given, so that every array
        description is checked before Zarr acts on it.

        The class of a path's store is chosen here and not by Zarr, which would open a string with
        `://` or `::` in it through `fsspec`.

        :param target: A path, or a Zarr store.
        :param mode: The mode the group is opened in.
        :returns: The store, which refuses an array that names a codec the store may not run.
        """
        if isinstance(target, (str, os.PathLike)):
            path = os.fsdecode(target)
            if path.endswith(".zip"):
                inner: typing.Any = zarr.storage.ZipStore(path, mode=mode)
            elif path.endswith(".n5"):
                from zarr.n5 import N5Store  # type: ignore[import-untyped]

                inner = N5Store(path)
            else:
                inner = zarr.storage.DirectoryStore(path)
        elif isinstance(target, CheckedStore):
            return target
        else:
            inner = zarr.storage.normalize_store_arg(target, mode=mode, zarr_version=2)
        return CheckedStore(inner, allowed_codecs=self._allowed_codecs)

    def _open_root(self, mode: str) -> zarr.Group:
        """
        Returns the active root group.

        Reuses the persistent handle when open; otherwise opens a transient
        group for this call only.
        """
        if self._handle is not None:
            return self._handle
        return zarr.open_group(
            store=self._open_zarr_store(target=self.store, mode=mode),
            mode=mode,  # type: ignore[arg-type]
            zarr_version=2,
        )

    def _existing_root(self) -> zarr.Group | None:
        """The root group for reading, or None if nothing has been written to the store yet."""
        try:
            return self._open_root("r")
        except _MISSING_ERRORS:
            if not isinstance(self.store, Path):
                return None

        # On NFS the missing `.zgroup` may only be remembered: ask the server for the store
        # directory and the one that holds it, then look once more
        refresh_directory(self.store)
        refresh_directory(self.store.parent)
        for delay in (*OPEN_FILE_DELAYS, None):
            try:
                return self._open_root("r")
            except _MISSING_ERRORS:
                # A `dump` has moved the old store away and not yet put the new one in its place
                if delay is None:
                    return None
                if not self._has_unfinished_swap():
                    # It may have ended between the failed open and the look: once more
                    try:
                        return self._open_root("r")
                    except _MISSING_ERRORS:
                        return None
                clock.sleep(delay)
        return None

    def _has_unfinished_swap(self) -> Boolean:
        """Whether a `.<name>.<id>.partial` directory of a `dump` is next to the store."""
        path = typing.cast(Path, self.store)
        try:
            return any(path.parent.glob(f".{glob.escape(path.name)}.*.partial"))
        except OSError:
            return False

    def _read_generation(self) -> str | None:
        """
        The generation the store has on the disk now, read afresh since a group that is open keeps
        the attributes it read. `None` for a store that is not a path, one written before there were
        generations, and one that is not there at this moment.
        """
        if not isinstance(self.store, Path):
            return None
        try:
            generation = zarr.open_group(
                store=self._open_zarr_store(target=self.store, mode="r"),
                mode="r",
                zarr_version=2,
            ).attrs.get(_GENERATION_ATTRIBUTE)
        except Exception:
            return _GONE
        return generation if isinstance(generation, str) else None

    def _check_generation(self, generation: str | None, *, cause: Exception | None = None) -> None:
        """
        Raises if a `dump` replaced the store since `generation` was read.

        :raises StorageError: If the store has another generation now. A reader that began before
            the swap finds the new data under the old metadata, which looks like damage and is not.
        """
        if self._handle is not None or not isinstance(self.store, Path):
            return
        now = self._read_generation()
        if now != generation or now == _GONE:
            raise StorageError(
                f"{self.store} was replaced while it was read; read it again."
            ) from cause

    def _dump_item(self, item: SerializableT) -> Mapping[str, typing.Any]:
        if not self.native_arrays:
            return item.dump()
        with native_ndarrays(min_size=self.native_array_min_size):
            dumped = item.dump()
        return dumped

    def _check_free_space(self, size: Integer) -> None:
        """
        Refuses a write that would leave less than `minimum_free_space` on the disk.

        :param size: Bytes about to be written, before compression.
        :raises StorageError: If the disk has too little room.
        """
        if not isinstance(self.store, Path):
            return
        directory = self.store.parent
        free = shutil.disk_usage(directory if directory.exists() else Path.cwd()).free
        if free - size < self.minimum_free_space:
            raise StorageError(
                f"Not enough free space to write {size:,} bytes to {self.store}: "
                f"{free:,} bytes are free and {self.minimum_free_space:,} must stay free"
            )

    def _write_entry(
        self,
        root: zarr.Group,
        index: int,
        item: SerializableT,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        """Writes one `Serializable` into *root* at position *index*."""
        document, arrays = build_document(
            self._dump_item(item),
            separator=".",
            native_array_min_size=self.native_array_min_size if self.native_arrays else None,
        )
        self._check_free_space(sum(array.nbytes for array in arrays.values()) + document.nbytes)
        checksums = {**arrays, DOCUMENT_NAME: document}
        group_name = _get_group_name(index)
        # `overwrite` clears whatever a crashed write left behind under this name
        item_group = root.create_group(group_name, overwrite=True)
        with self._codec_threads():
            for name, array in arrays.items():
                self._create_dataset(group=item_group, name=name, data=array)
            self._create_dataset(group=item_group, name=DOCUMENT_NAME, data=document)

        entry_meta = meta(item) if meta is not None else {}
        item_group.attrs.update({
            "_meta": entry_meta,
            "_layout": LAYOUT_VERSION,
            # Taken from the arrays that were written, so a flipped bit or an empty file after a
            # power cut is found when the entry is read
            "_checksums": {name: get_checksum(array) for name, array in checksums.items()},
            "_index": index,  # Written last: this is what makes the entry exist for readers
        })
        return EntryMeta(idx=index, group_name=group_name, meta=entry_meta)

    def _read_entry(self, item_group: zarr.Group) -> dict[str, typing.Any]:
        """The dumped item an entry holds, without the metadata the store adds."""
        layout = check_layout(int(item_group.attrs.get("_layout", 1)))  # type: ignore[arg-type]
        with self._codec_threads():
            if layout > SEQUENCE_LAYOUT:
                checksums = typing.cast(
                    typing.Mapping[str, int], item_group.attrs.get("_checksums", {})
                )
                budget = EntryBudget()
                return load_document(
                    _read_verified_array(
                        item_group, DOCUMENT_NAME, checksums=checksums, budget=budget
                    ),
                    read_array=lambda name: _read_verified_array(
                        item_group, name, checksums=checksums, budget=budget
                    ),
                )
            return self._read_flat_entry(item_group=item_group, layout=layout)

    @staticmethod
    def _read_flat_entry(item_group: zarr.Group, layout: int) -> dict[str, typing.Any]:
        """Reads an entry written with layout 1 or 2, one attribute or array for each value."""
        if layout >= SEQUENCE_LAYOUT:
            source, internal = item_group[_PAYLOAD_GROUP], _INTERNAL  # type: ignore[index]
        else:
            source, internal = item_group, _LEGACY_INTERNAL

        # Collect flat arrays
        budget = EntryBudget()
        arrays = {
            key: _read_complete_array(source[key], name=key, budget=budget)  # type: ignore[index]
            for key in source.array_keys()  # type: ignore[attr-defined]
        }

        # Collect flat scalars, stripping internal keys
        scalars: dict[str, typing.Any] = {
            k: v for k, v in source.attrs.items() if k not in internal
        }
        vtypes: dict[str, str] = dict(source.attrs.get("_vtypes", {}))
        return _unflatten(arrays, scalars, vtypes)  # type: ignore[arg-type]

    @staticmethod
    def _entry_meta(group: zarr.Group | None, name: str) -> EntryMeta | None:
        """The metadata record of an entry group, or None if `name` is not a committed entry."""
        idx = _get_index_from_group_name(name)
        if idx is None or group is None or not _is_committed(group):
            return None
        return EntryMeta(idx=idx, group_name=name, meta=dict(group.attrs.get("_meta", {})))  # type: ignore[arg-type]

    def _get_claim_path(self) -> Path | None:
        return self.store if isinstance(self.store, Path) else None

    def _is_read_only(self) -> bool:
        return self._handle is not None and bool(self._handle.read_only)

    def _replaces_a_directory(self) -> Boolean:
        """True if the store is a directory that `dump` can build next to itself and swap in."""
        return isinstance(self.store, Path) and self.store.suffix not in _ARCHIVE_SUFFIXES

    def _write_all(
        self,
        *,
        target: typing.Any,
        data: typing.Iterable[SerializableT],
        validator: DataValidator[SerializableT] | None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None,
    ) -> Integer:
        """Writes every item into a new, empty Zarr group at `target` and returns the count."""
        root = zarr.open_group(
            store=self._open_zarr_store(target=target, mode="w"), mode="w", zarr_version=2
        )
        root.attrs[_GENERATION_ATTRIBUTE] = uuid.uuid4().hex
        count = 0

        for index, item in enumerate(data):
            if validator is not None:
                item = validator(item)
            self._write_entry(root=root, index=index, item=item, meta=meta)
            count += 1
        root.attrs["count"] = count
        return count

    def _check_replaceable(self, path: Path) -> None:
        """
        Refuses a path that Zarr did not create and does not own.

        :raises StorageError: If `path` is a file, or a directory that is not empty and holds no
            Zarr group.
        """
        if not path.exists():
            return
        if not path.is_dir():
            raise StorageError(f"{path} is a file, not a Zarr store")
        if not (path / _GROUP_FILE).exists() and any(path.iterdir()):
            raise StorageError(
                f"{path} is a directory with files in it and not a Zarr store, so it is not "
                "replaced; use another path or an empty directory"
            )

    @staticmethod
    def _swap_in(*, new: Path, old: Path) -> None:
        """
        Puts the directory `new` in the place of `old`. What Zarr did not write in `old` moves
        over to `new`, so a file someone put in the store directory is kept.

        There is a moment between the two renames when `old` does not exist. If the second fails,
        the first is undone.
        """
        # An SMB server refuses to rename a directory with an open file, as Windows does
        platform = "win32" if is_on_smb(old) else sys.platform
        if old.is_dir() and not any(old.iterdir()):
            old.rmdir()

        if not old.exists():
            retry_while_open(lambda: os.replace(new, old), platform=platform)
            sync_directory(old.parent)
            return

        retired = get_partial_path(old)
        retry_while_open(lambda: os.replace(old, retired), platform=platform)
        try:
            retry_while_open(lambda: os.replace(new, old), platform=platform)
        except BaseException:
            os.replace(retired, old)
            raise

        for child in retired.iterdir():
            if not _is_written_by_zarr_store(child.name):
                os.replace(child, old / child.name)

        # An open file may keep it: the next `dump` removes what is left
        shutil.rmtree(retired, ignore_errors=True)
        sync_directory(old.parent)

    @staticmethod
    def _remove_leftovers(path: Path) -> None:
        """
        Removes the `.<name>.<id>.partial` directories that earlier dumps left, which are the
        old store of a swap that an open file kept from being removed (on NFS a `.nfsXXXX` file
        held one for good, and on Windows it can be a whole copy of the old store). Only the
        writer makes them, and the caller holds its claim.
        """
        try:
            leftovers = list(path.parent.glob(f".{glob.escape(path.name)}.*.partial"))
        except OSError:
            return
        for leftover in leftovers:
            shutil.rmtree(leftover, ignore_errors=True)

    @reraise_storage_error
    def dump(
        self,
        data: typing.Iterable[SerializableT],
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> None:
        """
        Persists *data*, replacing what the store holds.

        For a path, the entries are written to a new directory next to the store, which takes
        the place of the old one when all of them are written. If `data` or the validator
        raises, or the disk fills, the old store is untouched, so `store.dump(store.load(...))`
        is safe too. Only what Zarr wrote is replaced: other files in a store directory stay,
        and a non-empty directory that is no Zarr store is refused. It needs room for the old and
        the new store at once. For a `Store` object or a `.zip` or `.n5` path there is no second
        place to write to, so the store is emptied first and a failure loses the old entries.
        An open handle is closed for the call and opened again after it.

        :param data: Iterable of `Serializable` instances.
        :param validator: Optional per-item validator/transformer.
        :param meta: Optional callable returning a metadata dict for each item.
        :raises StorageError: If the store is open in read mode, the path is a file or a
            directory that is not a Zarr store, or an entry cannot be written.
        """
        self._check_writable()
        with self._released_handle(), self._writing():
            if not self._replaces_a_directory():
                count = self._write_all(
                    target=self.store, data=data, validator=validator, meta=meta
                )
            else:
                path = typing.cast(Path, self.store)
                self._check_replaceable(path)
                self._remove_leftovers(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = get_partial_path(path)
                try:
                    count = self._write_all(
                        target=temporary, data=data, validator=validator, meta=meta
                    )
                    self._swap_in(new=temporary, old=path)
                except BaseException:
                    shutil.rmtree(temporary, ignore_errors=True)
                    raise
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
        self._check_writable()
        with self._writing():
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
        generation = self._read_generation()

        metas = []
        try:
            for name in sorted(root.group_keys()):  # type: ignore[attr-defined]
                entry_meta = self._entry_meta(group=_get_group(root, name), name=name)
                if entry_meta is not None:
                    metas.append(entry_meta)
        except Exception as error:
            self._check_generation(generation, cause=error)
            raise
        self._check_generation(generation)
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
        generation = self._read_generation()

        names = []
        try:
            if indices is not None:
                for index in indices:
                    name = _get_group_name(index)
                    if index < 0 or not _is_committed(_get_group(root, name)):
                        raise IndexError(f"Entry index {index} is out of range")
                    names.append(name)
            else:
                for name in sorted(root.group_keys()):  # type: ignore[attr-defined]
                    entry_meta = self._entry_meta(group=_get_group(root, name), name=name)
                    if entry_meta is None:
                        continue
                    if predicate is None or predicate(entry_meta):
                        names.append(name)
        except Exception as error:
            self._check_generation(generation, cause=error)
            raise
        # A store that is missing for the instant between the two renames lists no entries
        self._check_generation(generation)

        for name in names:
            try:
                loaded = typ.load(self._read_entry(root[name]))  # type: ignore[arg-type,index]
            except Exception as error:
                self._check_generation(generation, cause=error)
                raise
            # A read that went through is not trusted if the store was swapped meanwhile: its
            # entry may come from the new store and the rest of the loop from the old
            self._check_generation(generation)
            yield validator(loaded) if validator is not None else loaded

    def _get_committed_names(self) -> list[str]:
        """
        Names of the finished entries, in order.

        Only the last entries can be unfinished, because the next `append` rewrites them, so the
        others are not looked at.
        """
        root = self._existing_root()
        if root is None:
            return []
        names = sorted(
            name
            for name in root.store.listdir(root.path)  # type: ignore[attr-defined]
            if _get_index_from_group_name(name) is not None
        )
        while names and not _is_committed(_get_group(root, names[-1])):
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
        root = self._existing_root()
        name = _get_group_name(int(index))
        if root is None or index < 0 or not _is_committed(_get_group(root, name)):
            raise IndexError(f"Entry index {index} is out of range")
        generation = self._read_generation()
        try:
            group = typing.cast(zarr.Group, root[name])
            if check_layout(int(group.attrs.get("_layout", 1))) <= SEQUENCE_LAYOUT:  # type: ignore[arg-type]
                value = follow_path(self._read_entry(group), path=path)
            else:
                document = _read_complete_array(group[DOCUMENT_NAME], name=DOCUMENT_NAME)  # type: ignore[arg-type]
                dataset, value = find_in_document(document, path=path)
                if dataset is not None:
                    with self._codec_threads():
                        array = _read_complete_array(
                            group[dataset],  # type: ignore[arg-type]
                            name=dataset,
                            selection=selection,
                        )
                    self._check_generation(generation)
                    return array
        except StorageError as error:
            if "was replaced while" in str(error):
                raise
            self._check_generation(generation, cause=error)
            raise
        except Exception as error:
            self._check_generation(generation, cause=error)
            raise
        self._check_generation(generation)
        return select_from_array(value, path=path, selection=selection)

    def flush(self) -> None:
        """Clears every entry stored (destructive), with the same care as `dump`."""
        self._check_writable()
        self.dump([])

    def __repr__(self) -> str:
        cname = getattr(self.compressor, "cname", str(self.compressor))
        return f"{self.__class__.__name__}(store={self.store!r}, compressor={cname!r})"
