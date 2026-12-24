import errno
import functools
import inspect
import logging
import os
import shutil
import sys
import typing
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager, suppress
from os import PathLike
from pathlib import Path

from typing_extensions import ParamSpec, Self

from bores.errors import BORESError, FileLockError, StorageError
from bores.filesystem.files import exists_now, retry_while_open, sync_directory, sync_file
from bores.filesystem.locks import FileLock
from bores.filesystem.names import get_path_length_problem, is_reserved_name
from bores.serde.base import Serializable, SerializableT
from bores.serde.utils import close_iterator
from bores.types import Boolean, Number

__all__ = ["DEFAULT_WRITER_WAIT", "DataStore", "StoreSerializable", "get_claim_path"]


logger = logging.getLogger(__name__)

DEFAULT_WRITER_WAIT: Number = 10.0
"""
Seconds a single write (`append`, `dump`) of a store that is not open waits for another writer to
finish its own. A write takes milliseconds to a second, so this only runs out when another process
holds the store open for a whole session, which a second writer cannot share. Opening a store for
writing never waits: it gets the claim or fails.
"""


def get_claim_path(store_path: Path) -> Path:
    """
    The file that holds the writer claim of a store, next to it and hidden. It is never removed:
    if it were, one process could hold the claim on the old file and another on a new one.

    A store reached through a symbolic link takes the claim of the file the link points to, so the
    two names cannot both be written.

    :param store_path: The file or directory of the store.
    :returns: The path of the claim file.
    """
    store_path = Path(os.path.realpath(store_path))
    return store_path.with_name(f".{store_path.name}.writer")


DataValidator = typing.Callable[[SerializableT], SerializableT]
HandleT = typing.TypeVar("HandleT")


class EntryMeta(typing.NamedTuple):
    """
    Lightweight record describing one persisted item.

    Stored alongside each entry so the store can answer index-based and
    predicate-based queries without deserialising any payload data.
    """

    idx: int
    """0-based position in insertion order."""

    group_name: str
    """Internal storage key (opaque to callers)."""

    meta: dict[str, str]
    """JSON serializable metadata dictionary"""


class DataStore(ABC, typing.Generic[SerializableT, HandleT]):
    """
    Abstract base class for all storage backends.

    Every backend maintains a compact metadata index (`list[EntryMeta]`) so
    callers can inspect stored entries and jump directly to specific ones without
    a full scan. Group naming is internal and fixed - callers never supply it.
    All writes overwrite existing content.

    **Persistent handle (open / close / __call__)**

    By default every method (`dump`, `load`, `append`, `entries`) opens
    the underlying file/directory, performs its work, and closes it again. For
    workloads that call `append` in a tight loop (e.g. a background I/O
    thread) this per-call overhead is significant.

    Call `open(**kwargs)` once to obtain a persistent handle that all
    subsequent methods will reuse. Call `close()` when finished. The
    `__call__(**kwargs)` context manager does both automatically:

    ```python
    # Low-level
    store.open(mode="a")
    for state in states:
        store.append(state)
    store.close()

    # Context manager (Preferred)
    with store(mode="a"):
        for state in states:
            store.append(state)
    ```

    When no handle is open (`_handle is None`) every method falls back to
    opening and closing internally, so existing call-sites require no changes.

    **Interface**
    `dump(data)`
        Persist an iterable of `Serializable` items. Always overwrites.

    `load(typ)`
        Load every item. Returns a generator.

    `load(typ, indices=[0, 3, 7])`
        Load only the items at the given positional indices.

    `load(typ, predicate=lambda e: e.idx < 10)`
        Load only items whose `EntryMeta` satisfies *predicate*.

    `entries()`
        Return the full `list[EntryMeta]` without deserialising any payload.
        Uses this for `count()`, `max_index()`, membership checks, etc.
    """

    can_append: bool = False

    def __init__(self, *, writer_wait: Number = DEFAULT_WRITER_WAIT) -> None:
        """
        :param writer_wait: Seconds a single `append` or `dump` of a store that is not open
            waits for another writer to finish. A store has one writer at a time: opening it for
            writing gets its claim or fails at once, and a write without an open store waits
            this long for the claim. Readers never need it.
        """
        self.writer_wait = writer_wait
        self._handle: HandleT | None = None
        """The open handle. `None` means "no persistent handle; open/close per call"."""
        self._claim: FileLock | None = None
        """The writer claim of an open store, `None` when it is closed or open for reading."""

    def _get_claim_path(self) -> Path | None:
        """The file or directory the writer claim sits next to, or `None` if there is no path."""
        return None

    def _take_claim(self, *, timeout: Number) -> FileLock | None:
        """
        Claims the store for writing.

        :param timeout: Seconds to wait for the writer that has it.
        :returns: The claim, or `None` for a store that is not at a path.
        :raises StorageError: If another writer has the store.
        """
        path = self._get_claim_path()
        if path is None:
            return None
        try:
            return FileLock(path=get_claim_path(path)).acquire(wait=timeout)
        except FileLockError as error:
            holder = "another process" if error.holder is None else f"process {error.holder}"
            raise StorageError(
                f"{self!r} is being written by {holder}, and a store has one writer at a time. "
                'Read it with mode="r" meanwhile, or wait until that writer has closed it.'
            ) from error

    def _release_claim(self) -> None:
        """Lets go of the claim of the open store, if it has one."""
        claim, self._claim = self._claim, None
        if claim is not None:
            claim.release()

    @contextmanager
    def _writing(self) -> typing.Generator[None, None, None]:
        """
        Holds the writer claim for one change of the store. An open store has had it since it
        was opened, so this only does something for a store that is not open.

        :raises StorageError: If another writer has the store for longer than `writer_wait`.
        """
        if self._claim is not None:
            yield
            return
        claim = self._take_claim(timeout=self.writer_wait)
        try:
            yield
        finally:
            if claim is not None:
                claim.release()

    def _is_read_only(self) -> bool:
        """True if the store is open with `mode="r"`. A store that can be opened that way says so."""
        return False

    def _check_writable(self) -> None:
        """
        Raises if the store was opened to be read only. Every method that changes the store calls
        this first, so that read mode protects it from `dump` and `flush` as well as `append`.

        :raises StorageError: If the store is open in read mode.
        """
        if self._is_read_only():
            raise StorageError(f"{self!r} is open in read mode, so it cannot be changed")

    @abstractmethod
    def open(self, **kwargs: typing.Any) -> None:
        """
        Opens the underlying storage and attaches the handle to `self._handle`.

        Subsequent calls to `dump`, `load`, `append`, and `entries`
        will use this handle instead of opening the file themselves.

        :param kwargs: Backend-specific keyword arguments (e.g. `mode="a"`).
        :raises StorageError: If the store cannot be opened.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """
        Flushes and release the persistent handle (`self._handle`).

        After this call `self._handle` must be `None`. It is safe to call
        `close()` when no handle is open.

        Implementations should be idempotent.
        """
        ...

    @contextmanager
    def __call__(self, **kwargs: typing.Any) -> typing.Generator[Self, None, None]:
        """
        Opens the store, yields `self`, then closes it, as a context manager.

        Usage:

        ```python
        with store(mode="a") as s:
            for item in items:
                s.append(item)
        ```

        If the store is already open the existing handle is reused and left open on exit, so
        the context manager can be nested (e.g. a caller holding the store open around a
        `DataStream` that opens it again) without the inner exit closing the outer handle.

        :param kwargs: Forwarded verbatim to `open(**kwargs)`.
        :raises StorageError: Re-raised from `open` or `close`.
        """
        opened_here = self._handle is None
        self.open(**kwargs)
        try:
            yield self
        finally:
            if opened_here:
                self.close()

    @abstractmethod
    def dump(
        self,
        data: typing.Iterable[SerializableT],
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> None:
        """
        Persists *data*, always overwriting any existing content in the store.

        Every item in *data* is written in iteration order. If the backing
        file or directory already exists it is truncated first, so calling
        `dump` twice is equivalent to calling it once with the second dataset.
        Use `append` when you need to add items to an existing store without
        discarding what is already there.

        :param data: Iterable of `Serializable` instances to persist.
        :param validator: Optional callable applied to each item before it is
            written. Receives the item and must return a (possibly transformed)
            item of the same type. Raise to abort persistence of that item.
        :param meta: Optional callable that receives each item and returns a
            plain `dict` of JSON-serialisable values (str, int, float, bool).
            The returned dict is stored alongside the entry and surfaced on
            `EntryMeta.meta`, making it available for zero-deserialisation
            filtering in `load` and `entries`.
        """
        ...

    @abstractmethod
    def load(
        self,
        typ: type[SerializableT],
        indices: typing.Sequence[int] | None = None,
        predicate: typing.Callable[[EntryMeta], bool] | None = None,
        validator: DataValidator[SerializableT] | None = None,
    ) -> typing.Generator[SerializableT, None, None]:
        """
        Loads and yield items from the store in insertion order.

        Filtering is applied before any array data is deserialised, so entries
        that do not match have no I/O cost beyond reading their metadata.
        When both `indices` and `predicate` are supplied, `indices` takes
        priority and `predicate` is ignored.

        :param typ: The `Serializable` subclass to deserialise each entry into.
        :param indices: If given, load only the entries at these zero-based
            insertion-order positions, yielded in the order requested (an index listed
            twice is yielded twice). Indices that do not exist, including negative
            ones, raise `IndexError`.
        :param predicate: If given (and `indices` is `None`), yield only entries
            for which `predicate(entry_meta)` returns `True`. The predicate
            receives an `EntryMeta` instance and may inspect `entry_meta.meta`
            to filter on stored metadata without touching array data.
        :param validator: Optional callable applied to each deserialised item
            before it is yielded. Receives the item and must return a
            (possibly transformed) item of the same type.
        :return: Generator yielding deserialised items matching the filter.
        """
        ...

    def append(
        self,
        item: SerializableT,
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        """
        Appends a single item to the store without rewriting existing entries.

        The item is assigned the next available insertion-order index. Unlike
        `dump`, existing entries are never touched. Backends that do not
        support append-style writes raise `NotImplementedError` at call time
        rather than at construction time.

        Check `can_append` before calling if in doubt.

        :param item: The `Serializable` instance to persist.
        :param validator: Optional callable applied to *item* before it is
            written. Receives the item and must return a (possibly transformed)
            item of the same type. Raise to abort the write.
        :param meta: Optional callable that receives *item* and returns a plain
            `dict` of JSON-serialisable values stored on `EntryMeta.meta`.
            Use this to record lightweight metadata (e.g. `{"step": state.step}`)
            that can later be used to filter entries via `load(predicate=...)`
            or `entries()` without deserialising array data.
        :return: The `EntryMeta` record created for the appended item, including
            its assigned index, group name, and any stored metadata.
        :raises NotImplementedError: If the backend does not support appending.
        """
        raise NotImplementedError(f"{self.__class__.__name__!r} does not implement `append(...)`")

    @abstractmethod
    def entries(self) -> list[EntryMeta]:
        """
        Returns metadata for every stored item in insertion order.

        This method must not deserialise any payload data. Implementations
        should read only group names, file keys, and lightweight attributes,
        never array datasets. The returned list can therefore be used for
        cheap introspection (counts, step lookups, predicate filtering) without
        triggering any significant I/O.

        :return: List of `EntryMeta` instances in insertion order.
        """
        ...

    @abstractmethod
    def flush(self) -> None:
        """Flushes the data store clean. Clear every data item stored."""
        ...

    def count(self) -> int:
        """
        Returns the number of items currently stored.

        Delegates to `entries()` and returns its length. No payload data is
        deserialised.

        :return: Total number of stored entries.
        """
        return len(self.entries())

    def max_index(self) -> int | None:
        """
        Returns the highest insertion-order index in the store, or `None` if empty.

        Useful for targeting the last written entry via
        `store.load(typ, indices=[store.max_index()])` without replaying
        the entire store. No payload data is deserialised.

        :return: The highest `EntryMeta.index` value, or `None` if the store
            contains no entries.
        """
        metas = self.entries()
        return max(e.idx for e in metas) if metas else None


STORE_EXTRA_LENGTH = 20
"""Characters a store's longest extra file adds to its path: `.<name>.<8 characters>.partial` next to
a file store."""

DIRECTORY_STORE_EXTRA_LENGTH = 120
"""Characters below a directory store's path: an entry, a dataset named by its keys, and a chunk."""


def _check_windows_path(path: Path, *, is_directory: Boolean, platform: str) -> None:
    """
    :raises StorageError: If a name of the path is a Windows device, or the path is too long for
        Windows as it is set up.
    """
    if is_reserved_name(path.name):
        raise StorageError(
            f"{path.name!r} is the name of a device on Windows, so a store cannot have it. "
            "Use another name."
        )
    problem = get_path_length_problem(
        path,
        extra=DIRECTORY_STORE_EXTRA_LENGTH if is_directory else STORE_EXTRA_LENGTH,
        platform=platform,
    )
    if problem is not None:
        raise StorageError(problem)


def validate_path(
    filepath: PathLike | str,
    expected_extension: str | None = None,
    is_directory: bool = False,
    platform: str = sys.platform,
) -> Path:
    """
    Validates and normalizes a filepath for state storage. Nothing is created.

    :param filepath: Path to validate
    :param expected_extension: Expected file extension (e.g., '.pkl', '.h5', '.npz')
        If None, no extension validation is performed
    :param is_directory: If True, validates that the path is suitable for a directory
        (no extension or matches expected extension for directory-based stores)
    :param platform: `sys.platform` of the machine. On Windows a name that is a device (`aux.h5`,
        `NUL.json`) and a path too long for it are refused here, with the reason, where Windows
        itself gives `[WinError 5]` or `[WinError 66]`.
    :return: Validated Path object
    :raises StorageError: If filepath is invalid or has wrong extension
    """
    path = Path(filepath)
    if platform == "win32":
        _check_windows_path(path, is_directory=is_directory, platform=platform)

    if not str(path).strip():
        raise StorageError("Filepath cannot be empty")

    if "\x00" in str(path):
        raise StorageError("Filepath contains null characters")

    if is_directory:
        if expected_extension and path.suffix:
            if expected_extension not in path.suffixes:
                raise StorageError(
                    f"Directory-based store expected extension '{expected_extension}', "
                    f"got '{''.join(path.suffixes)}'. Use '{path.with_suffix(expected_extension)}' instead."
                )
        elif path.suffix and ".zarr" not in path.suffixes:
            logger.warning(
                f"Path '{path}' has extension '{path.suffix}' but will be treated as a directory. "
                f"Consider using a name without extension or '.zarr' for clarity."
            )
        return path

    if expected_extension:
        if not path.suffix:
            path = path.with_suffix(expected_extension)
            logger.debug(f"Added extension: {path}")
        elif expected_extension not in path.suffixes:
            raise StorageError(
                f"Expected file extension '{expected_extension}', got '{''.join(path.suffixes)}'. "
                f"Use '{path.with_suffix(expected_extension)}' instead."
            )

    return path


T = typing.TypeVar("T")


def resolve_indices(requested: typing.Iterable[int], available: typing.Mapping[int, T]) -> list[T]:
    """
    Looks up the entries for `requested` insertion indices, in the order requested.

    :param requested: Insertion indices asked for by the caller.
    :param available: Mapping of every existing insertion index to its entry.
    :raises IndexError: If an index does not exist (negative indices never do).
    """
    resolved: list[T] = []
    for index in requested:
        try:
            resolved.append(available[index])
        except KeyError:
            raise IndexError(f"Entry index {index} is out of range") from None
    return resolved


@contextmanager
def atomic_write(
    path: Path,
    *,
    mode: str = "wb",
    encoding: str | None = None,
    platform: str = sys.platform,
) -> typing.Generator[typing.IO[typing.Any], None, None]:
    """
    Writes to `path` so that readers see either the complete old file or the complete new one.

    The content goes to a temporary file in the same directory, is flushed to disk and then
    moved over `path` in one atomic step. If the body raises, `path` is left untouched and the
    temporary file is removed. A crash halfway through a write therefore never destroys the
    previous contents, which a plain `open(path, "wb")` would. The directory is created if it does
    not exist. After the move the directory is synced as well (not on Windows), so that a power cut
    cannot undo the rename and bring back the old file. Windows refuses to replace a file that a
    reader has open, so there the move is tried again for about a second.

    :param path: Destination file.
    :param mode: Open mode of the temporary file (`"wb"` or `"w"`).
    :param encoding: Text encoding, for text modes.
    :param platform: `sys.platform` of the machine.
    :raises PermissionError: If, on Windows, the file stays open by another program.
    """
    # A symbolic link stays a link: the file it points to is the one that is replaced
    path = Path(os.path.realpath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = str(path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"))
    # Created like any file, so the umask of the process decides who may read it
    descriptor = os.open(
        temporary_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666
    )
    try:
        with os.fdopen(descriptor, mode, encoding=encoding) as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())

        _keep_mode(source=Path(temporary_name), destination=path, platform=platform)
        retry_while_open(lambda: os.replace(temporary_name, path), platform=platform)
        sync_directory(path.parent, platform=platform)
    except BaseException:
        with suppress(OSError):
            os.unlink(temporary_name)
        raise


def _keep_mode(*, source: Path, destination: Path, platform: str) -> None:
    """
    Gives a file that is about to replace `destination` the permissions of it. Windows cannot
    replace a read-only file, and a copy of that flag would make the temporary file read-only as
    well, so it could not be removed after the failed replace: there a read-only destination is
    refused at once, without the second of retries, and nothing is copied.

    :param source: The file that replaces `destination`.
    :param destination: The file that is replaced, if it exists.
    :param platform: `sys.platform` of the machine.
    :raises PermissionError: If, on Windows, `destination` is read-only.
    """
    if not destination.exists():
        return
    if platform == "win32":
        if not os.access(destination, os.W_OK):
            raise PermissionError(
                errno.EACCES, f"{destination} is read-only. Clear its read-only flag to write it"
            )
        return
    shutil.copymode(destination, source)


def get_partial_path(path: Path) -> Path:
    """
    A path next to `path` for the new content of a file or directory that replaces it, under a
    name no other writer has. It starts with a dot, so a listing shows it apart from the stores.

    :param path: The file or directory to be replaced.
    :returns: The path of the new content.
    """
    return path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.partial")


def replace_file(*, source: Path, destination: Path, platform: str = sys.platform) -> None:
    """
    Moves a finished file over `destination` so that readers see the old file or the new one, never
    a mix: the content is synced first, the permissions of the file it replaces are kept, and the
    directory is synced after, as `atomic_write` does.

    :param source: The finished file.
    :param destination: The file it replaces, if there is one.
    :param platform: `sys.platform` of the machine.
    :raises PermissionError: If, on Windows, the destination stays open by another program.
    """
    sync_file(source)
    _keep_mode(source=source, destination=destination, platform=platform)
    retry_while_open(lambda: os.replace(source, destination), platform=platform)
    sync_directory(destination.parent, platform=platform)


def _get_group_name(index: int) -> str:
    """
    Returns a group name using fixed naming scheme: `entry_{index:010d}`.

    Zero-padded to 10 digits so lexicographic order == insertion order,
    meaning `sorted(keys)` always gives the correct traversal order.
    """
    return f"entry_{index:010d}"


def _get_index_from_group_name(name: str) -> int | None:
    """Parses group name of form `entry_NNNNNNNNNN` to integer index, or `None` if not our format."""
    if name.startswith("entry_") and len(name) == 16:
        try:
            return int(name[6:])
        except ValueError:
            return None
    return None


P = ParamSpec("P")
R = typing.TypeVar("R")


def reraise_storage_error(func: typing.Callable[P, R]) -> typing.Callable[P, R]:
    """
    Wraps a function to raise `StorageError` on exceptions.

    Works for generator functions too. Errors raised while the generator is being iterated
    (which is when `load` does its reading) are wrapped, not just errors raised at call time.
    BORES errors such as `DeserializationError` and `IndexError` (an index that does not
    exist) keep their type because callers rely on them.

    :param func: Function to wrap
    """

    def _as_storage_error(exc: Exception) -> StorageError:
        return StorageError(f"{type(exc).__name__}: {exc}")

    if inspect.isgeneratorfunction(func):

        @functools.wraps(func)
        def _generator_wrapper(*args: P.args, **kwargs: P.kwargs):  # type: ignore[no-untyped-def]
            try:
                yield from func(*args, **kwargs)  # type: ignore[misc]
            except (BORESError, IndexError):
                raise
            except Exception as exc:
                raise _as_storage_error(exc) from exc

        return _generator_wrapper  # type: ignore[return-value]

    @functools.wraps(func)
    def _wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return func(*args, **kwargs)
        except (BORESError, IndexError):
            raise
        except Exception as exc:
            raise _as_storage_error(exc) from exc

    return _wrapper


class StoreSerializable(Serializable):
    """Serializable mixin with built-in store/file support."""

    __abstract_serializable__ = True

    @classmethod
    def read(cls, store: DataStore[Self, typing.Any], **load_kwargs: typing.Any) -> Self | None:
        """
        Reads and loads a `Serializable` instance from a `DataStore`.

        :param store: `DataStore` to load the `Serializable` from.
        :return: Loaded `Serializable` instance.
        """
        loaded = store.load(cls, **load_kwargs)
        try:
            return next(loaded, None)
        finally:
            # Stop the generator now so the store releases its file instead of waiting for GC
            close_iterator(loaded)

    def save(self, store: DataStore[Self, typing.Any], **dump_kwargs: typing.Any) -> None:
        """
        Dumps and saves the `Serializable` instance to a `DataStore`.

        :param store: `DataStore` to dump the `Serializable` to.
        """
        store.dump([self], **dump_kwargs)

    @classmethod
    def from_file(cls, filepath: str | PathLike[str], **load_kwargs: typing.Any) -> Self | None:
        """
        Loads an instance from a file, using the backend its extension names.

        :param filepath: Path to the file (`.zarr`, `.h5`, `.json` or `.yaml`).
        :returns: The loaded instance, or `None` if the file holds none.
        :raises StorageError: If there is no file at `filepath`.
        """
        from bores.serde.stores.factory import open_store

        if not exists_now(Path(filepath)):
            raise StorageError(f"Cannot load {cls.__name__!r}: {filepath} does not exist")
        return cls.read(open_store(filepath), **load_kwargs)

    def to_file(
        self,
        filepath: str | PathLike[str],
        store_options: typing.Mapping[str, typing.Any] | None = None,
        **dump_kwargs: typing.Any,
    ) -> None:
        """
        Saves the instance to a file, using the backend its extension names.

        :param filepath: Path to the file (`.zarr`, `.h5`, `.json` or `.yaml`).
        :param store_options: Keyword arguments for the backend (compression, ...).
        """
        from bores.serde.stores.factory import open_store

        self.save(open_store(filepath, **(store_options or {})), **dump_kwargs)
