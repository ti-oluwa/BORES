"""Shared implementation of the stores that keep every entry in one text file."""

import logging
import os
import stat
import typing
from abc import abstractmethod
from os import PathLike
from pathlib import Path

from bores.errors import StorageError, UnsafeDataError
from bores.filesystem.files import retry_while_open
from bores.serde.base import SerializableT
from bores.serde.limits import get_entry_limit
from bores.serde.stores.base import (
    DEFAULT_WRITER_WAIT,
    DataStore,
    DataValidator,
    EntryMeta,
    _get_group_name,
    reraise_storage_error,
    resolve_indices,
    validate_path,
)
from bores.serde.stores.utils import from_storable, to_storable
from bores.types import Integer, Number

__all__ = ["ListFileStore"]

logger = logging.getLogger(__name__)

EntryRecord = dict[str, typing.Any]
"""One persisted entry: `_index`, `_group_name`, `_meta` and the dumped `data`."""


def _read_regular_file(path: Path, *, maximum_bytes: Integer) -> bytes:
    """
    Reads a regular file of a limited size. Only as many bytes as the file has are asked for, so a
    large limit allocates nothing.

    :param path: The file.
    :param maximum_bytes: The most bytes the file may hold.
    :returns: The content.
    :raises UnsafeDataError: If the file is not a regular file or has more than `maximum_bytes`.
    :raises OSError: If the file cannot be opened or read.
    """
    descriptor = os.open(
        path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    )
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            raise UnsafeDataError(f"Cannot read {str(path)!r}: it is not a regular file.")
        if status.st_size > maximum_bytes:
            raise UnsafeDataError(
                f"Cannot read {str(path)!r}: it has {status.st_size:,} bytes, over the limit of "
                f"{maximum_bytes:,}."
            )
        with open(descriptor, "rb", closefd=False) as file:
            # One more than it had, to see that it did not grow past the limit meanwhile
            data = file.read(min(maximum_bytes, status.st_size) + 1)
    finally:
        os.close(descriptor)
    if len(data) > maximum_bytes:
        raise UnsafeDataError(
            f"Cannot read {str(path)!r}: it is over the limit of {maximum_bytes:,} bytes."
        )
    return data


def _entry_meta(record: EntryRecord) -> EntryMeta:
    return EntryMeta(
        idx=record["_index"],
        group_name=record["_group_name"],
        meta=record["_meta"],
    )


class ListFileStore(DataStore[SerializableT, list[EntryRecord]]):
    """
    Base class of the stores that hold all entries in a single file (`JSONStore`, `YAMLStore`).

    Such a file can only be read and written as a whole, so `open()` loads it into
    `self._handle` (a plain list of entry records) and `close()` writes that list back
    atomically. While the handle is open, `dump` and `append` only touch the list:

    ```python
    with store(mode="a"):
        for item in items:
            store.append(item)  # in-memory only
    # <- file written once here by close()
    ```

    `append` also works without an open handle, but then every call reads and rewrites the
    whole file, which is why `can_append` is `False`: it tells callers such as `DataStream`
    that this store is not meant for appending one item at a time.
    The cost of that grows with the square of the entries: 100, 200 and 400 appends of small items
    took 0.04, 0.17 and 0.59 s, because each one reads the file, adds one record and writes it all
    again. Open the store (`with store(mode="a"):`) for more than a few appends; 400 appends
    in an open session take well under a second.

    Subclasses provide the file format through `_read_items` and `_write_items`.
    """

    can_append: bool = False

    def __init__(
        self,
        filepath: PathLike | str,
        *,
        expected_extension: str,
        writer_wait: Number = DEFAULT_WRITER_WAIT,
    ) -> None:
        super().__init__(writer_wait=writer_wait)
        self.filepath = validate_path(filepath, expected_extension=expected_extension)
        self._read_only: bool = False

    def _read_content(self) -> bytes:
        """
        Reads the file whole, if it is a regular file of at most the entry limit in force
        (`MAXIMUM_ENTRY_BYTES`, or that of `load_limits`), so that a file that is huge, a pipe or a
        device is refused before it is held in memory. The type and the size are those of the file
        that is opened.

        :returns: The bytes of the file.
        :raises UnsafeDataError: If the file is not a regular file or is over the limit.
        """
        limit = get_entry_limit()
        return retry_while_open(lambda: _read_regular_file(self.filepath, maximum_bytes=limit))

    @abstractmethod
    def _read_items(self) -> list[EntryRecord]:
        """Parses the file. Returns an empty list if the file is missing or empty."""
        ...

    @abstractmethod
    def _write_items(self, items: typing.Iterable[EntryRecord]) -> None:
        """
        Writes `items` to the file, one at a time, so that only one has to be held as text.

        Must leave the old file intact if writing, or making the next item, fails.
        """
        ...

    def _check_record(self, record: EntryRecord) -> None:
        """
        Checks that `record` can be written, by encoding it once and throwing the result away.

        Called for the records of an open session, which are only written when the session ends:
        a value no file can hold would fail then and cost the whole session. The encoding is done
        a second time when the file is written.

        :param record: One entry.
        :raises StorageError: If the file format cannot hold a value of the record.
        """

    def open(self, mode: str = "a", **kwargs: typing.Any) -> None:
        """
        Loads the file into memory as `self._handle` (a list).

        :param mode: `"a"` to load existing contents for appending (default),
            `"w"` to start with an empty list (discard existing data), `"r"` to only read:
            nothing can be changed and `close()` does not write the file.
        :raises StorageError: If the file cannot be read.
        """
        if self._handle is not None:
            logger.debug(
                f"`{self.__class__.__name__}.open()` called while handle already open; ignored."
            )
            return
        claim = None if mode == "r" else self._take_claim(timeout=0)
        try:
            self._handle = [] if mode == "w" else self._read_items()
            self._read_only = mode == "r"
            self._claim = claim
            logger.debug(f"{self.__class__.__name__} opened (mode={mode!r}): {self.filepath}")
        except Exception as exc:
            self._handle = None
            if claim is not None:
                claim.release()
            raise StorageError(f"Failed to open {self.__class__.__name__}: {exc}") from exc

    def close(self) -> None:
        """
        Writes `self._handle` back to disk and releases it.

        Idempotent. Safe to call when no handle is open.

        :raises StorageError: If the file cannot be written. The previous file is kept, and the
            entries stay open so that `close` can be called again.
        """
        if self._handle is None:
            return

        items = self._handle
        if self._read_only:
            self._handle, self._read_only = None, False
            self._release_claim()
            return
        try:
            self._write_items(items)
        except Exception as exc:
            # The entries stay in memory, so the caller can fix the problem and close again
            raise StorageError(f"Failed to close/write {self.__class__.__name__}: {exc}") from exc
        self._handle = None
        self._release_claim()
        logger.debug(
            f"{self.__class__.__name__} closed (wrote {len(items)} entries): {self.filepath}"
        )

    def _build_record(
        self,
        index: int,
        item: SerializableT,
        validator: DataValidator[SerializableT] | None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None,
    ) -> EntryRecord:
        if validator is not None:
            item = validator(item)
        record = {
            "_index": index,
            "_group_name": _get_group_name(index),
            "_meta": meta(item) if meta is not None else {},
            "data": to_storable(item.dump()),
        }
        if self._handle is not None:
            self._check_record(record)
        return record

    def _is_read_only(self) -> bool:
        return self._read_only

    def _get_claim_path(self) -> Path | None:
        return self.filepath

    def _items(self) -> list[EntryRecord]:
        """The open handle if there is one, otherwise a fresh read of the file."""
        return self._handle if self._handle is not None else self._read_items()

    @reraise_storage_error
    def dump(
        self,
        data: typing.Iterable[SerializableT],
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> None:
        self._check_writable()
        items = (
            self._build_record(index=index, item=item, validator=validator, meta=meta)
            for index, item in enumerate(data)
        )
        if self._handle is not None:
            # Replace in-memory list; file written on close(). The list is complete before it
            # replaces the old one, so a record that cannot be stored leaves the entries alone
            self._handle[:] = list(items)
        else:
            with self._writing():
                self._write_items(items)

    @reraise_storage_error
    def append(
        self,
        item: SerializableT,
        validator: DataValidator[SerializableT] | None = None,
        meta: typing.Callable[[SerializableT], dict[str, typing.Any]] | None = None,
    ) -> EntryMeta:
        self._check_writable()
        with self._writing():
            # The claim covers the read, the new record and the write, so no other writer's
            # entry is lost in between
            items = self._items()
            index = items[-1]["_index"] + 1 if items else 0
            record = self._build_record(index=index, item=item, validator=validator, meta=meta)
            items.append(record)
            if self._handle is None:
                self._write_items(items)
        return _entry_meta(record)

    @reraise_storage_error
    def entries(self) -> list[EntryMeta]:
        return [_entry_meta(record) for record in self._items()]

    @reraise_storage_error
    def load(
        self,
        typ: type[SerializableT],
        indices: typing.Sequence[int] | None = None,
        predicate: typing.Callable[[EntryMeta], bool] | None = None,
        validator: DataValidator[SerializableT] | None = None,
    ) -> typing.Generator[SerializableT, None, None]:
        records = list(self._items()) if self._handle is not None else self._items()

        if indices is not None:
            by_index = {record["_index"]: record for record in records}
            records = resolve_indices(requested=indices, available=by_index)
        elif predicate is not None:
            records = [record for record in records if predicate(_entry_meta(record))]

        for record in records:
            loaded = typ.load(from_storable(record["data"]))
            yield validator(loaded) if validator is not None else loaded

    def flush(self) -> None:
        self.dump([])

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(filepath={self.filepath!r})"
