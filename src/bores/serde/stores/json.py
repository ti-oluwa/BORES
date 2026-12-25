"""JSON storage backend."""

import typing
from os import PathLike

import orjson

from bores.errors import StorageError
from bores.filesystem.files import atomic_write, exists_now, read_file_bytes
from bores.serde.base import SerializableT
from bores.serde.stores._listfile import EntryRecord, ListFileStore
from bores.serde.stores.base import DEFAULT_WRITER_WAIT
from bores.serde.utils import safe_json_dumps
from bores.types import Number

__all__ = ["JSONStore"]


class JSONStore(ListFileStore[SerializableT]):
    """
    JSON-based storage. Human-readable, no compression. Good for configs.

    **Persistent-handle notes**

    JSON files must be read and written in their entirety (there is no
    append-friendly on-disk format), so `open()` loads the current file
    contents into `self._handle` (a plain Python list) and `close()`
    serialises that list back to disk. The write is atomic: a crash halfway through
    leaves the previous file untouched.

    While the handle is open, `dump` replaces `_handle` in memory and
    `append` pushes a new entry onto `_handle`. Neither touches the
    file until `close()` is called, so you get one write per session
    instead of one write per append:

    ```python
    with store(mode="a"):
        for item in items:
            store.append(item)  # in-memory only
    # <- file written once here by close()
    ```

    Note: `JSONStore.can_append` is `False` as a class attribute
    (plain append calls without an open handle still rewrite the whole file),
    but the persistent-handle pattern above achieves efficient bulk appending.
    """

    def __init__(
        self,
        filepath: PathLike | str,
        writer_wait: Number = DEFAULT_WRITER_WAIT,
    ):
        """
        Initializes the store

        :param filepath: Path to the JSON file
        :param writer_wait: Seconds a single `append` or `dump` waits for another writer to
            finish. A store has one writer at a time: opening it for writing gets its claim or
            fails at once, and readers (`mode="r"`) never need it.
        :raises StorageError: If filepath is invalid or has wrong extension
        """
        super().__init__(filepath, expected_extension=".json", writer_wait=writer_wait)

    def _read_items(self) -> list[EntryRecord]:
        if not exists_now(self.filepath):
            return []
        content = read_file_bytes(self.filepath)
        if not content.strip():
            return []
        items = orjson.loads(content)
        if not isinstance(items, list):
            raise StorageError(
                f"Expected a list of entries in {self.filepath}, got {type(items).__name__}"
            )
        return items

    def _check_record(self, record: EntryRecord) -> None:
        try:
            safe_json_dumps(record)
        except Exception as exc:
            raise StorageError(f"The entry cannot be stored as JSON: {exc}") from exc

    def _write_items(self, items: typing.Iterable[EntryRecord]) -> None:
        with atomic_write(self.filepath) as file:
            file.write(b"[")
            for position, item in enumerate(items):
                file.write(b",\n" if position else b"\n")
                file.write(safe_json_dumps(item))
            file.write(b"\n]\n")
