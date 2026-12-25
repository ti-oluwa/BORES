"""YAML storage backend"""

import base64
import logging
import typing
from os import PathLike

import numpy as np
import numpy.typing as npt
import yaml

from bores.errors import StorageError, UnsafeDataError
from bores.filesystem.files import atomic_write, exists_now
from bores.serde.base import SerializableT
from bores.serde.limits import check_array_size, check_dtype, spend_on_active_entry
from bores.serde.stores._listfile import EntryRecord, ListFileStore
from bores.serde.stores.base import DEFAULT_WRITER_WAIT
from bores.types import Integer, Number

__all__ = ["YAMLStore", "refuse_aliases"]


logger = logging.getLogger(__name__)


def _ndarray_representer(dumper: yaml.SafeDumper, data: npt.NDArray):
    if data.ndim > 2 or data.size > 50:
        return dumper.represent_mapping(
            "!ndarray",
            {
                "dtype": str(data.dtype),
                "shape": list(data.shape),
                "data": base64.b64encode(data.tobytes()).decode(),
            },
        )
    return dumper.represent_mapping(
        "!ndarray",
        {
            "dtype": str(data.dtype),
            "shape": list(data.shape),
            "data": data.flatten().tolist(),
        },
    )


def _np_scalar_representer(dumper: yaml.SafeDumper, data: np.generic):
    return dumper.represent_mapping(
        "!np_scalar",
        {"dtype": str(data.dtype), "value": data.item()},
    )


def _ndarray_from_base64(
    encoded: str, dtype: npt.DTypeLike, shape: tuple[int, ...]
) -> npt.NDArray:
    raw = base64.b64decode(encoded)
    array = np.frombuffer(raw, dtype=dtype)
    return array.reshape(shape)


def _ndarray_constructor(
    loader: yaml.SafeLoader,
    node: yaml.Node,
):
    try:
        if not isinstance(node, yaml.MappingNode):
            raise TypeError(f"Expected `yaml.MappingNode`, got `{type(node)}`")

        mapping = loader.construct_mapping(node, deep=True)
        data = mapping["data"]
        dtype = check_dtype(mapping["dtype"], name="!ndarray")
        shape = tuple(mapping["shape"])
        spend_on_active_entry(
            check_array_size(shape=shape, itemsize=dtype.itemsize, name="!ndarray"),
            name="!ndarray",
        )
        if isinstance(data, str):
            return _ndarray_from_base64(data, dtype=dtype, shape=shape)
        array = np.array(data, dtype=dtype)
        if array.size != np.prod(shape):
            raise ValueError(f"Array size {array.size} does not match shape {shape}")
        return array.reshape(shape)
    except Exception:
        logger.error(
            f"Failed `!ndarray` constructor (tag: {node.tag}, line: {node.start_mark.line + 1}, "
            f"column: {node.start_mark.column + 1}, node type: {type(node).__name__})"
        )
        raise


def _np_scalar_constructor(
    loader: yaml.SafeLoader,
    node: yaml.Node,
):
    node = typing.cast(yaml.MappingNode, node)
    mapping = loader.construct_mapping(node, deep=True)
    dtype = check_dtype(mapping["dtype"], name="!np_scalar")
    return dtype.type(mapping["value"])


_BaseLoader: typing.Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_BaseDumper: typing.Any = getattr(yaml, "CSafeDumper", yaml.SafeDumper)
"""The versions written in C are several times faster, but PyYAML can be built without them."""


class StoreLoader(_BaseLoader):
    """Loads what `StoreDumper` writes, and nothing that runs code: no Python tags are accepted."""


class StoreDumper(_BaseDumper):
    """Writes numpy arrays and scalars as tagged mappings. Private, so the global YAML state is untouched."""

    def ignore_aliases(self, data: typing.Any) -> bool:
        """
        Writes a value that occurs twice out in full both times.

        Entries are written one by one, and references to earlier values are numbered from one
        in each, so two entries with references could not be read from the same file.
        """
        return True


def refuse_aliases(content: bytes, *, name: str, maximum_depth: Integer | None = None) -> None:
    """
    Refuses a document with an alias, an anchor's second use, or one nested too deeply.

    `StoreDumper` never writes an alias, and a few lines of aliases can expand to a document that
    no memory holds, as each alias names a value that holds the aliases before it. The document is
    only parsed into events, so nothing is built and no recursion is used.

    :param content: The YAML text.
    :param name: What it is called, for the message.
    :param maximum_depth: The most levels of mappings and lists inside each other, or `None` for
        no limit.
    :raises UnsafeDataError: At the first alias, or where the document is nested too deeply.
    """
    depth = 0
    for event in yaml.parse(content, Loader=StoreLoader):
        if isinstance(event, yaml.AliasEvent):
            raise UnsafeDataError(
                f"{name!r} uses a YAML alias (line {event.start_mark.line + 1}), which a store "
                f"of BORES never writes; the file is refused unread."
            )
        if isinstance(event, (yaml.MappingStartEvent, yaml.SequenceStartEvent)):
            depth += 1
            if maximum_depth is not None and depth > maximum_depth:
                raise UnsafeDataError(
                    f"{name!r} is nested more than {maximum_depth:,} levels deep "
                    f"(line {event.start_mark.line + 1}); the file is refused unread."
                )
        elif isinstance(event, (yaml.MappingEndEvent, yaml.SequenceEndEvent)):
            depth -= 1


StoreLoader.add_constructor("!np_scalar", _np_scalar_constructor)
StoreLoader.add_constructor("!ndarray", _ndarray_constructor)

StoreDumper.add_representer(np.ndarray, _ndarray_representer)
StoreDumper.add_multi_representer(np.generic, _np_scalar_representer)


class YAMLStore(ListFileStore[SerializableT]):
    """
    YAML-based storage.

    Human-readable format, good for configs, small datasets, and debugging.

    **Persistent-handle notes**

    Like `JSONStore`, YAML files must be read/written as a whole.
    `open()` deserialises the file into `self._handle` (a list) and
    `close()` serialises it back atomically. All mutations happen in memory; the file
    is touched only on `close()`:

    ```python
    with store(mode="a"):
        for item in items:
            store.append(item)  # in-memory only
    # <- file written once here by `close()`
    ```
    """

    def __init__(self, filepath: PathLike | str, writer_wait: Number = DEFAULT_WRITER_WAIT):
        """
        Initializes the store

        :param filepath: Path to the YAML file
        :param writer_wait: Seconds a single `append` or `dump` waits for another writer to
            finish. A store has one writer at a time: opening it for writing gets its claim or
            fails at once, and readers (`mode="r"`) never need it.
        :raises StorageError: If filepath is invalid or has wrong extension
        """
        super().__init__(filepath, expected_extension=".yaml", writer_wait=writer_wait)

    def _read_items(self) -> list[EntryRecord]:
        if not exists_now(self.filepath):
            return []
        content = self._read_content()
        refuse_aliases(content, name=str(self.filepath))
        items = yaml.load(content, Loader=StoreLoader) or []
        if not isinstance(items, list):
            raise StorageError(
                f"Expected a list of entries in {self.filepath}, got {type(items).__name__}"
            )
        return items

    def _check_record(self, record: EntryRecord) -> None:
        try:
            yaml.dump([record], Dumper=StoreDumper, sort_keys=False)
        except Exception as exc:
            raise StorageError(f"The entry cannot be stored as YAML: {exc}") from exc

    def _write_items(self, items: typing.Iterable[EntryRecord]) -> None:
        is_empty = True
        with atomic_write(self.filepath, mode="w", encoding="utf-8") as file:
            for item in items:
                # A list of one entry each time, which adds up to one list in the file
                yaml.dump([item], file, Dumper=StoreDumper, sort_keys=False)
                is_empty = False
            if is_empty:
                file.write("[]\n")
