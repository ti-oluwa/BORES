"""YAML storage backend"""

import base64
import logging
import typing
from os import PathLike

import numpy as np
import numpy.typing as npt
import yaml

from bores.errors import StorageError
from bores.serde.base import SerializableT
from bores.serde.stores._listfile import EntryRecord, ListFileStore
from bores.serde.stores.base import atomic_write

__all__ = ["YAMLStore"]


logger = logging.getLogger(__name__)


def _ndarray_representer(dumper: yaml.Dumper | yaml.SafeDumper, data: npt.NDArray):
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


def _np_scalar_representer(dumper: yaml.Dumper | yaml.SafeDumper, data: np.generic):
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
    loader: yaml.Loader | yaml.FullLoader | yaml.UnsafeLoader,
    node: yaml.Node,
):
    try:
        if not isinstance(node, yaml.MappingNode):
            raise TypeError(f"Expected `yaml.MappingNode`, got `{type(node)}`")

        mapping = loader.construct_mapping(node, deep=True)
        data = mapping["data"]
        dtype = np.dtype(mapping["dtype"])
        shape = tuple(mapping["shape"])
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
    loader: yaml.Loader | yaml.FullLoader | yaml.UnsafeLoader,
    node: yaml.Node,
):
    node = typing.cast(yaml.MappingNode, node)
    mapping = loader.construct_mapping(node, deep=True)
    dtype = np.dtype(mapping["dtype"])
    return dtype.type(mapping["value"])


yaml.add_constructor("!np_scalar", _np_scalar_constructor)
yaml.add_constructor("!ndarray", _ndarray_constructor)

yaml.SafeDumper.add_representer(np.ndarray, _ndarray_representer)
yaml.add_representer(np.ndarray, _ndarray_representer)

yaml.SafeDumper.add_representer(np.generic, _np_scalar_representer)
yaml.add_representer(np.generic, _np_scalar_representer)
for _scalar_type in [
    np.float16,
    np.float32,
    np.float64,
    getattr(np, "float128", None),  # not available on every platform (e.g. Windows, macOS arm64)
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
]:
    if _scalar_type is not None:
        yaml.SafeDumper.add_representer(_scalar_type, _np_scalar_representer)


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

    def __init__(self, filepath: PathLike | str):
        """
        Initializes the store

        :param filepath: Path to the YAML file
        :raises StorageError: If filepath is invalid or has wrong extension
        """
        super().__init__(filepath, expected_extension=".yaml")

    def _read_items(self) -> list[EntryRecord]:
        if not self.filepath.exists():
            return []
        with open(self.filepath, encoding="utf-8") as file:
            items = yaml.load(file, Loader=yaml.FullLoader) or []
        if not isinstance(items, list):
            raise StorageError(
                f"Expected a list of entries in {self.filepath}, got {type(items).__name__}"
            )
        return items

    def _write_items(self, items: list[EntryRecord]) -> None:
        with atomic_write(self.filepath, mode="w", encoding="utf-8") as file:
            yaml.safe_dump(items, file, sort_keys=False)
