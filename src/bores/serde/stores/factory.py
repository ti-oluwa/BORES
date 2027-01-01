"""Chooses a store backend from a file path."""

import typing

from bores.errors import ValidationError
from bores.files.names import to_path
from bores.serde.stores.base import DataStore
from bores.types import PathOrStr

__all__ = ["STORE_EXTENSIONS", "open_store"]

STORE_EXTENSIONS: dict[str, str] = {
    ".zarr": "zarr",
    ".h5": "hdf5",
    ".json": "json",
    ".yaml": "yaml",
}
"""File extension to backend name."""


def open_store(filepath: PathOrStr, **options: typing.Any) -> DataStore:
    """
    Creates the store that matches a path's extension.

    The backend modules are imported only when used, so a missing optional dependency
    only matters for the backend that needs it.

    :param filepath: Path to the store; `.zarr`, `.h5`, `.json` or `.yaml`.
    :param options: Keyword arguments for the backend's constructor (compression, ...).
    :returns: A store for the path. It is not opened; use it as a context manager to keep
        one handle across several calls.
    :raises ValidationError: If the extension belongs to no backend.
    """
    path = to_path(filepath)
    backend = STORE_EXTENSIONS.get(path.suffix)
    if backend is None:
        raise ValidationError(
            f"Cannot choose a store for {path.name!r}: extension must be one of "
            f"{sorted(STORE_EXTENSIONS)}."
        )
    if backend == "zarr":
        from bores.serde.stores.zarr import ZarrStore

        return ZarrStore(path, **options)
    if backend == "hdf5":
        from bores.serde.stores.hdf5 import HDF5Store

        return HDF5Store(path, **options)
    if backend == "json":
        from bores.serde.stores.json import JSONStore

        return JSONStore(path, **options)
    from bores.serde.stores.yaml import YAMLStore

    return YAMLStore(path, **options)
