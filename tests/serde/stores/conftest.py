"""Fixtures for the store tests."""

import typing
from pathlib import Path

import pytest

from bores.serde.stores.base import DataStore
from bores.serde.stores.hdf5 import HDF5Store
from bores.serde.stores.json import JSONStore
from bores.serde.stores.yaml import YAMLStore
from bores.serde.stores.zarr import ZarrStore

StoreKind = typing.Literal["hdf5", "zarr", "json", "yaml"]

ARRAY_STORE_KINDS: tuple[StoreKind, ...] = ("hdf5", "zarr")
ALL_STORE_KINDS: tuple[StoreKind, ...] = ("hdf5", "zarr", "json", "yaml")


def build_store(*, kind: StoreKind, directory: Path, **options: typing.Any) -> DataStore:
    """A store of the given kind in `directory`."""
    if kind == "hdf5":
        return HDF5Store(directory / "data.h5", **options)
    if kind == "zarr":
        return ZarrStore(directory / "data.zarr", **options)
    if kind == "json":
        return JSONStore(directory / "data.json")
    return YAMLStore(directory / "data.yaml")


@pytest.fixture(params=ALL_STORE_KINDS)
def store_kind(request: pytest.FixtureRequest) -> StoreKind:
    """Every store, so a test that uses it checks the behaviour all of them share."""
    return request.param


@pytest.fixture
def store(store_kind: StoreKind, tmp_path: Path) -> DataStore:
    return build_store(kind=store_kind, directory=tmp_path)


@pytest.fixture(params=ARRAY_STORE_KINDS)
def array_store_kind(request: pytest.FixtureRequest) -> StoreKind:
    """The stores that keep arrays as datasets."""
    return request.param


@pytest.fixture
def array_store(array_store_kind: StoreKind, tmp_path: Path) -> DataStore:
    return build_store(kind=array_store_kind, directory=tmp_path)
