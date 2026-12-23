"""Tests for `bores.serde.stores.utils`, and that entries of older layouts still load."""

import shutil
import typing
from pathlib import Path

import numpy as np
import pytest

from bores.blackoil.state import BlackOilModelState
from bores.errors import StorageError
from bores.serde.stores.base import DataStore
from bores.serde.stores.factory import open_store
from bores.serde.stores.utils import build_array_name, get_chunk_shape
from tests.factories import make_reservoir_state, make_well_states
from tests.serde.factories import (
    LARGE_GRID,
    Sample,
    assert_samples_equal,
    make_sample,
)
from tests.serde.stores.conftest import StoreKind, build_store

DATA_DIR = Path(__file__).parent / "data"
"""Files that the version of the stores before layout 3 wrote."""


def open_old_store(*, name: str, directory: Path) -> DataStore:
    """A copy of an old file, as a store. Zarr directories are kept as zip archives."""
    if name.endswith(".zarr"):
        shutil.unpack_archive(DATA_DIR / f"{name}.zip", directory / name)
    else:
        shutil.copy(DATA_DIR / name, directory / name)
    return open_store(directory / name)


class TestGetChunkShape:
    """Chunks stay within their size, and are split along as few axes as possible."""

    @pytest.mark.parametrize(
        ("shape", "chunk_bytes", "expected"),
        [
            ((1000,), 8000, (1000,)),
            ((1001,), 8000, (501,)),
            ((10, 20, 30), 8 * 600, (1, 20, 30)),
            ((2, 100), 8 * 50, (1, 50)),
            ((3, 5), 1, (1, 1)),
            ((0, 4), 8000, (1, 4)),
            ((), 8000, ()),
        ],
        ids=["one", "equal_parts", "layers", "part_of_a_row", "single_cells", "empty", "no_axes"],
    )
    def test_the_shape(
        self, shape: tuple[int, ...], chunk_bytes: int, expected: tuple[int, ...]
    ) -> None:
        assert get_chunk_shape(shape, item_size=8, chunk_bytes=chunk_bytes) == expected


class TestBuildArrayName:
    """Names work as file names on every system and never collide."""

    def test_unsafe_characters_are_encoded(self) -> None:
        name = build_array_name(("a.b", "c:d/e"), separator=".", taken=())
        assert name == "a%2Eb.c%3Ad%2Fe"

    def test_names_that_differ_by_case_are_told_apart(self) -> None:
        first = build_array_name(("PROD",), separator=".", taken=())
        second = build_array_name(("prod",), separator=".", taken={first.casefold()})
        assert second.casefold() != first.casefold()


class TestOlderLayouts:
    """What was written before layout 3 loads, and new entries can be added to it."""

    @pytest.mark.parametrize("extension", ["h5", "zarr", "json", "yaml"])
    def test_a_model_state_loads(self, extension: str, tmp_path: Path) -> None:
        store = open_old_store(name=f"layout_2_model_state.{extension}", directory=tmp_path)
        expected = BlackOilModelState(
            reservoir=make_reservoir_state(hysteresis=True), wells=make_well_states(), time=30.0
        )
        assert next(store.load(BlackOilModelState)).dump() == expected.dump()
        assert store.entries()[0].meta == {"step": 7}

    @pytest.mark.parametrize("extension", ["h5", "zarr"])
    def test_a_file_can_hold_old_and_new_entries(self, extension: str, tmp_path: Path) -> None:
        store = open_old_store(name=f"layout_2_sample.{extension}", directory=tmp_path)
        added = make_sample(step=1, shape=LARGE_GRID)
        assert store.append(added).idx == 1

        old, new = store.load(Sample)
        regions = dict(old.regions)
        old.regions.clear()  # holds a NaN, which equals nothing
        assert_samples_equal(actual=new, expected=added)
        cells = np.arange(float(np.prod(LARGE_GRID)))
        assert_samples_equal(
            actual=old,
            expected=Sample(
                step=3,
                time=4.5,
                label="héllo",
                note=None,
                pressure=np.sqrt(cells).reshape(LARGE_GRID),
                saturation=np.full(LARGE_GRID, 0.25),
                regions={},
                tags=["a", "b"],
            ),
        )
        assert np.isnan(regions["1"].coefficient)
        expected_profile = np.array([0.0, -0.0, np.nan, np.inf])
        assert regions["1"].profile.tobytes() == expected_profile.tobytes()

    @pytest.mark.parametrize("extension", ["h5", "zarr"])
    def test_one_array_can_be_read(self, extension: str, tmp_path: Path) -> None:
        store: typing.Any = open_old_store(name=f"layout_2_sample.{extension}", directory=tmp_path)
        actual = store.load_array(("pressure",), index=0, selection=(0, 0, slice(0, 3)))
        np.testing.assert_array_equal(actual, np.sqrt(np.arange(3.0)))


class TestNewerLayouts:
    """An entry from a later version of BORES is refused, not misread."""

    def test_the_error_names_the_layout(self, array_store_kind: StoreKind, tmp_path: Path) -> None:
        store = build_store(kind=array_store_kind, directory=tmp_path)
        store.dump([make_sample(step=0)])
        with store(mode="a"):
            store._handle["entry_0000000000"].attrs["_layout"] = 99  # type: ignore[index]
        with pytest.raises(StorageError, match="layout 99"):
            list(store.load(Sample))
