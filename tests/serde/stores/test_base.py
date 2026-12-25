"""Tests for `bores.serde.stores.base`, and the behaviour every store shares."""

import datetime
import os
import stat
import sys
import typing
import uuid
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.errors import DeserializationError, StorageError, ValidationError
from bores.filesystem.files import atomic_write
from bores.serde import Serializable
from bores.serde.stores.base import (
    DataStore,
    StoreSerializable,
    reraise_storage_error,
    resolve_indices,
    validate_path,
)
from bores.serde.stores.factory import open_store
from bores.serde.utils import AnyArray
from bores.types import FloatArray, OneDimension, ThreeDimensions
from tests.serde.factories import LARGE_GRID, Inner, Sample, assert_samples_equal, make_sample
from tests.serde.stores.conftest import StoreKind, build_store


class TestResolveIndices:
    """`resolve_indices` looks entries up in the order the caller asked for them."""

    def test_follows_the_requested_order_and_keeps_repeats(self) -> None:
        available = {0: "a", 1: "b", 2: "c"}
        assert resolve_indices(requested=[2, 0, 2], available=available) == ["c", "a", "c"]

    @pytest.mark.parametrize("unknown", [3, -1])
    def test_an_index_that_does_not_exist_raises_index_error(self, unknown: int) -> None:
        with pytest.raises(IndexError, match=str(unknown)):
            resolve_indices(requested=[0, unknown], available={0: "a", 1: "b", 2: "c"})


class TestAtomicWrite:
    """`atomic_write` leaves either the whole old file or the whole new one."""

    def test_the_new_content_replaces_the_old(self, tmp_path: Path) -> None:
        path = tmp_path / "data.bin"
        path.write_bytes(b"old")
        with atomic_write(path) as file:
            file.write(b"new")
        assert path.read_bytes() == b"new"

    def test_a_failure_keeps_the_old_content_and_leaves_no_temporary_file(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "data.bin"
        path.write_bytes(b"old")
        with pytest.raises(RuntimeError, match="crash"):
            with atomic_write(path) as file:
                file.write(b"half a docum")
                raise RuntimeError("crash mid-write")
        assert path.read_bytes() == b"old"
        assert [entry.name for entry in tmp_path.iterdir()] == ["data.bin"]

    def test_the_permissions_of_the_existing_file_are_kept(self, tmp_path: Path) -> None:
        path = tmp_path / "data.bin"
        path.write_bytes(b"old")
        path.chmod(0o640)
        with atomic_write(path) as file:
            file.write(b"new")
        assert path.stat().st_mode & 0o777 == 0o640

    @pytest.mark.skipif(sys.platform == "win32", reason="permissions and umask are POSIX")
    def test_a_new_file_follows_the_umask(self, tmp_path: Path) -> None:
        previous = os.umask(0o077)
        try:
            with atomic_write(tmp_path / "private.bin") as file:
                file.write(b"new")
        finally:
            os.umask(previous)
        assert (tmp_path / "private.bin").stat().st_mode & 0o777 == 0o600

    @pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need rights on Windows")
    def test_writing_through_a_symbolic_link_changes_the_file_it_points_to(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "target.bin"
        target.write_bytes(b"old")
        link = tmp_path / "link.bin"
        link.symlink_to(target)
        with atomic_write(link) as file:
            file.write(b"new")
        assert link.is_symlink()
        assert target.read_bytes() == b"new"

    def test_a_text_file_can_be_written(self, tmp_path: Path) -> None:
        path = tmp_path / "data.txt"
        with atomic_write(path, mode="w", encoding="utf-8") as file:
            file.write("héllo")
        assert path.read_text(encoding="utf-8") == "héllo"

    @pytest.mark.skipif(sys.platform == "win32", reason="a directory cannot be opened on Windows")
    def test_the_directory_is_synced_so_the_rename_survives_a_power_cut(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        synced_directories: list[int] = []
        real_fsync = os.fsync

        def recording_fsync(descriptor: int) -> None:
            if stat.S_ISDIR(os.fstat(descriptor).st_mode):
                synced_directories.append(descriptor)
            real_fsync(descriptor)

        monkeypatch.setattr(os, "fsync", recording_fsync)
        with atomic_write(tmp_path / "data.bin") as file:
            file.write(b"new")
        assert len(synced_directories) == 1

    @pytest.mark.skipif(sys.platform == "win32", reason="the read-only flag is tested from POSIX")
    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores the mode"
    )
    def test_a_read_only_file_is_refused_on_windows_and_leaves_no_temporary_file(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "data.bin"
        path.write_bytes(b"old")
        path.chmod(0o444)
        with pytest.raises(PermissionError, match="read-only"):
            with atomic_write(path, platform="win32") as file:
                file.write(b"new")
        assert path.read_bytes() == b"old"
        assert [entry.name for entry in tmp_path.iterdir()] == ["data.bin"]

    def test_a_replace_refused_while_a_reader_has_the_file_open_is_tried_again_on_windows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("bores.filesystem.files.OPEN_FILE_DELAYS", (0.0,))
        real_replace = os.replace
        refusals: list[int] = []

        def refusing_once(source: typing.Any, destination: typing.Any) -> None:
            if not refusals:
                refusals.append(1)
                raise PermissionError("in use")
            real_replace(source, destination)

        monkeypatch.setattr(os, "replace", refusing_once)
        path = tmp_path / "data.bin"
        with atomic_write(path, platform="win32") as file:
            file.write(b"new")
        assert path.read_bytes() == b"new"
        assert len(refusals) == 1


class TestReraiseStorageError:
    """`reraise_storage_error` turns unexpected failures into `StorageError`."""

    def test_an_ordinary_error_becomes_a_storage_error_that_names_it(self) -> None:
        @reraise_storage_error
        def fail() -> None:
            raise OSError("disk full")

        with pytest.raises(StorageError, match="OSError: disk full"):
            fail()

    def test_errors_raised_while_a_generator_is_iterated_are_wrapped_too(self) -> None:
        @reraise_storage_error
        def read() -> typing.Iterator[int]:
            yield 1
            raise OSError("unreadable")

        iterator = read()
        assert next(iterator) == 1
        with pytest.raises(StorageError, match="unreadable"):
            next(iterator)

    def test_bores_errors_and_index_errors_keep_their_type(self) -> None:
        @reraise_storage_error
        def broken() -> None:
            raise DeserializationError("bad data")

        @reraise_storage_error
        def missing() -> typing.Iterator[int]:
            raise IndexError("no such entry")
            yield

        with pytest.raises(DeserializationError):
            broken()
        with pytest.raises(IndexError):
            list(missing())


class TestStoreSerializableRead:
    """`read` takes the first entry and releases the store's generator."""

    def test_the_load_generator_is_closed_after_reading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.serde.stores.json import JSONStore

        closed: list[bool] = []

        def tracking_load(*args: typing.Any, **kwargs: typing.Any) -> typing.Iterator[Sample]:
            try:
                yield make_sample(step=0)
                yield make_sample(step=1)
            finally:
                closed.append(True)

        @attrs.define
        class Record(StoreSerializable):
            step: int

        store = JSONStore(tmp_path / "data.json")
        monkeypatch.setattr(store, "load", tracking_load)
        record = Record.read(store)
        assert record is not None and record.step == 0
        assert closed == [True]


class TestEveryStore:
    """Behaviour that `HDF5Store`, `ZarrStore`, `JSONStore` and `YAMLStore` all share."""

    def test_samples_round_trip(self, store: DataStore) -> None:
        samples = [make_sample(step=step, shape=LARGE_GRID) for step in range(3)]
        store.dump(samples)
        loaded = list(store.load(Sample))
        assert len(loaded) == 3
        for actual, expected in zip(loaded, samples, strict=True):
            assert_samples_equal(actual=actual, expected=expected)

    def test_a_dict_keyed_by_numbers_stays_a_dict(self, store: DataStore) -> None:
        # Region numbers ("1", "2", ...) were turned into a list when loading from HDF5.
        store.dump([make_sample(step=1)])
        assert list(next(store.load(Sample)).regions) == ["1", "2"]

    def test_entries_report_the_index_and_the_metadata(self, store: DataStore) -> None:
        store.dump(
            [make_sample(step=step) for step in range(3)], meta=lambda item: {"s": item.step}
        )
        entries = store.entries()
        assert [entry.idx for entry in entries] == [0, 1, 2]
        assert [entry.meta for entry in entries] == [{"s": 0}, {"s": 1}, {"s": 2}]
        assert store.count() == 3
        assert store.max_index() == 2

    def test_a_store_that_was_never_written_is_empty(self, store: DataStore) -> None:
        assert store.entries() == []
        assert list(store.load(Sample)) == []
        assert store.count() == 0
        assert store.max_index() is None
        with pytest.raises(IndexError):
            list(store.load(Sample, indices=[0]))

    def test_reading_does_not_create_the_store(self, store: DataStore, tmp_path: Path) -> None:
        store.entries()
        store.count()
        list(store.load(Sample))
        assert list(tmp_path.iterdir()) == []

    def test_the_first_write_creates_missing_directories(
        self, store_kind: StoreKind, tmp_path: Path
    ) -> None:
        nested = build_store(kind=store_kind, directory=tmp_path / "a" / "b")
        nested.append(make_sample(step=0))
        assert nested.count() == 1

    def test_dump_replaces_what_was_stored(self, store: DataStore) -> None:
        store.dump([make_sample(step=0), make_sample(step=1)])
        store.dump([make_sample(step=9)])
        assert [sample.step for sample in store.load(Sample)] == [9]

    def test_flush_empties_the_store_and_it_stays_usable(self, store: DataStore) -> None:
        store.dump([make_sample(step=0), make_sample(step=1)])
        store.flush()
        assert store.count() == 0
        store.append(make_sample(step=5))
        assert [sample.step for sample in store.load(Sample)] == [5]


def failing_after(count: int) -> typing.Generator[Sample, None, None]:
    """Yields `count` samples, then fails the way a simulation that crashes would."""
    for step in range(count):
        yield make_sample(step=100 + step)
    raise RuntimeError("the source broke")


class TestDumpKeepsTheOldContentUntilTheNewIsComplete:
    """A `dump` that fails, or that reads from the store itself, must not cost the old entries."""

    @pytest.fixture
    def filled(self, store: DataStore) -> DataStore:
        store.dump([make_sample(step=step) for step in range(3)])
        return store

    def test_a_source_that_fails_midway_leaves_the_old_entries(self, filled: DataStore) -> None:
        with pytest.raises(StorageError, match="the source broke"):
            filled.dump(failing_after(1))
        assert [sample.step for sample in filled.load(Sample)] == [0, 1, 2]

    def test_a_validator_that_refuses_leaves_the_old_entries(self, filled: DataStore) -> None:
        def refuse(item: Sample) -> Sample:
            raise ValidationError("not this one")

        with pytest.raises(ValidationError):
            filled.dump([make_sample(step=9)], validator=refuse)
        assert [sample.step for sample in filled.load(Sample)] == [0, 1, 2]

    def test_dumping_what_the_store_loads_keeps_every_entry(self, filled: DataStore) -> None:
        filled.dump(filled.load(Sample))
        assert [sample.step for sample in filled.load(Sample)] == [0, 1, 2]

    def test_a_failed_dump_leaves_no_temporary_files(
        self, filled: DataStore, tmp_path: Path
    ) -> None:
        with pytest.raises(StorageError):
            filled.dump(failing_after(1))
        assert [entry.name for entry in tmp_path.iterdir() if ".partial" in entry.name] == []

    def test_a_failed_dump_inside_an_open_store_leaves_it_usable(self, filled: DataStore) -> None:
        with filled(mode="a"):
            with pytest.raises(StorageError):
                filled.dump(failing_after(1))
            filled.append(make_sample(step=3))
        assert [sample.step for sample in filled.load(Sample)] == [0, 1, 2, 3]


class TestAppend:
    """`append` adds one entry after the ones that are there."""

    def test_the_returned_entry_holds_the_stored_metadata(self, store: DataStore) -> None:
        entry = store.append(make_sample(step=4), meta=lambda item: {"step": item.step})
        assert (entry.idx, entry.meta) == (0, {"step": 4})
        assert store.entries()[0].meta == {"step": 4}

    def test_each_append_without_an_open_store_continues_the_index(self, store: DataStore) -> None:
        assert [store.append(make_sample(step=step)).idx for step in range(3)] == [0, 1, 2]
        assert store.count() == 3

    def test_appends_continue_across_sessions(self, store: DataStore) -> None:
        with store(mode="a"):
            for step in range(3):
                store.append(make_sample(step=step))
        with store(mode="a"):
            store.append(make_sample(step=3))
        assert [sample.step for sample in store.load(Sample)] == [0, 1, 2, 3]

    def test_dump_inside_an_open_store_replaces_and_appending_goes_on(
        self, store: DataStore
    ) -> None:
        with store(mode="a"):
            store.append(make_sample(step=0))
            store.dump([make_sample(step=10), make_sample(step=11)])
            store.append(make_sample(step=12))
        assert [sample.step for sample in store.load(Sample)] == [10, 11, 12]

    def test_flush_inside_an_open_store_empties_it_and_appending_goes_on(
        self, store: DataStore
    ) -> None:
        with store(mode="a"):
            store.append(make_sample(step=0))
            store.flush()
            store.append(make_sample(step=1))
        assert [sample.step for sample in store.load(Sample)] == [1]


class TestReadMode:
    """A store opened with `mode="r"` refuses every change, and keeps its entries."""

    @pytest.mark.parametrize("change", ["append", "dump", "flush"])
    def test_a_change_is_refused_and_nothing_is_lost(self, store: DataStore, change: str) -> None:
        store.dump([make_sample(step=0), make_sample(step=1)])
        with store(mode="r"):
            with pytest.raises(StorageError, match="read mode"):
                if change == "append":
                    store.append(make_sample(step=2))
                elif change == "dump":
                    store.dump([])
                else:
                    store.flush()
        assert [sample.step for sample in store.load(Sample)] == [0, 1]
        store.append(make_sample(step=2))  # the next session is not bound by it
        assert store.count() == 3


class TestLoad:
    """`load` picks entries by index or by metadata and can transform them."""

    def test_indices_are_returned_in_the_order_requested(self, store: DataStore) -> None:
        store.dump([make_sample(step=step) for step in range(5)])
        assert [s.step for s in store.load(Sample, indices=[3, 1, 3])] == [3, 1, 3]

    @pytest.mark.parametrize("unknown", [5, 99, -1])
    def test_an_index_that_does_not_exist_raises_index_error(
        self, store: DataStore, unknown: int
    ) -> None:
        store.dump([make_sample(step=step) for step in range(5)])
        with pytest.raises(IndexError):
            list(store.load(Sample, indices=[0, unknown]))

    def test_a_predicate_selects_by_metadata(self, store: DataStore) -> None:
        store.dump(
            [make_sample(step=step) for step in range(6)], meta=lambda item: {"s": item.step}
        )
        even = list(store.load(Sample, predicate=lambda entry: entry.meta["s"] % 2 == 0))
        assert [sample.step for sample in even] == [0, 2, 4]

    def test_indices_win_over_a_predicate(self, store: DataStore) -> None:
        store.dump([make_sample(step=step) for step in range(4)])
        loaded = list(store.load(Sample, indices=[2], predicate=lambda entry: False))
        assert [sample.step for sample in loaded] == [2]

    def test_a_validator_is_applied_on_the_way_in_and_on_the_way_out(
        self, store: DataStore
    ) -> None:
        def doubled(item: Sample) -> Sample:
            item.step *= 2
            return item

        store.dump([make_sample(step=1)], validator=doubled)
        assert next(store.load(Sample)).step == 2
        assert next(store.load(Sample, validator=doubled)).step == 4


class TestContextManager:
    """`with store(mode=...)` opens the store once for a run of calls."""

    def test_nesting_leaves_the_outer_session_open(self, store: DataStore) -> None:
        with store(mode="a"):
            with store(mode="a"):
                store.append(make_sample(step=0))
            assert store._handle is not None  # the inner exit must not close the outer session
            store.append(make_sample(step=1))
        assert store._handle is None
        assert store.count() == 2


@attrs.define
class Reserved(Serializable):
    """Fields named like attributes the stores keep for themselves."""

    count: int
    version: str
    values: FloatArray[OneDimension]


@attrs.define
class ArrayContainers(Serializable):
    big_list: list[FloatArray[OneDimension]]
    named: dict[str, FloatArray[OneDimension]]
    nested: list[Inner]


@attrs.define
class Field(Serializable):
    values: AnyArray


class TestArrays:
    """Arrays come back with the dtype, shape and bits they went in with."""

    def test_fields_named_like_internal_attributes_survive(self, store: DataStore) -> None:
        item = Reserved(count=7, version="v3", values=np.arange(10.0))
        store.dump([item])
        loaded = next(store.load(Reserved))
        assert (loaded.count, loaded.version) == (7, "v3")
        np.testing.assert_array_equal(loaded.values, item.values)

    def test_arrays_inside_lists_and_dicts_round_trip(self, store: DataStore) -> None:
        rng = np.random.default_rng(3)
        item = ArrayContainers(
            big_list=[rng.random(5000), rng.random(9)],
            named={"p": rng.random(6000), "q": np.zeros(7000)},
            nested=[Inner(coefficient=float(i), profile=rng.random(5000)) for i in range(3)],
        )
        store.dump([item])
        loaded = next(store.load(ArrayContainers))
        for actual, expected in zip(loaded.big_list, item.big_list, strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert set(loaded.named) == {"p", "q"}
        for key, expected in item.named.items():
            np.testing.assert_array_equal(loaded.named[key], expected)
        assert [inner.coefficient for inner in loaded.nested] == [0.0, 1.0, 2.0]
        for actual_inner, expected_inner in zip(loaded.nested, item.nested, strict=True):
            np.testing.assert_array_equal(actual_inner.profile, expected_inner.profile)

    @pytest.mark.parametrize(
        "make_array",
        [
            lambda rng: rng.random((30, 30, 10)).astype(np.float32),
            lambda rng: rng.random((30, 30, 10)).astype(np.float16),
            lambda rng: rng.integers(-5, 5, size=(30, 30, 10)),
            lambda rng: rng.random((30, 30, 10)) > 0.5,
            lambda rng: rng.random((30, 30, 10)).astype(">f8"),
            lambda rng: rng.random((10, 30, 30)).transpose(2, 1, 0),
            lambda rng: np.asfortranarray(rng.random((30, 30, 10))),
        ],
        ids=["float32", "float16", "int64", "bool", "big_endian", "transposed", "fortran"],
    )
    def test_dtype_shape_and_values_are_kept(
        self,
        store: DataStore,
        make_array: typing.Callable[[np.random.Generator], AnyArray],
    ) -> None:
        array = make_array(np.random.default_rng(5))
        store.dump([Field(values=array)])
        loaded = next(store.load(Field)).values
        assert loaded.dtype == array.dtype
        assert loaded.shape == array.shape
        np.testing.assert_array_equal(loaded, array)

    @pytest.mark.parametrize(
        "make_array",
        [
            lambda rng: np.where(rng.random((40, 40, 10)) < 0.02, 1.5, np.nan),
            lambda rng: np.broadcast_to(rng.random(10), (40, 40, 10)).copy(),
            lambda rng: np.full((40, 40, 10), np.inf),
            lambda rng: np.zeros((40, 40, 10)),
            lambda rng: np.where(rng.random((40, 40, 10)) < 0.5, -0.0, 0.0),
            lambda rng: rng.choice([np.nan, np.inf, -np.inf, -0.0, 1.0], size=(40, 40, 10)),
            lambda rng: rng.random((40, 40, 10, 2))[..., 0],
            lambda rng: np.append(np.zeros(9999), -0.0),
            lambda rng: np.empty((0, 3)),
            lambda rng: np.array(-0.0),
        ],
        ids=[
            "nan_masked",
            "layered",
            "infinite",
            "zero",
            "signed_zeros",
            "special_values",
            "not_contiguous",
            "one_signed_zero",
            "empty",
            "no_axes",
        ],
    )
    def test_arrays_are_bit_exact(
        self,
        store: DataStore,
        make_array: typing.Callable[[np.random.Generator], FloatArray[ThreeDimensions]],
    ) -> None:
        array = make_array(np.random.default_rng(8))
        store.dump([Field(values=array)])
        loaded = next(store.load(Field)).values
        assert loaded.shape == array.shape
        assert loaded.tobytes() == array.tobytes()


@attrs.define
class AwkwardValues(Serializable):
    """Values that JSON, HDF5 attributes or Zarr attributes each lose or refuse."""

    ratio: float
    nonfinite: list[float]
    optionals: list[float | None]
    by_number: dict[int, str]
    blob: bytes
    inners: list[Inner]
    extras: dict[str, typing.Any]


def make_awkward_values() -> AwkwardValues:
    return AwkwardValues(
        ratio=float("nan"),
        nonfinite=[1.0, float("inf"), float("-inf"), float("nan")],
        optionals=[0.5, None, 2.5],
        by_number={1: "one", 2: "two"},
        blob=b"\x00\xffbytes",
        inners=[Inner(coefficient=float("nan"), profile=np.arange(3.0))],
        extras={"k": [1, 2], "n": None},
    )


class TestValuesRoundTrip:
    """What a store cannot hold natively is tagged, so it comes back exactly."""

    def test_non_finite_floats_survive(self, store: DataStore) -> None:
        store.dump([make_awkward_values()])
        loaded = next(store.load(AwkwardValues))
        assert np.isnan(loaded.ratio)
        assert loaded.nonfinite[:3] == [1.0, float("inf"), float("-inf")]
        assert np.isnan(loaded.nonfinite[3])
        assert np.isnan(loaded.inners[0].coefficient)

    def test_optionals_and_integer_keys_survive(self, store: DataStore) -> None:
        store.dump([make_awkward_values()])
        loaded = next(store.load(AwkwardValues))
        assert loaded.optionals == [0.5, None, 2.5]
        assert loaded.by_number == {1: "one", 2: "two"}

    def test_bytes_survive(self, store: DataStore) -> None:
        store.dump([make_awkward_values()])
        assert next(store.load(AwkwardValues)).blob == b"\x00\xffbytes"

    def test_a_list_in_an_untyped_container_stays_a_list(self, store: DataStore) -> None:
        store.dump([make_awkward_values()])
        loaded = next(store.load(AwkwardValues))
        assert loaded.extras == {"k": [1, 2], "n": None}
        assert isinstance(loaded.extras["k"], list)


@attrs.define
class Untyped(Serializable):
    """Values with no declared type, which a store has to describe by itself."""

    extras: dict[str, typing.Any]


class TestUntypedValues:
    """What is in an untyped container comes back as what it was, whatever it looks like."""

    @pytest.mark.parametrize(
        "extras",
        [
            {"oil/water": 1.0, "a.b": {"c:d": 2}, "": 3},
            {"__nonfinite__": "nan"},
            {"large": 2**70, "negative": -(2**63), "point": complex(-0.0, 2.5)},
            {"inner": {"__dataset__": "pressure"}, "list": [{"__bytes__": "AA=="}]},
        ],
        ids=["separators", "like_a_tag", "wide_numbers", "nested_like_a_tag"],
    )
    def test_keys_and_numbers_survive(
        self, store: DataStore, extras: dict[str, typing.Any]
    ) -> None:
        store.dump([Untyped(extras=extras)])
        assert next(store.load(Untyped)).extras == extras

    @pytest.mark.parametrize("value", [datetime.date(2020, 1, 1), uuid.UUID(int=1), {1, 2}])
    def test_what_would_load_as_something_else_is_refused(
        self, array_store: DataStore, value: typing.Any
    ) -> None:
        with pytest.raises(StorageError, match=r"extras\.inner"):
            array_store.dump([Untyped(extras={"inner": value})])

    @pytest.mark.parametrize("size", [3, 5000], ids=["small", "large"])
    def test_arrays_stay_arrays_whatever_their_keys(
        self, array_store: DataStore, size: int
    ) -> None:
        keys = ("a/b", "a.b", "A.b", "a%2Eb", "..", "_document", "WBHP:PROD1")
        extras = {key: np.sqrt(np.arange(size) + i) for i, key in enumerate(keys)}
        array_store.dump([Untyped(extras=extras)])
        loaded = next(array_store.load(Untyped)).extras
        assert list(loaded) == list(extras)
        for key, expected in extras.items():
            np.testing.assert_array_equal(loaded[key], expected)


class TestLoadArray:
    """One array of an entry can be read by itself, whole or in part."""

    @pytest.mark.parametrize(
        ("path", "selection"),
        [
            (("pressure",), ()),
            (("pressure",), (slice(None), 3, slice(2, 5))),
            (("saturation",), (0,)),
            (("regions", "2", "profile"), slice(1, 4)),
        ],
        ids=["whole", "part_of_a_dataset", "part_of_a_uniform_array", "nested"],
    )
    def test_the_selected_cells_are_returned(
        self,
        array_store: DataStore,
        path: tuple[str, ...],
        selection: typing.Any,
    ) -> None:
        samples = [make_sample(step=step, shape=LARGE_GRID) for step in range(2)]
        array_store.dump(samples)
        expected: typing.Any = samples[1]
        for key in path:
            expected = expected[key] if isinstance(expected, dict) else getattr(expected, key)
        actual = array_store.load_array(path, index=1, selection=selection)  # type: ignore[attr-defined]
        np.testing.assert_array_equal(actual, expected[selection])

    def test_what_is_not_there_is_an_error(self, array_store: DataStore) -> None:
        array_store.dump([make_sample(step=0)])
        with pytest.raises(StorageError, match=r"regions\.9"):
            array_store.load_array(("regions", "9", "profile"), index=0)  # type: ignore[attr-defined]
        with pytest.raises(StorageError, match="not an array"):
            array_store.load_array(("label",), index=0)  # type: ignore[attr-defined]
        with pytest.raises(IndexError):
            array_store.load_array(("pressure",), index=1)  # type: ignore[attr-defined]


@attrs.define
class ManyArrays(Serializable):
    """A list of large arrays, which must stay compressed datasets in the array stores."""

    layers: list[FloatArray[ThreeDimensions]]


class TestArraysInListsKeepTheirCompression:
    """An array inside a list is as native, and as compressed, as one in a field."""

    def test_the_arrays_round_trip(self, array_store: DataStore) -> None:
        layers = [np.random.default_rng(i).random(LARGE_GRID) for i in range(3)]
        array_store.dump([ManyArrays(layers=layers)])
        loaded = next(array_store.load(ManyArrays))
        for actual, expected in zip(loaded.layers, layers, strict=True):
            np.testing.assert_array_equal(actual, expected)

    def test_an_array_with_few_distinct_values_in_a_list_is_smaller_than_its_data(
        self, tmp_path: Path
    ) -> None:
        layers = [np.round(np.random.default_rng(i).random(LARGE_GRID), 1) for i in range(4)]
        sizes = {}
        for kind in ("hdf5", "zarr"):
            directory = tmp_path / kind
            directory.mkdir()
            store = build_store(kind=kind, directory=directory, native_array_min_size=1)
            store.dump([ManyArrays(layers=layers)])
            total = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
            sizes[kind] = total
        raw = sum(layer.nbytes for layer in layers)
        assert all(size < raw * 0.6 for size in sizes.values()), sizes


@attrs.define
class Document(StoreSerializable):
    """A `StoreSerializable` that is saved to files."""

    title: str
    values: FloatArray[OneDimension]


class TestFiles:
    """`to_file` and `from_file` pick the backend from the extension."""

    @pytest.mark.parametrize("extension", [".h5", ".zarr", ".json", ".yaml"])
    def test_a_document_round_trips_through_any_extension(
        self, tmp_path: Path, extension: str
    ) -> None:
        document = Document(title="run", values=np.arange(5.0))
        document.to_file(tmp_path / f"doc{extension}")
        loaded = Document.from_file(tmp_path / f"doc{extension}")
        assert loaded is not None
        assert loaded.title == "run"
        np.testing.assert_array_equal(loaded.values, document.values)

    @pytest.mark.parametrize("extension", [".h5", ".zarr", ".json", ".yaml"])
    def test_a_file_that_does_not_exist_is_an_error(self, tmp_path: Path, extension: str) -> None:
        with pytest.raises(StorageError, match="typo"):
            Document.from_file(tmp_path / f"typo{extension}")
        assert list(tmp_path.iterdir()) == []

    def test_an_unknown_extension_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="extension"):
            open_store(tmp_path / "doc.pkl")

    def test_store_options_reach_the_backend(self, tmp_path: Path) -> None:
        store = open_store(tmp_path / "doc.h5", compression="lzf")
        assert store.compression == "lzf"

    def test_an_option_the_backend_does_not_have_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="compressor"):
            open_store(tmp_path / "doc.h5", compressor="lz4")


class TestValidatePathOnWindows:
    """Names and lengths that Windows refuses are explained before anything is written."""

    @pytest.mark.parametrize("name", ["aux.h5", "NUL.json", "con.zarr"])
    def test_a_device_name_is_refused(self, name: str) -> None:
        with pytest.raises(StorageError, match="device on Windows"):
            validate_path(f"/data/{name}", platform="win32")

    def test_a_device_name_is_fine_elsewhere(self) -> None:
        assert validate_path("/data/aux.h5", platform="linux").name == "aux.h5"

    def test_a_path_too_long_for_windows_is_refused_with_its_length(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "bores.filesystem.names.are_long_paths_enabled", lambda *, platform: False
        )
        with pytest.raises(StorageError, match="characters, and Windows allows 259"):
            validate_path("/" + "a" * 250 + "/data.h5", platform="win32")
