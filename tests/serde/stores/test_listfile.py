"""Tests for `bores.serde.stores._listfile`, through the JSON and YAML stores built on it."""

import os
import typing
from pathlib import Path

import attrs
import pytest

from bores.errors import StorageError, UnsafeDataError
from bores.filesystem.files import atomic_write
from bores.serde import Serializable
from bores.serde.limits import load_limits
from bores.serde.stores._listfile import ListFileStore
from bores.serde.stores.json import JSONStore
from bores.serde.stores.yaml import YAMLStore
from tests.serde.factories import Sample, make_sample

FILE_STORES: dict[str, typing.Callable[[Path], ListFileStore]] = {
    "json": lambda directory: JSONStore(directory / "data.json"),
    "yaml": lambda directory: YAMLStore(directory / "data.yaml"),
}


@attrs.define
class Anything(Serializable):
    """Holds a value of any type, some of which no file format can store."""

    value: typing.Any


@pytest.fixture(params=list(FILE_STORES))
def file_store(request: pytest.FixtureRequest, tmp_path: Path) -> ListFileStore:
    return FILE_STORES[request.param](tmp_path)


class TestOpenSession:
    """While the store is open the entries live in memory and the file is written on close."""

    def test_nothing_reaches_the_file_until_the_session_ends(
        self, file_store: ListFileStore
    ) -> None:
        file_store.dump([make_sample(step=0)])
        before = file_store.filepath.read_bytes()
        with file_store(mode="a"):
            file_store.append(make_sample(step=1))
            file_store.append(make_sample(step=2))
            assert file_store.count() == 3  # visible to this store...
            assert file_store.filepath.read_bytes() == before  # ...but not on disk yet
        assert [sample.step for sample in file_store.load(Sample)] == [0, 1, 2]

    def test_opening_in_write_mode_discards_the_existing_entries(
        self, file_store: ListFileStore
    ) -> None:
        file_store.dump([make_sample(step=0), make_sample(step=1)])
        with file_store(mode="w"):
            file_store.append(make_sample(step=7))
        assert [sample.step for sample in file_store.load(Sample)] == [7]

    def test_an_inner_session_does_not_write_the_file_early(
        self, file_store: ListFileStore
    ) -> None:
        with file_store(mode="a"):
            with file_store(mode="a"):
                file_store.append(make_sample(step=0))
            assert not file_store.filepath.exists()
        assert file_store.count() == 1


class TestValueThatCannotBeStored:
    """The append of such a value fails there, where the caller can react, and costs nothing else."""

    def test_the_good_entries_of_the_session_are_written(self, file_store: ListFileStore) -> None:
        with file_store(mode="a"):
            file_store.append(Anything(value=1))
            with pytest.raises(StorageError, match="cannot be stored"):
                file_store.append(Anything(value=object()))
            file_store.append(Anything(value=3))
        assert [entry.value for entry in file_store.load(Anything)] == [1, 3]

    def test_a_dump_inside_a_session_is_refused_whole(self, file_store: ListFileStore) -> None:
        with file_store(mode="a"):
            file_store.append(Anything(value=1))
            with pytest.raises(StorageError, match="cannot be stored"):
                file_store.dump([Anything(value=2), Anything(value=object())])
        assert [entry.value for entry in file_store.load(Anything)] == [1]


class TestReadMode:
    """A store opened to be read leaves its file alone."""

    def test_the_file_is_not_written_on_close(self, file_store: ListFileStore) -> None:
        file_store.dump([make_sample(step=0)])
        before = file_store.filepath.stat()
        with file_store(mode="r"):
            assert file_store.count() == 1
        after = file_store.filepath.stat()
        assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


class TestAppendWithoutASession:
    """Without an open session every append reads and rewrites the file."""

    def test_entries_accumulate_with_consecutive_indices(self, file_store: ListFileStore) -> None:
        first = file_store.append(make_sample(step=0))
        second = file_store.append(make_sample(step=1))
        assert (first.idx, second.idx) == (0, 1)
        assert [sample.step for sample in file_store.load(Sample)] == [0, 1]


class TestEntriesOfLargeArrays:
    """Reading the entries of a file does not have to decode the arrays in it."""

    def test_entries_work_for_entries_that_hold_arrays(self, file_store: ListFileStore) -> None:
        file_store.dump([make_sample(step=step, shape=(20, 20, 12)) for step in range(3)])
        assert [entry.idx for entry in file_store.entries()] == [0, 1, 2]


class TestDamagedFile:
    """A file that cannot be read is reported as a `StorageError`."""

    def test_garbage_is_a_storage_error_when_loading_and_listing(
        self, file_store: ListFileStore
    ) -> None:
        file_store.dump([make_sample(step=0)])
        file_store.filepath.write_text("{ definitely: [not valid")
        with pytest.raises(StorageError):
            list(file_store.load(Sample))
        with pytest.raises(StorageError):
            file_store.entries()

    def test_a_document_that_is_not_a_list_is_rejected(self, file_store: ListFileStore) -> None:
        file_store.filepath.write_text(
            '{"not": "a list"}' if file_store.filepath.suffix == ".json" else "not: a list"
        )
        with pytest.raises(StorageError, match="list of entries"):
            file_store.entries()


class TestFailedWrite:
    """A write that fails halfway leaves the previous file as it was."""

    def test_the_old_file_survives_and_no_temporary_file_is_left(
        self, file_store: ListFileStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        file_store.dump([make_sample(step=0)])
        before = file_store.filepath.read_bytes()

        def crash_halfway(self: ListFileStore, items: list[typing.Any]) -> None:
            with atomic_write(self.filepath) as file:
                file.write(b"half a documen")
                raise RuntimeError("crash mid-write")

        monkeypatch.setattr(type(file_store), "_write_items", crash_halfway)
        with pytest.raises(StorageError):
            file_store.dump([make_sample(step=5), make_sample(step=6)])
        assert file_store.filepath.read_bytes() == before
        # Only the store and the file that holds its writer claim are left
        assert sorted(path.name for path in file_store.filepath.parent.iterdir()) == sorted([
            file_store.filepath.name,
            f".{file_store.filepath.name}.writer",
        ])


class TestCloseAfterAFailedWrite:
    """A session whose final write failed still holds its entries, so closing again can save them."""

    def test_closing_again_after_a_failed_write_saves_the_entries(
        self, file_store: ListFileStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_write = type(file_store)._write_items
        calls = {"count": 0}

        def fail_once(self: ListFileStore, items: list[typing.Any]) -> None:
            calls["count"] += 1
            if calls["count"] == 1:
                raise OSError("disk full")
            real_write(self, items)

        monkeypatch.setattr(type(file_store), "_write_items", fail_once)
        file_store.open(mode="w")
        file_store.append(make_sample(step=3))
        with pytest.raises(StorageError):
            file_store.close()
        file_store.close()
        assert [sample.step for sample in file_store.load(Sample)] == [3]


class TestReadLimit:
    """A file is read whole, so one that is over the limit in force or is no regular file is refused."""

    @pytest.fixture(params=list(FILE_STORES))
    def store_path(self, request: pytest.FixtureRequest, tmp_path: Path) -> tuple[Path, str]:
        extension = "json" if request.param == "json" else "yaml"
        return tmp_path / f"data.{extension}", request.param

    def test_a_file_over_the_entry_limit_is_refused_unread(
        self, store_path: tuple[Path, str]
    ) -> None:
        path, name = store_path
        store = FILE_STORES[name](path.parent)
        store.dump([make_sample(step=0)])
        with load_limits(entry_bytes=10), pytest.raises(UnsafeDataError, match="limit"):
            list(store.load(Sample))

    def test_opening_a_file_over_the_limit_fails_as_a_storage_error(
        self, store_path: tuple[Path, str]
    ) -> None:
        path, name = store_path
        store = FILE_STORES[name](path.parent)
        store.dump([make_sample(step=0)])
        with load_limits(entry_bytes=10), pytest.raises(StorageError, match="limit"):
            store.open(mode="r")

    def test_a_file_within_the_limit_is_read(self, store_path: tuple[Path, str]) -> None:
        path, name = store_path
        store = FILE_STORES[name](path.parent)
        store.dump([make_sample(step=0)])
        size = path.stat().st_size
        with load_limits(entry_bytes=size):
            assert [item.step for item in store.load(Sample)] == [0]

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
    def test_a_pipe_in_place_of_the_file_is_refused_without_waiting(
        self, store_path: tuple[Path, str]
    ) -> None:
        path, name = store_path
        store = FILE_STORES[name](path.parent)
        os.mkfifo(path)
        with pytest.raises(UnsafeDataError, match="regular file"):
            list(store.load(Sample))
