"""Tests for the writer claim of the stores (`bores.filesystem.locks` under it): one writer at a time, any number of readers."""

import subprocess
import sys
import textwrap
import threading
import typing
from pathlib import Path

import pytest

from bores.errors import StorageError
from bores.serde.stores.factory import open_store
from tests.serde.factories import Sample, make_sample

EXTENSIONS = [".h5", ".zarr", ".json", ".yaml"]

HOLDER = textwrap.dedent(
    """
    import sys
    from bores.serde.stores.factory import open_store
    from tests.serde.factories import make_sample

    store = open_store(sys.argv[1])
    with store(mode="a"):
        store.append(make_sample(step=0))
        print("ready", flush=True)
        sys.stdin.readline()
    """
)

APPENDER = textwrap.dedent(
    """
    import sys
    from bores.serde.stores.factory import open_store
    from tests.serde.factories import make_sample

    store = open_store(sys.argv[1])
    for step in range(int(sys.argv[2])):
        store.append(make_sample(step=step))
    """
)


def start_holder(path: Path) -> subprocess.Popen[str]:
    """A process that has the store open for writing and keeps it until its input is closed."""
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=Path(__file__).parents[3],
    )
    assert typing.cast(typing.IO[str], holder.stdout).readline().strip() == "ready"
    return holder


class TestOneWriter:
    """A second writer is refused, with the process that holds the store named."""

    @pytest.mark.parametrize("extension", EXTENSIONS)
    def test_opening_a_store_another_process_writes_is_refused(
        self, tmp_path: Path, extension: str
    ) -> None:
        path = tmp_path / f"data{extension}"
        holder = start_holder(path)
        try:
            with pytest.raises(StorageError, match=f"process {holder.pid}"):
                open_store(path).open(mode="a")
        finally:
            holder.kill()
            holder.wait()

    @pytest.mark.parametrize("extension", EXTENSIONS)
    def test_a_write_waits_for_the_writer_and_gives_up(
        self, tmp_path: Path, extension: str
    ) -> None:
        path = tmp_path / f"data{extension}"
        holder = start_holder(path)
        try:
            store = open_store(path, writer_wait=0.05)
            with pytest.raises(StorageError, match="one writer at a time"):
                store.append(make_sample(step=1))
            with pytest.raises(StorageError, match="one writer at a time"):
                store.dump([make_sample(step=1)])
        finally:
            holder.kill()
            holder.wait()

    @pytest.mark.parametrize("extension", EXTENSIONS)
    def test_a_killed_writer_does_not_block_the_store(
        self, tmp_path: Path, extension: str
    ) -> None:
        path = tmp_path / f"data{extension}"
        holder = start_holder(path)
        holder.kill()
        holder.wait()
        store = open_store(path)
        with store(mode="a"):
            store.append(make_sample(step=1))
        assert store.count() >= 1

    @pytest.mark.parametrize("extension", EXTENSIONS)
    def test_two_store_objects_of_one_process_exclude_each_other(
        self, tmp_path: Path, extension: str
    ) -> None:
        first = open_store(tmp_path / f"data{extension}")
        second = open_store(tmp_path / f"data{extension}")
        with first(mode="a"):
            with pytest.raises(StorageError, match="one writer at a time"):
                second.open(mode="a")
        with second(mode="a"):
            pass


class TestManyReaders:
    """A reader needs no claim and sees the entries the writer has finished."""

    @pytest.mark.parametrize("extension", [".zarr", ".json", ".yaml"])
    def test_a_reader_loads_while_a_writer_has_the_store_open(
        self, tmp_path: Path, extension: str
    ) -> None:
        path = tmp_path / f"data{extension}"
        holder = start_holder(path)
        try:
            if extension != ".zarr":
                # A list file is written when the session ends, so there is nothing to read yet
                assert open_store(path).count() == 0
            else:
                reader = open_store(path)
                with reader(mode="r"):
                    assert [sample.step for sample in reader.load(Sample)] == [0]
        finally:
            holder.kill()
            holder.wait()

    def test_an_hdf5_reader_is_told_why_it_cannot_read(self, tmp_path: Path) -> None:
        path = tmp_path / "data.h5"
        holder = start_holder(path)
        try:
            with pytest.raises(StorageError, match="Zarr"):
                open_store(path).count()
        finally:
            holder.kill()
            holder.wait()


class TestWritersTakingTurns:
    """Writes of stores that are not open wait for each other, so no entry is lost."""

    @pytest.mark.parametrize("extension", EXTENSIONS)
    def test_two_processes_appending_lose_nothing(self, tmp_path: Path, extension: str) -> None:
        path = tmp_path / f"data{extension}"
        processes = [
            subprocess.Popen(
                [sys.executable, "-c", APPENDER, str(path), "15"], cwd=Path(__file__).parents[3]
            )
            for _ in range(2)
        ]
        assert [process.wait(timeout=120) for process in processes] == [0, 0]
        store = open_store(path)
        assert store.count() == 30
        assert sorted(entry.idx for entry in store.entries()) == list(range(30))

    @pytest.mark.parametrize("extension", EXTENSIONS)
    def test_two_threads_sharing_one_store_lose_nothing(
        self, tmp_path: Path, extension: str
    ) -> None:
        store = open_store(tmp_path / f"data{extension}")
        errors: list[BaseException] = []

        def append_ten() -> None:
            try:
                for step in range(10):
                    store.append(make_sample(step=step))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=append_ten) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        assert errors == []
        assert store.count() == 20


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need privileges on Windows")
class TestStoreReachedThroughASymbolicLink:
    """A store has one writer whichever name it is opened by."""

    @pytest.mark.parametrize("extension", EXTENSIONS)
    def test_a_second_writer_by_the_link_is_refused(self, tmp_path: Path, extension: str) -> None:
        real = tmp_path / f"real{extension}"
        link = tmp_path / f"link{extension}"
        link.symlink_to(real)
        first = open_store(real)
        first.open(mode="a")
        try:
            with pytest.raises(StorageError, match="one writer at a time"):
                open_store(link).open(mode="a")
        finally:
            first.close()
