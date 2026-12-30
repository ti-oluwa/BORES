"""Tests for `bores.serde.stores.zarr`."""

import base64
import json
import logging
import os
import pickle
import shutil
import typing
import zipfile
from pathlib import Path

import attrs
import numpy as np
import pytest
import zarr
from numcodecs import LZMA, Pickle, Shuffle, blosc

from bores.errors import StorageError, UnsafeDataError, ValidationError
from bores.serde import Serializable, limits
from bores.serde.stores import zarr as zarr_store
from bores.serde.stores._zarr_metadata import SAFE_CODECS, CheckedStore
from bores.serde.stores.zarr import ZarrStore
from bores.types import FloatArray, OneDimension, TwoDimensions
from tests.serde.factories import LARGE_GRID, Sample, assert_samples_equal, make_sample

DATA_DIR = Path(__file__).parent / "data"
"""Files that the version of the stores before layout 3 wrote."""


@pytest.fixture
def store(tmp_path: Path) -> ZarrStore:
    return ZarrStore(tmp_path / "data.zarr")


def _entry(store: ZarrStore, index: int = 0) -> zarr.Group:
    return zarr.open_group(str(store.store), mode="a")[f"entry_{index:010d}"]


class TestArrays:
    """Dense arrays become zarr arrays, other arrays stay compact."""

    def test_a_large_dense_array_is_a_zarr_array(self, store: ZarrStore) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        assert _entry(store)["pressure"].shape == LARGE_GRID

    def test_an_array_smaller_than_a_chunk_takes_two_files(self, store: ZarrStore) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        assert len(list((store.store / "entry_0000000000" / "pressure").iterdir())) == 2

    @pytest.mark.parametrize(
        "options",
        [
            {"compressor": "lz4", "shuffle": "bit"},
            {"compressor": "zlib", "shuffle": "none", "compression_level": 3},
            {"compressor": LZMA(preset=1)},
            {"compressor": None},
            {"compression_threads": 2, "chunk_bytes": 4096},
        ],
        ids=["lz4_bit", "zlib_none", "numcodecs", "none", "threads"],
    )
    def test_every_compression_option_round_trips(
        self, tmp_path: Path, options: dict[str, typing.Any]
    ) -> None:
        store = ZarrStore(tmp_path / "data.zarr", **options)
        sample = make_sample(step=0, shape=LARGE_GRID)
        store.dump([sample])
        assert_samples_equal(actual=next(store.load(Sample)), expected=sample)

    def test_the_threads_of_blosc_are_restored(self, tmp_path: Path) -> None:
        previous = blosc.set_nthreads(3)
        try:
            store = ZarrStore(tmp_path / "data.zarr", compression_threads=1)
            store.dump([make_sample(step=0, shape=LARGE_GRID)])
            list(store.load(Sample))
            assert blosc.get_nthreads() == 3
        finally:
            blosc.set_nthreads(previous)

    def test_an_unknown_shuffle_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="shuffle"):
            ZarrStore(tmp_path / "data.zarr", shuffle="bits")  # type: ignore[arg-type]

    def test_a_zip_file_can_hold_the_store(self, tmp_path: Path) -> None:
        archive = zarr.ZipStore(str(tmp_path / "data.zip"), mode="w")
        writer = ZarrStore(archive)
        with writer(mode="a"):
            for step in range(2):
                writer.append(make_sample(step=step, shape=LARGE_GRID))
        archive.close()
        reader = ZarrStore(zarr.ZipStore(str(tmp_path / "data.zip"), mode="r"))
        assert [sample.step for sample in reader.load(Sample)] == [0, 1]

    def test_a_uniform_array_keeps_its_compact_encoding(self, store: ZarrStore) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        assert "saturation" not in set(_entry(store).array_keys())

    def test_the_base64_format_can_be_kept(self, tmp_path: Path) -> None:
        store = ZarrStore(tmp_path / "data.zarr", native_arrays=False)
        sample = make_sample(step=0, shape=LARGE_GRID)
        store.dump([sample])
        assert_samples_equal(actual=next(store.load(Sample)), expected=sample)
        assert "pressure" not in set(_entry(store).array_keys())

    def test_chunks_of_another_rank_are_ignored(self, tmp_path: Path) -> None:
        @attrs.define
        class Flat(Serializable):
            values: FloatArray[OneDimension]

        store = ZarrStore(tmp_path / "data.zarr", chunks=(10, 10, 10))
        flat = np.random.default_rng(2).random(5000)  # rank 1, the chunk shape has rank 3
        store.dump([Flat(values=flat)])
        np.testing.assert_array_equal(next(store.load(Flat)).values, flat)


class TestEntryMetadata:
    """Listing entries must not have to read their data."""

    def test_the_attributes_of_an_entry_stay_small_however_much_data_it_holds(
        self, store: ZarrStore
    ) -> None:
        store.dump([make_sample(step=0, shape=(60, 60, 30))], meta=lambda item: {"s": item.step})
        assert (store.store / "entry_0000000000" / ".zattrs").stat().st_size < 1024

    def test_entries_report_the_metadata(self, store: ZarrStore) -> None:
        store.dump(
            [make_sample(step=step) for step in range(3)], meta=lambda item: {"s": item.step}
        )
        assert [entry.meta for entry in store.entries()] == [{"s": 0}, {"s": 1}, {"s": 2}]


class TestCrashRecovery:
    """A store that died mid-run keeps every entry it had finished."""

    def test_finished_entries_survive_and_new_ones_do_not_overwrite_them(
        self, tmp_path: Path
    ) -> None:
        import shutil

        live = ZarrStore(tmp_path / "live.zarr")
        live.open(mode="a")
        for step in range(3):
            live.append(make_sample(step=step))
        shutil.copytree(tmp_path / "live.zarr", tmp_path / "crashed.zarr")  # what a kill leaves
        live.close()

        crashed = ZarrStore(tmp_path / "crashed.zarr")
        assert [entry.idx for entry in crashed.entries()] == [0, 1, 2]
        assert crashed.append(make_sample(step=99)).idx == 3
        assert [sample.step for sample in crashed.load(Sample)] == [0, 1, 2, 99]

    def test_a_half_written_entry_is_ignored_and_then_rewritten(self, store: ZarrStore) -> None:
        store.dump([make_sample(step=step) for step in range(3)])
        del _entry(store, index=2).attrs["_index"]  # data written, entry never committed

        assert [entry.idx for entry in store.entries()] == [0, 1]
        assert [sample.step for sample in store.load(Sample)] == [0, 1]
        with pytest.raises(IndexError):
            list(store.load(Sample, indices=[2]))

        assert store.append(make_sample(step=7)).idx == 2
        assert [sample.step for sample in store.load(Sample)] == [0, 1, 7]

    def test_a_rewritten_entry_does_not_keep_what_the_crash_left_in_it(
        self, store: ZarrStore
    ) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        entry = _entry(store)
        del entry.attrs["_index"]
        entry.create_dataset("stale_leftover", data=np.arange(3))

        store.append(make_sample(step=1))
        assert "stale_leftover" not in set(_entry(store).array_keys())
        assert next(store.load(Sample)).step == 1


def _legacy_array_attributes(array: FloatArray[OneDimension]) -> dict[str, typing.Any]:
    return {
        "__ndarray__": True,
        "dtype": array.dtype.str,
        "encoding": "dense",
        "data": base64.b64encode(array.tobytes()).decode(),
    }


class TestEntriesWrittenBeforeLayout2:
    """Stores written before layout 2 still load, with the rules they were written under."""

    def test_arrays_flattened_into_the_entry_group_load(self, tmp_path: Path) -> None:
        @attrs.define
        class Legacy(Serializable):
            step: int
            values: FloatArray[TwoDimensions]

        values = np.arange(12.0).reshape(3, 4)
        path = tmp_path / "legacy.zarr"
        root = zarr.open_group(str(path), mode="w", zarr_version=2)
        entry = root.create_group("entry_0000000000")
        # Fields sat directly in the entry group, with the names of nested keys joined by an arrow
        scalars: dict[str, typing.Any] = {"step": 4}
        for name, value in _legacy_array_attributes(values.reshape(-1)).items():
            scalars[f"values\u2192{name}"] = value
        entry.create_dataset("values\u2192shape", data=np.array(values.shape))
        entry.attrs.update(scalars)
        entry.attrs.update({
            "_vtypes": {},
            "_meta": {},
            "_index": 0,
            "_group_name": "entry_0000000000",
        })
        root.attrs["count"] = 1

        loaded = next(ZarrStore(path).load(Legacy))
        assert loaded.step == 4
        np.testing.assert_array_equal(loaded.values, values)


class TestMissingChunks:
    """An array with a chunk gone from the store is an error, not zeros."""

    def test_a_missing_chunk_is_an_error(self, store: ZarrStore, tmp_path: Path) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        chunk_files = [
            path
            for path in (tmp_path / "data.zarr").rglob("*")
            if path.is_file() and path.parent.name == "pressure" and not path.name.startswith(".")
        ]
        assert chunk_files
        chunk_files[0].unlink()
        with pytest.raises(StorageError, match="missing"):
            list(store.load(Sample))

    def test_a_complete_store_still_loads(self, store: ZarrStore) -> None:
        sample = make_sample(step=0, shape=LARGE_GRID)
        store.dump([sample])
        assert_samples_equal(actual=next(store.load(Sample)), expected=sample)


def _chunk_files(store: ZarrStore, *, entry: int, array: str = "pressure") -> list[Path]:
    """The files that hold the chunks of one array of an entry."""
    directory = Path(str(store.store)) / f"entry_{entry:010d}" / array
    return sorted(path for path in directory.iterdir() if not path.name.startswith("."))


class TestDamagedData:
    """Data that changed on the disk is an error that names the entry, not wrong numbers."""

    @pytest.fixture
    def filled(self, store: ZarrStore) -> ZarrStore:
        store.dump([make_sample(step=step, shape=LARGE_GRID) for step in range(3)])
        return store

    def test_a_flipped_bit_in_a_chunk_is_an_error(self, filled: ZarrStore) -> None:
        chunk = _chunk_files(filled, entry=1)[0]
        content = bytearray(chunk.read_bytes())
        content[len(content) // 2] ^= 0x01
        chunk.write_bytes(bytes(content))
        with pytest.raises(StorageError, match=r"entry_0000000001.*damaged"):
            list(filled.load(Sample))

    def test_the_other_entries_still_load_by_index(self, filled: ZarrStore) -> None:
        chunk = _chunk_files(filled, entry=1)[0]
        chunk.write_bytes(b"\x00" * chunk.stat().st_size)
        assert [sample.step for sample in filled.load(Sample, indices=[0, 2])] == [0, 2]

    def test_an_empty_chunk_after_a_power_cut_is_an_error(self, filled: ZarrStore) -> None:
        _chunk_files(filled, entry=2)[0].write_bytes(b"")
        with pytest.raises(StorageError):
            list(filled.load(Sample, indices=[2]))

    def test_a_leftover_partial_file_does_not_count_as_a_chunk(self, filled: ZarrStore) -> None:
        chunk = _chunk_files(filled, entry=0)[0]
        chunk.unlink()
        (chunk.parent / "0.0.0.abcdef.partial").write_bytes(b"junk")
        with pytest.raises(StorageError, match="missing"):
            list(filled.load(Sample, indices=[0]))

    def test_a_good_partial_file_next_to_the_chunks_changes_nothing(
        self, filled: ZarrStore
    ) -> None:
        (_chunk_files(filled, entry=0)[0].parent / "0.0.0.abcdef.partial").write_bytes(b"junk")
        assert [sample.step for sample in filled.load(Sample, indices=[0])] == [0]


class TestUnreadableMetadata:
    """Metadata a power cut left empty makes that entry unfinished, not the whole store unreadable."""

    @pytest.fixture
    def filled(self, store: ZarrStore) -> ZarrStore:
        store.dump([make_sample(step=step) for step in range(3)])
        (Path(str(store.store)) / "entry_0000000001" / ".zattrs").write_bytes(b"")
        return store

    def test_the_other_entries_are_listed_and_loaded(
        self, filled: ZarrStore, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="bores.serde.stores.zarr"):
            assert [entry.idx for entry in filled.entries()] == [0, 2]
            assert [sample.step for sample in filled.load(Sample)] == [0, 2]
        assert "entry_0000000001" in caplog.text

    def test_the_damaged_entry_is_not_there_by_index(self, filled: ZarrStore) -> None:
        with pytest.raises(IndexError):
            list(filled.load(Sample, indices=[1]))

    def test_the_next_append_rewrites_it(self, filled: ZarrStore) -> None:
        # The entry before the last is damaged, and the last is fine: the new entry follows it
        assert filled.append(make_sample(step=9)).idx == 3
        assert [sample.step for sample in filled.load(Sample, indices=[0, 2, 3])] == [0, 2, 9]


class TestKilledWhileCreatingAnEntry:
    """A writer killed right as it creates an entry's directory leaves a directory with no group."""

    @pytest.fixture
    def killed(self, store: ZarrStore) -> ZarrStore:
        store.dump([make_sample(step=step) for step in range(2)])
        directory = Path(str(store.store)) / "entry_0000000002"
        directory.mkdir()
        (directory / ".zgroup.ff27914656574.partial").write_text("{")
        return store

    def test_everything_that_was_finished_is_there(self, killed: ZarrStore) -> None:
        assert [entry.idx for entry in killed.entries()] == [0, 1]
        assert [sample.step for sample in killed.load(Sample)] == [0, 1]
        assert (killed.count(), killed.max_index()) == (2, 1)
        assert [sample.step for sample in killed.load(Sample, indices=[1])] == [1]

    def test_the_next_append_takes_the_place_of_the_leftover(self, killed: ZarrStore) -> None:
        assert killed.append(make_sample(step=7)).idx == 2
        assert [sample.step for sample in killed.load(Sample)] == [0, 1, 7]


class TestForeignFiles:
    """Replacing the content of a directory removes what Zarr wrote there and nothing else."""

    def test_a_directory_that_is_no_zarr_store_is_refused_and_kept(self, tmp_path: Path) -> None:
        directory = tmp_path / "results"
        directory.mkdir()
        (directory / "thesis.txt").write_text("chapter one")
        store = ZarrStore(directory)
        with pytest.raises(StorageError, match="not a Zarr store"):
            store.dump([make_sample(step=0)])
        with pytest.raises(StorageError, match="not a Zarr store"):
            store.flush()
        assert (directory / "thesis.txt").read_text() == "chapter one"

    @pytest.mark.parametrize("replace", ["dump", "flush"])
    def test_a_foreign_file_in_a_store_survives_it(self, tmp_path: Path, replace: str) -> None:
        store = ZarrStore(tmp_path / "data.zarr")
        store.dump([make_sample(step=0), make_sample(step=1)])
        (tmp_path / "data.zarr" / "notes.txt").write_text("keep me")
        if replace == "dump":
            store.dump([make_sample(step=7)])
        else:
            store.flush()
        assert (tmp_path / "data.zarr" / "notes.txt").read_text() == "keep me"
        assert store.count() == (1 if replace == "dump" else 0)

    def test_an_empty_directory_can_become_a_store(self, tmp_path: Path) -> None:
        (tmp_path / "data.zarr").mkdir()
        store = ZarrStore(tmp_path / "data.zarr")
        store.dump([make_sample(step=0)])
        assert store.count() == 1


class TestStoreAnotherHostJustWrote:
    """A Zarr store that exists loads whole, though this host remembers its `.zgroup` as missing."""

    def test_the_store_and_its_parent_are_refreshed_before_it_counts_as_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "data.zarr"
        store = ZarrStore(path)
        store.append(make_sample(step=1))
        real_open_group = zarr.open_group
        refreshed: list[Path] = []

        def open_group(*args: typing.Any, **kwargs: typing.Any) -> typing.Any:
            if not refreshed:
                raise zarr.errors.GroupNotFoundError(str(path))
            return real_open_group(*args, **kwargs)

        monkeypatch.setattr(zarr, "open_group", open_group)
        monkeypatch.setattr("bores.serde.stores.zarr.refresh_directory", refreshed.append)
        assert len(store.entries()) == 1
        assert refreshed == [path, tmp_path]


class TestReaderDuringADump:
    """A reader that began before a `dump` is told the store was replaced, not that it is damaged."""

    def test_a_load_that_spans_a_dump_says_the_store_was_replaced(self, tmp_path: Path) -> None:
        store = ZarrStore(tmp_path / "data.zarr")
        store.dump([make_sample(step=step) for step in range(3)])
        loading = store.load(Sample)
        assert next(loading).step == 0
        store.dump([make_sample(step=step + 10) for step in range(3)])
        with pytest.raises(StorageError, match="replaced while it was read"):
            next(loading)

    def test_a_load_started_after_the_dump_reads_the_new_store(self, tmp_path: Path) -> None:
        store = ZarrStore(tmp_path / "data.zarr")
        store.dump([make_sample(step=1)])
        store.dump([make_sample(step=2)])
        assert [item.step for item in store.load(Sample)] == [2]

    def test_a_real_damage_is_still_reported_as_damage(self, tmp_path: Path) -> None:
        store = ZarrStore(tmp_path / "data.zarr")
        store.dump([make_sample(step=1)])
        for chunk in (tmp_path / "data.zarr" / "entry_0000000000").rglob("*"):
            if chunk.is_file() and not chunk.name.startswith("."):
                chunk.write_bytes(b"\0" * chunk.stat().st_size)
        with pytest.raises(StorageError, match="damaged"):
            list(store.load(Sample))

    def test_a_store_between_the_two_renames_is_waited_for_not_called_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "data.zarr"
        store = ZarrStore(path)
        store.dump([make_sample(step=1)])
        retired = tmp_path / ".data.zarr.deadbeef.partial"
        path.rename(retired)
        monkeypatch.setattr("bores.serde.stores.zarr.OPEN_FILE_DELAYS", (0.0, 0.0, 0.0))
        sleeps: list[float] = []

        def finish_swap(seconds: float) -> None:
            sleeps.append(seconds)
            if retired.exists():
                retired.rename(path)

        monkeypatch.setattr(zarr_store.clock, "sleep", finish_swap)
        assert [item.step for item in store.load(Sample)] == [1]
        assert len(sleeps) == 1

    def test_a_store_that_is_missing_is_empty_at_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(zarr_store.clock, "sleep", lambda seconds: pytest.fail("waited"))
        assert list(ZarrStore(tmp_path / "data.zarr").load(Sample)) == []


class TestDumpAfterAnOpenFile:
    """A file that is open keeps a directory from being renamed or removed on some file systems."""

    def test_what_an_earlier_dump_left_behind_is_removed(self, tmp_path: Path) -> None:
        store = ZarrStore(tmp_path / "data.zarr")
        store.dump([make_sample(step=1)])
        leftover = tmp_path / ".data.zarr.deadbeef.partial"
        leftover.mkdir()
        (leftover / ".nfs0001").write_bytes(b"held")
        other = tmp_path / ".other.zarr.deadbeef.partial"
        other.mkdir()
        store.dump([make_sample(step=2)])
        assert not leftover.exists()
        assert other.exists()
        assert [item.step for item in store.load(Sample)] == [2]

    def test_a_rename_refused_on_smb_is_tried_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.filesystem import mounts

        point = mounts.Mount(mountpoint=str(tmp_path), fstype="cifs", options=("rw",))
        monkeypatch.setattr(mounts, "list_mounts", lambda: [point])
        monkeypatch.setattr("bores.filesystem.files.OPEN_FILE_DELAYS", (0.0, 0.0))
        store = ZarrStore(tmp_path / "data.zarr")
        store.dump([make_sample(step=1)])
        real_replace = os.replace
        refusals: list[int] = []

        def refuse_once(source: typing.Any, destination: typing.Any) -> None:
            if not refusals:
                refusals.append(1)
                raise PermissionError(13, "an open chunk")
            real_replace(source, destination)

        monkeypatch.setattr(os, "replace", refuse_once)
        store.dump([make_sample(step=2)])
        assert refusals == [1]
        assert [item.step for item in store.load(Sample)] == [2]


def _make_pickle_payload(marker: Path) -> bytes:
    """A pickle that creates `marker` when it is loaded, and does nothing else."""

    class Payload:
        def __reduce__(self) -> tuple[typing.Any, tuple[typing.Any, ...]]:
            return (Path.touch, (marker,))

    return pickle.dumps(Payload())


def _name_a_codec(array_directory: Path, *, field: str, codec: str) -> None:
    """Rewrites the description of an array so that its `field` names `codec`."""
    path = array_directory / ".zarray"
    metadata = json.loads(path.read_text())
    metadata[field] = {"id": codec} if field == "compressor" else [{"id": codec}]
    path.write_text(json.dumps(metadata))


class TestUntrustedCodecs:
    """A store may only name the codecs BORES writes, so loading a file never runs its code."""

    @pytest.fixture
    def marker(self, tmp_path: Path) -> Path:
        return tmp_path / "pickle-ran"

    @pytest.fixture
    def poisoned(self, store: ZarrStore, marker: Path) -> ZarrStore:
        """A store whose pressure array names the pickle codec and holds a pickle chunk."""
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        array = store.store / "entry_0000000000" / "pressure"
        (array / "0.0.0").write_bytes(_make_pickle_payload(marker))
        return store

    @pytest.mark.parametrize("field", ["compressor", "filters"])
    @pytest.mark.parametrize("operation", ["load", "load_array"])
    def test_a_store_that_names_pickle_is_refused_before_it_decodes(
        self, poisoned: ZarrStore, marker: Path, field: str, operation: str
    ) -> None:
        _name_a_codec(
            poisoned.store / "entry_0000000000" / "pressure", field=field, codec="pickle"
        )
        with pytest.raises(UnsafeDataError, match="pickle"):
            if operation == "load":
                list(poisoned.load(Sample))
            else:
                poisoned.load_array(("pressure",), index=0)
        assert not marker.exists()

    @pytest.mark.parametrize("operation", ["entries", "count", "max_index"])
    def test_an_entry_that_is_an_array_naming_pickle_is_refused_when_listed(
        self, store: ZarrStore, marker: Path, operation: str
    ) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        bogus = store.store / "entry_0000000001"
        bogus.mkdir()
        (bogus / ".zgroup").write_text('{"zarr_format": 2}')
        (bogus / ".zarray").write_text(
            json.dumps({
                "zarr_format": 2,
                "shape": [1],
                "chunks": [1],
                "dtype": [["a", "|O"]],
                "compressor": {"id": "pickle"},
                "fill_value": None,
                "order": "C",
                "filters": None,
            })
        )
        (bogus / "0").write_bytes(_make_pickle_payload(marker))
        with pytest.raises(UnsafeDataError):
            getattr(store, operation)()
        assert not marker.exists()

    def test_a_zip_store_is_checked_like_a_directory(self, tmp_path: Path, marker: Path) -> None:
        path = tmp_path / "data.zip"
        archive = zarr.ZipStore(str(path), mode="w")
        ZarrStore(archive).dump([make_sample(step=0, shape=LARGE_GRID)])
        archive.close()
        rewritten = tmp_path / "rewritten.zip"
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(rewritten, "w") as target:
            for member in dict.fromkeys(source.namelist()):
                content = source.read(member)
                if member == "entry_0000000000/pressure/.zarray":
                    metadata = json.loads(content)
                    metadata["compressor"] = {"id": "pickle"}
                    content = json.dumps(metadata).encode()
                if member == "entry_0000000000/pressure/0.0.0":
                    content = _make_pickle_payload(marker)
                target.writestr(member, content)
        with pytest.raises(UnsafeDataError):
            list(ZarrStore(zarr.ZipStore(str(rewritten), mode="r")).load(Sample))
        assert not marker.exists()

    def test_a_store_naming_a_codec_it_was_not_given_is_refused_and_reads_with_it(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "data.zarr"
        sample = make_sample(step=0, shape=LARGE_GRID)
        ZarrStore(path, compressor=Shuffle(elementsize=8)).dump([sample])
        with pytest.raises(UnsafeDataError, match="shuffle"):
            list(ZarrStore(path).load(Sample))
        read = next(ZarrStore(path, compressor=Shuffle(elementsize=8)).load(Sample))
        assert_samples_equal(actual=read, expected=sample)

    def test_a_pickle_compressor_cannot_be_given(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="pickle"):
            ZarrStore(tmp_path / "data.zarr", compressor=Pickle())

    def test_a_store_written_by_bores_round_trips(self, store: ZarrStore) -> None:
        samples = [make_sample(step=step, shape=LARGE_GRID) for step in range(2)]
        store.dump(samples)
        for actual, expected in zip(store.load(Sample), samples, strict=True):
            assert_samples_equal(actual=actual, expected=expected)


class FreeSpace(typing.NamedTuple):
    total: int
    used: int
    free: int


class TestFullDisk:
    """A write that would fill the disk is refused, and what was written before it is kept."""

    @staticmethod
    def set_free_space(monkeypatch: pytest.MonkeyPatch, *, free: int) -> None:
        monkeypatch.setattr(
            zarr_store.shutil,
            "disk_usage",
            lambda path: FreeSpace(total=10**12, used=10**12 - free, free=free),
        )

    def test_an_append_with_too_little_room_raises_and_keeps_the_earlier_entries(
        self, store: ZarrStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store.append(make_sample(step=0))
        self.set_free_space(monkeypatch, free=1024)
        with pytest.raises(StorageError, match="free space"):
            store.append(make_sample(step=1))
        monkeypatch.undo()
        assert [sample.step for sample in store.load(Sample)] == [0]

    def test_the_margin_is_a_setting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.set_free_space(monkeypatch, free=10 * 1024 * 1024)
        strict = ZarrStore(tmp_path / "strict.zarr", minimum_free_space=20 * 1024 * 1024)
        lenient = ZarrStore(tmp_path / "lenient.zarr", minimum_free_space=0)
        with pytest.raises(StorageError, match="free space"):
            strict.append(make_sample(step=0))
        lenient.append(make_sample(step=0))
        assert lenient.count() == 1

    def test_a_negative_margin_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="minimum_free_space"):
            ZarrStore(tmp_path / "a.zarr", minimum_free_space=-1)


class TestOtherStoreKinds:
    """The N5 store, a `Store` object and the text filter are checked like a directory."""

    @pytest.mark.parametrize("compressor", [None, zarr.Zlib(level=1), blosc.Blosc()])
    def test_the_description_of_an_n5_array_that_names_a_safe_codec_is_read(
        self, tmp_path: Path, compressor: typing.Any
    ) -> None:
        inner = zarr.N5Store(str(tmp_path / "data.n5"))
        zarr.create(
            shape=(4,), chunks=(2,), dtype="<f8", compressor=compressor, store=inner, path="a"
        )
        checked = CheckedStore(zarr.N5Store(str(tmp_path / "data.n5")), allowed_codecs=SAFE_CODECS)
        assert json.loads(checked["a/.zarray"])["shape"] == [4]

    def test_an_n5_store_written_by_bores_round_trips(self, tmp_path: Path) -> None:
        store = ZarrStore(tmp_path / "data.n5")
        sample = make_sample(step=0, shape=LARGE_GRID)
        store.dump([sample])
        assert_samples_equal(actual=next(store.load(Sample)), expected=sample)

    def test_an_n5_store_that_names_pickle_is_refused_before_it_decodes(
        self, tmp_path: Path
    ) -> None:
        marker = tmp_path / "pickle-ran"
        store = ZarrStore(tmp_path / "data.n5")
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        array = next(
            path.parent for path in store.store.rglob("attributes.json") if "pressure" in str(path)
        )
        attributes = json.loads((array / "attributes.json").read_text())
        attributes["compression"] = {"type": "pickle"}
        (array / "attributes.json").write_text(json.dumps(attributes))
        for chunk in array.rglob("*"):
            if chunk.is_file() and chunk.name != "attributes.json":
                chunk.write_bytes(_make_pickle_payload(marker))
        with pytest.raises(UnsafeDataError, match="pickle"):
            list(store.load(Sample))
        assert not marker.exists()

    @pytest.mark.parametrize("kind", ["memory", "directory"])
    def test_a_store_object_that_names_pickle_is_refused_before_it_decodes(
        self, tmp_path: Path, kind: str
    ) -> None:
        marker = tmp_path / "pickle-ran"
        inner = (
            zarr.storage.MemoryStore()
            if kind == "memory"
            else zarr.storage.DirectoryStore(str(tmp_path / "data.zarr"))
        )
        ZarrStore(inner).dump([make_sample(step=0, shape=LARGE_GRID)])
        key = "entry_0000000000/pressure/.zarray"
        metadata = json.loads(inner[key])
        metadata["compressor"] = {"id": "pickle"}
        inner[key] = json.dumps(metadata).encode()
        inner["entry_0000000000/pressure/0.0.0"] = _make_pickle_payload(marker)
        with pytest.raises(UnsafeDataError, match="pickle"):
            list(ZarrStore(inner).load(Sample))
        assert not marker.exists()

    @pytest.mark.parametrize("operation", ["entries", "count", "max_index"])
    def test_a_listed_structured_object_array_is_refused_when_its_description_is_read(
        self, store: ZarrStore, tmp_path: Path, operation: str
    ) -> None:
        marker = tmp_path / "pickle-ran"
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        bogus = store.store / "entry_0000000001"
        bogus.mkdir()
        (bogus / ".zgroup").write_text('{"zarr_format": 2}')
        (bogus / ".zarray").write_text(
            json.dumps({
                "zarr_format": 2,
                "shape": [1],
                "chunks": [1],
                "dtype": [["a", "|O"]],
                "compressor": {"id": "zlib", "level": 1},
                "fill_value": base64.b64encode(_make_pickle_payload(marker)).decode(),
                "order": "C",
                "filters": None,
            })
        )
        with pytest.raises(UnsafeDataError, match="dtype"):
            getattr(store, operation)()
        assert not marker.exists()

    def test_a_text_array_with_the_text_filter_is_read_and_with_another_filter_is_refused(
        self, tmp_path: Path
    ) -> None:
        shutil.unpack_archive(DATA_DIR / "layout_2_sample.zarr.zip", tmp_path / "old.zarr")
        description = tmp_path / "old.zarr" / "entry_0000000000" / "payload" / "tags" / ".zarray"
        metadata = json.loads(description.read_text())
        assert metadata["filters"] == [{"id": "vlen-utf8"}]
        assert metadata["dtype"] == "|O"
        assert next(ZarrStore(tmp_path / "old.zarr").load(Sample)).tags == ["a", "b"]

        metadata["filters"] = [{"id": "delta", "dtype": "<i8"}]
        description.write_text(json.dumps(metadata))
        with pytest.raises(UnsafeDataError, match="filters"):
            list(ZarrStore(tmp_path / "old.zarr").load(Sample))


class TestDeclaredSizes:
    """The size an array declares is checked before anything is allocated."""

    @pytest.fixture
    def array_directory(self, store: ZarrStore) -> Path:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        return store.store / "entry_0000000000" / "pressure"

    @pytest.mark.parametrize("field", ["shape", "chunks"])
    def test_a_giant_declared_shape_is_refused_unread(
        self, store: ZarrStore, array_directory: Path, field: str
    ) -> None:
        path = array_directory / ".zarray"
        metadata = json.loads(path.read_text())
        metadata[field] = [2**40, 1, 1]
        path.write_text(json.dumps(metadata))
        with pytest.raises(UnsafeDataError, match="MAXIMUM_ARRAY_BYTES"):
            list(store.load(Sample))

    @pytest.mark.parametrize("shape", [[-1, 1, 1], [1.5, 1, 1], [2, 2]])
    def test_a_shape_that_is_not_lengths_is_refused(
        self, store: ZarrStore, array_directory: Path, shape: list[typing.Any]
    ) -> None:
        path = array_directory / ".zarray"
        metadata = json.loads(path.read_text())
        metadata["shape"] = shape
        path.write_text(json.dumps(metadata))
        with pytest.raises(UnsafeDataError):
            list(store.load(Sample))

    def test_arrays_that_are_each_allowed_and_together_too_large_are_refused(
        self, store: ZarrStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        monkeypatch.setattr(limits, "MAXIMUM_ENTRY_BYTES", 4_000)
        with pytest.raises(UnsafeDataError, match="MAXIMUM_ENTRY_BYTES"):
            list(store.load(Sample))
