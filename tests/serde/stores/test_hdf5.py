"""Tests for `bores.serde.stores.hdf5`."""

import base64
import os
import signal
import subprocess
import sys
import textwrap
import typing
from pathlib import Path

import attrs
import h5py
import numpy as np
import pytest
from h5py._hl.filters import FilterRefBase

from bores.errors import StorageError, UnsafeDataError
from bores.serde import Serializable, limits
from bores.serde.stores.hdf5 import HDF5Store, is_open_refusal
from bores.types import FloatArray, OneDimension, ThreeDimensions, TwoDimensions
from tests.serde.factories import LARGE_GRID, Inner, Sample, assert_samples_equal, make_sample


@attrs.define
class Field(Serializable):
    values: FloatArray[OneDimension] | FloatArray[TwoDimensions] | FloatArray[ThreeDimensions]


@pytest.fixture
def store(tmp_path: Path) -> HDF5Store:
    return HDF5Store(tmp_path / "data.h5")


class TestDatasets:
    """Dense arrays become chunked, compressed HDF5 datasets, other arrays stay compact."""

    def test_a_large_dense_array_is_a_compressed_dataset(self, store: HDF5Store) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        with h5py.File(store.filepath) as file:
            entry = file["entry_0000000000"]
            assert isinstance(entry["pressure"], h5py.Dataset)
            assert entry["pressure"].shape == LARGE_GRID
            assert entry["pressure"].compression == "gzip"

    def test_a_uniform_array_keeps_its_compact_encoding(self, store: HDF5Store) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        with h5py.File(store.filepath) as file:
            assert "saturation" not in file["entry_0000000000"]

    def test_without_compression_the_file_is_as_small_as_the_data(self, tmp_path: Path) -> None:
        array = np.random.default_rng(1).random((60, 60, 30))
        store = HDF5Store(tmp_path / "data.h5", compression=None)
        store.dump([Field(values=array)])
        assert store.filepath.stat().st_size < array.nbytes * 1.02  # base64 would add a third
        with h5py.File(store.filepath) as file:
            assert file["entry_0000000000"]["values"].chunks is None

    def test_the_base64_format_can_be_kept(self, tmp_path: Path) -> None:
        store = HDF5Store(tmp_path / "data.h5", native_arrays=False)
        sample = make_sample(step=0, shape=LARGE_GRID)
        store.dump([sample])
        assert_samples_equal(actual=next(store.load(Sample)), expected=sample)
        with h5py.File(store.filepath) as file:
            assert "pressure" not in file["entry_0000000000"]

    @pytest.mark.parametrize(
        "options",
        [{"compression": None}, {"compression": "lzf"}, {"compression": "gzip", "shuffle": True}],
        ids=["none", "lzf", "gzip_shuffle"],
    )
    def test_every_compression_option_round_trips(
        self, tmp_path: Path, options: dict[str, typing.Any]
    ) -> None:
        store = HDF5Store(tmp_path / "data.h5", **options)
        sample = make_sample(step=0, shape=LARGE_GRID)
        store.dump([sample])
        assert_samples_equal(actual=next(store.load(Sample)), expected=sample)

    def test_chunks_of_another_rank_are_ignored(self, tmp_path: Path) -> None:
        store = HDF5Store(tmp_path / "data.h5", chunks=(10, 10, 10))
        flat = np.random.default_rng(2).random(5000)  # rank 1, the chunk shape has rank 3
        store.dump([Field(values=flat)])
        np.testing.assert_array_equal(next(store.load(Field)).values, flat)

    def test_a_plugin_filter_is_passed_on_without_the_shuffle_filter(self, tmp_path: Path) -> None:
        class Deflate(FilterRefBase):  # stands for a filter of `hdf5plugin`, which subclasses it
            filter_id = h5py.h5z.FILTER_DEFLATE
            filter_options = (4,)

        store = HDF5Store(tmp_path / "data.h5", compression=Deflate())
        sample = make_sample(step=0, shape=LARGE_GRID)
        store.dump([sample])
        assert_samples_equal(actual=next(store.load(Sample)), expected=sample)
        with h5py.File(store.filepath) as file:
            dataset = file["entry_0000000000"]["pressure"]
            assert (dataset.compression_opts, dataset.shuffle) == (4, False)


class TestFlushInterval:
    """How often an open store pushes its entries to the file."""

    @pytest.mark.parametrize(("interval", "visible"), [(1, 5), (3, 3)])
    def test_the_file_holds_the_entries_of_the_last_flush(
        self, tmp_path: Path, interval: int, visible: int
    ) -> None:
        store = HDF5Store(tmp_path / "data.h5", flush_interval=interval)
        with store(mode="a"):
            for step in range(5):
                store.append(make_sample(step=step))
                if (step + 1) % interval == 0:
                    snapshot = store.filepath.read_bytes()
        copy = tmp_path / "copy.h5"
        copy.write_bytes(snapshot)
        assert HDF5Store(copy).count() == visible
        assert store.count() == 5


class TestCrashRecovery:
    """A store that died mid-run keeps every entry it had finished."""

    def test_finished_entries_survive_and_new_ones_do_not_overwrite_them(
        self, tmp_path: Path
    ) -> None:
        live = HDF5Store(tmp_path / "live.h5")
        live.open(mode="a")
        for step in range(3):
            live.append(make_sample(step=step))
        live._handle.flush()  # type: ignore[union-attr]
        crashed_file = tmp_path / "crashed.h5"
        crashed_file.write_bytes((tmp_path / "live.h5").read_bytes())  # what a kill leaves
        live.close()

        crashed = HDF5Store(crashed_file)
        assert [entry.idx for entry in crashed.entries()] == [0, 1, 2]
        assert crashed.append(make_sample(step=99)).idx == 3
        assert [sample.step for sample in crashed.load(Sample)] == [0, 1, 2, 99]

    def test_a_half_written_entry_is_ignored_and_then_rewritten(self, store: HDF5Store) -> None:
        store.dump([make_sample(step=step) for step in range(3)])
        with h5py.File(store.filepath, "a") as file:
            del file["entry_0000000002"].attrs["_index"]  # data written, entry never committed

        assert [entry.idx for entry in store.entries()] == [0, 1]
        assert [sample.step for sample in store.load(Sample)] == [0, 1]
        with pytest.raises(IndexError):
            list(store.load(Sample, indices=[2]))

        assert store.append(make_sample(step=7)).idx == 2
        assert [sample.step for sample in store.load(Sample)] == [0, 1, 7]

    def test_a_rewritten_entry_does_not_keep_what_the_crash_left_in_it(
        self, store: HDF5Store
    ) -> None:
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        with h5py.File(store.filepath, "a") as file:
            del file["entry_0000000000"].attrs["_index"]
            file["entry_0000000000"].create_dataset("stale_leftover", data=np.arange(3))

        store.append(make_sample(step=1))
        with h5py.File(store.filepath) as file:
            assert "stale_leftover" not in file["entry_0000000000"]
        assert next(store.load(Sample)).step == 1


class TestHalfReadGenerator:
    """A `load` that is not read to the end does not keep the file locked."""

    def test_another_store_object_can_append_meanwhile(self, store: HDF5Store) -> None:
        store.dump([make_sample(step=step) for step in range(3)])
        loading = store.load(Sample)
        assert next(loading).step == 0
        HDF5Store(store.filepath).append(make_sample(step=3))
        assert [sample.step for sample in loading] == [1, 2]
        assert store.count() == 4

    def test_entries_written_after_the_listing_are_not_seen(self, store: HDF5Store) -> None:
        store.dump([make_sample(step=0), make_sample(step=1)])
        loading = store.load(Sample)
        assert next(loading).step == 0
        store.append(make_sample(step=2))
        assert [sample.step for sample in loading] == [1]


class FreeSpace(typing.NamedTuple):
    total: int
    used: int
    free: int


class TestFullDisk:
    """A write that would fill the disk is refused before HDF5 can crash the process."""

    @staticmethod
    def set_free_space(monkeypatch: pytest.MonkeyPatch, *, free: int) -> None:
        monkeypatch.setattr(
            "bores.serde.stores.hdf5.shutil.disk_usage",
            lambda path: FreeSpace(total=10**12, used=10**12 - free, free=free),
        )

    def test_an_append_with_too_little_room_raises_and_keeps_the_earlier_entries(
        self, store: HDF5Store, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store.append(make_sample(step=0))
        self.set_free_space(monkeypatch, free=1024)
        with pytest.raises(StorageError, match="free space"):
            store.append(make_sample(step=1))
        monkeypatch.undo()
        assert [sample.step for sample in store.load(Sample)] == [0]

    def test_an_open_store_is_refused_too(
        self, store: HDF5Store, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with store(mode="a"):
            store.append(make_sample(step=0))
            self.set_free_space(monkeypatch, free=1024)
            with pytest.raises(StorageError, match="free space"):
                store.append(make_sample(step=1))
            monkeypatch.undo()
            store.append(make_sample(step=1))
        assert store.count() == 2

    def test_the_margin_is_a_setting(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.set_free_space(monkeypatch, free=10 * 1024 * 1024)
        strict = HDF5Store(tmp_path / "strict.h5", minimum_free_space=20 * 1024 * 1024)
        lenient = HDF5Store(tmp_path / "lenient.h5", minimum_free_space=0)
        with pytest.raises(StorageError, match="free space"):
            strict.append(make_sample(step=0))
        lenient.append(make_sample(step=0))
        assert lenient.count() == 1

    def test_the_size_of_the_entry_counts_besides_the_margin(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 20 * 20 * 12 cells of float64 are 38 kB: more than the room that is left
        self.set_free_space(monkeypatch, free=20_000)
        store = HDF5Store(tmp_path / "data.h5", minimum_free_space=0)
        with pytest.raises(StorageError, match="free space"):
            store.append(make_sample(step=0, shape=LARGE_GRID))


class TestFailures:
    """Problems are reported, not swallowed."""

    def test_closing_a_broken_file_raises_and_still_releases_it(self, tmp_path: Path) -> None:
        store = HDF5Store(tmp_path / "data.h5")
        store.open(mode="a")
        store.append(make_sample(step=0))
        store._handle.close()  # type: ignore[union-attr]  # break the file underneath the store
        with pytest.raises(StorageError):
            store.close()
        store.open(mode="a")  # the store is usable again
        store.close()

    def test_a_file_that_is_not_hdf5_is_a_storage_error(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.h5"
        path.write_bytes(b"not an hdf5 file at all")
        store = HDF5Store(path)
        with pytest.raises(StorageError):
            list(store.load(Sample))
        with pytest.raises(StorageError):
            store.entries()


def _legacy_array_attributes(array: FloatArray[OneDimension]) -> dict[str, typing.Any]:
    return {
        "__ndarray__": True,
        "dtype": array.dtype.str,
        "encoding": "dense",
        "data": base64.b64encode(array.tobytes()).decode(),
    }


@attrs.define
class LegacyItem(Serializable):
    step: int
    values: FloatArray[TwoDimensions]
    parts: list[Inner]


class TestEntriesWrittenBeforeLayout2:
    """Files written before layout 2 still load, with the rules they were written under."""

    def test_arrays_as_attribute_groups_and_untagged_sequences_load(self, tmp_path: Path) -> None:
        values = np.arange(12.0).reshape(3, 4)
        profile = np.arange(5.0)
        path = tmp_path / "legacy.h5"
        with h5py.File(path, "w") as file:
            entry = file.create_group("entry_0000000000")
            entry.attrs["step"] = 4
            array_group = entry.create_group("values")  # arrays were groups of attributes
            for name, value in _legacy_array_attributes(values.reshape(-1)).items():
                array_group.attrs[name] = value
            array_group.create_dataset("shape", data=np.array(values.shape))  # shape was a dataset
            parts = entry.create_group("parts")  # sequences of mappings had no tag
            for position in range(2):
                part = parts.create_group(str(position))
                part.attrs["coefficient"] = float(position)
                profile_group = part.create_group("profile")
                for name, value in _legacy_array_attributes(profile).items():
                    profile_group.attrs[name] = value
                profile_group.create_dataset("shape", data=np.array(profile.shape))
            entry.attrs.update({"_meta": b"{}", "_index": 0, "_group_name": "entry_0000000000"})
            file.attrs["count"] = 1

        loaded = next(HDF5Store(path).load(LegacyItem))
        assert loaded.step == 4
        np.testing.assert_array_equal(loaded.values, values)
        assert [part.coefficient for part in loaded.parts] == [0.0, 1.0]
        np.testing.assert_array_equal(loaded.parts[1].profile, profile)

    def test_a_sequence_with_a_far_position_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "legacy.h5"
        with h5py.File(path, "w") as file:
            entry = file.create_group("entry_0000000000")
            entry.attrs["step"] = 4
            entry.attrs["values"] = 1.0
            parts = entry.create_group("parts")
            parts.create_group("0")
            parts.create_group("9999999999")
            entry.attrs.update({"_meta": b"{}", "_index": 0, "_group_name": "entry_0000000000"})
            file.attrs["count"] = 1
        with pytest.raises(UnsafeDataError, match="9999999999"):
            list(HDF5Store(path).load(LegacyItem))


class TestKilledProcess:
    """Entries appended through an open handle survive the process being killed."""

    def test_entries_written_before_the_process_is_killed_survive(self, tmp_path: Path) -> None:
        path = tmp_path / "data.h5"
        script = textwrap.dedent(
            f"""
            import sys, numpy as np
            from bores.serde.stores.hdf5 import HDF5Store
            from tests.serde.factories import Sample, make_sample
            store = HDF5Store({str(path)!r})
            store.open()
            for step in range(100):
                store.append(make_sample(step=step, shape=(4, 4, 2)))
                print(step, flush=True)
            """
        )
        process = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[3])},
        )
        assert process.stdout is not None
        written = [int(process.stdout.readline()) for _ in range(5)]
        process.send_signal(signal.SIGKILL)
        process.wait()
        recovered = list(HDF5Store(path).load(Sample))
        assert len(recovered) >= len(written)


class TestNonAsciiStrings:
    """Strings that are not ASCII survive a round trip."""

    def test_a_list_of_non_ascii_strings_round_trips(self, store: HDF5Store) -> None:
        sample = make_sample(step=0)
        sample.tags[:] = ["héllo", "世界"]
        store.dump([sample])
        assert next(store.load(Sample)).tags == ["héllo", "世界"]


class TestOpenRefusal:
    """Which failures to open a file are worth trying again."""

    @pytest.mark.parametrize(
        ("message", "platform", "expected"),
        [
            ("unable to lock file, errno = 11", "linux", True),
            (
                "unable to open file (errno = 13, error message = 'Permission denied')",
                "win32",
                True,
            ),
            (
                "unable to open file (errno = 13, error message = 'Permission denied')",
                "linux",
                False,
            ),
            ("unable to open file (file signature not found)", "win32", False),
        ],
    )
    def test_only_a_file_another_program_has_is_tried_again(
        self, message: str, platform: str, expected: bool
    ) -> None:
        assert is_open_refusal(OSError(message), platform=platform) is expected


class TestReferencesToOtherFiles:
    """A file that points at another file is refused, so loading never returns that file's data."""

    @pytest.fixture
    def secret(self, tmp_path: Path) -> Path:
        """A second HDF5 file with an entry of its own, which the store must never show."""
        path = tmp_path / "secret.h5"
        HDF5Store(path).dump([make_sample(step=99, shape=LARGE_GRID)])
        return path

    @pytest.fixture
    def raw_secret(self, tmp_path: Path) -> Path:
        """A file that is not HDF5, as long as the pressure array."""
        path = tmp_path / "secret.bin"
        path.write_bytes(bytes(range(256)) * (np.prod(LARGE_GRID) * 8 // 256 + 1))
        return path

    @pytest.fixture
    def store(self, tmp_path: Path) -> HDF5Store:
        store = HDF5Store(tmp_path / "data.h5")
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        return store

    def _replace_pressure(
        self, store: HDF5Store, make: typing.Callable[[h5py.Group], None]
    ) -> None:
        with h5py.File(store.filepath, "r+") as file:
            entry = file["entry_0000000000"]
            del entry["pressure"]
            make(entry)

    @pytest.mark.parametrize("kind", ["external_link", "soft_link", "external_storage", "virtual"])
    @pytest.mark.parametrize("operation", ["load", "load_array"])
    def test_an_array_that_reads_another_file_is_refused(
        self,
        store: HDF5Store,
        secret: Path,
        raw_secret: Path,
        kind: str,
        operation: str,
    ) -> None:
        def make(entry: h5py.Group) -> None:
            if kind == "external_link":
                entry["pressure"] = h5py.ExternalLink(str(secret), "/entry_0000000000/pressure")
            elif kind == "soft_link":
                entry["pressure"] = h5py.SoftLink("/entry_0000000000/_document")
            elif kind == "external_storage":
                entry.create_dataset(
                    "pressure",
                    shape=LARGE_GRID,
                    dtype="f8",
                    external=[(str(raw_secret), 0, int(np.prod(LARGE_GRID)) * 8)],
                )
            else:
                layout = h5py.VirtualLayout(shape=LARGE_GRID, dtype="f8")
                layout[...] = h5py.VirtualSource(
                    str(secret), "/entry_0000000000/pressure", shape=LARGE_GRID
                )
                entry.create_virtual_dataset("pressure", layout)

        self._replace_pressure(store, make)
        with pytest.raises(UnsafeDataError):
            if operation == "load":
                list(store.load(Sample))
            else:
                store.load_array(("pressure",), index=0)

    @pytest.mark.parametrize("operation", ["load", "entries", "count", "max_index", "load_array"])
    def test_an_entry_that_is_a_link_to_another_file_is_refused(
        self, store: HDF5Store, secret: Path, operation: str
    ) -> None:
        with h5py.File(store.filepath, "r+") as file:
            del file["entry_0000000000"]
            file["entry_0000000000"] = h5py.ExternalLink(str(secret), "/entry_0000000000")
        with pytest.raises(UnsafeDataError):
            if operation == "load":
                list(store.load(Sample))
            elif operation == "load_array":
                store.load_array(("pressure",), index=0)
            else:
                getattr(store, operation)()

    def test_a_store_written_by_bores_round_trips(self, store: HDF5Store) -> None:
        actual = next(store.load(Sample))
        assert_samples_equal(actual=actual, expected=make_sample(step=0, shape=LARGE_GRID))


class TestDeclaredSizes:
    """The size a dataset declares is checked before anything is allocated."""

    @pytest.fixture
    def store(self, tmp_path: Path) -> HDF5Store:
        store = HDF5Store(tmp_path / "data.h5")
        store.dump([make_sample(step=0, shape=LARGE_GRID)])
        return store

    def test_a_giant_declared_shape_is_refused_unread(self, store: HDF5Store) -> None:
        with h5py.File(store.filepath, "r+") as file:
            entry = file["entry_0000000000"]
            del entry["pressure"]
            entry.create_dataset(
                "pressure", shape=(2**40,), dtype="f8", chunks=(1024,), compression="gzip"
            )
        with pytest.raises(UnsafeDataError, match="MAXIMUM_ARRAY_BYTES"):
            list(store.load(Sample))

    def test_arrays_that_are_each_allowed_and_together_too_large_are_refused(
        self, store: HDF5Store, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(limits, "MAXIMUM_ENTRY_BYTES", 4_000)
        with pytest.raises(UnsafeDataError, match="MAXIMUM_ENTRY_BYTES"):
            list(store.load(Sample))
