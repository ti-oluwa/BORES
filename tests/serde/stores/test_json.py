"""Tests for `bores.serde.stores.json`."""

import datetime
import os
import typing
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.errors import StorageError
from bores.serde.stores.base import EntryMeta, StoreSerializable
from bores.serde.stores.json import JSONStore
from bores.types import FloatArray, OneDimension, UnitSystem


@attrs.frozen
class Sample(StoreSerializable):
    """A small serializable record covering the field kinds the stores meet."""

    name: str
    step: int
    pressure: float
    unit_system: UnitSystem
    values: FloatArray[OneDimension]
    started: datetime.datetime
    label: str | None = None
    tags: tuple[str, ...] = ()


def make_sample(step: int = 0, **overrides: typing.Any) -> Sample:
    fields: dict[str, typing.Any] = {
        "name": f"sample-{step}",
        "step": step,
        "pressure": 3000.0 + step,
        "unit_system": UnitSystem.FIELD,
        "values": np.linspace(0.0, 1.0, 5) + step,
        "started": datetime.datetime(2020, 1, 1) + datetime.timedelta(days=step),
    }
    fields.update(overrides)
    return Sample(**fields)  # type: ignore[arg-type]


def assert_same(restored: Sample, original: Sample) -> None:
    assert restored.name == original.name
    assert restored.step == original.step
    assert restored.pressure == original.pressure
    assert restored.unit_system is original.unit_system
    assert restored.started == original.started
    assert restored.label == original.label
    assert tuple(restored.tags) == tuple(original.tags)
    np.testing.assert_array_equal(restored.values, original.values)


@pytest.fixture
def store(tmp_path: Path) -> JSONStore[Sample]:
    return JSONStore(tmp_path / "samples.json")


class TestSerializableRoundTrip:
    """A `Serializable` dumps to plain data and loads back equal."""

    def test_a_record_round_trips_through_dump_and_load(self) -> None:
        original = make_sample(label="kept", tags=("a", "b"))
        assert_same(Sample.load(original.dump()), original)

    def test_a_missing_optional_field_loads_as_its_default(self) -> None:
        data = make_sample().dump()
        data.pop("label", None)
        assert Sample.load(data).label is None

    def test_the_dump_is_plain_data(self) -> None:
        data = make_sample().dump()
        assert isinstance(data, dict)
        assert data["name"] == "sample-0"
        assert data["unit_system"] == "field" or data["unit_system"] == UnitSystem.FIELD.value

    def test_loading_broken_data_names_the_class(self) -> None:
        from bores.errors import DeserializationError

        with pytest.raises(DeserializationError, match="Sample"):
            Sample.load({"name": "x"})


class TestJSONStore:
    """`JSONStore` keeps a list of entries in one file."""

    def test_a_wrong_extension_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(StorageError):
            JSONStore(tmp_path / "samples.csv")

    def test_save_and_read_a_single_record(self, store: JSONStore[Sample]) -> None:
        original = make_sample(label="x")
        original.save(store)
        restored = Sample.read(store)
        assert restored is not None
        assert_same(restored, original)

    def test_read_from_an_empty_store_returns_none(self, store: JSONStore[Sample]) -> None:
        assert Sample.read(store) is None

    def test_dump_and_load_keep_the_order(self, store: JSONStore[Sample]) -> None:
        originals = [make_sample(step) for step in range(4)]
        store.dump(originals)
        restored = list(store.load(Sample))
        assert [item.step for item in restored] == [0, 1, 2, 3]
        for item, original in zip(restored, originals, strict=True):
            assert_same(item, original)

    def test_dump_replaces_what_was_stored(self, store: JSONStore[Sample]) -> None:
        store.dump([make_sample(0), make_sample(1)])
        store.dump([make_sample(9)])
        assert [item.step for item in store.load(Sample)] == [9]

    def test_entries_report_the_index_and_the_metadata(self, store: JSONStore[Sample]) -> None:
        store.dump([make_sample(step) for step in range(3)], meta=lambda item: {"step": item.step})
        entries = store.entries()
        assert [entry.idx for entry in entries] == [0, 1, 2]
        assert [entry.meta for entry in entries] == [{"step": 0}, {"step": 1}, {"step": 2}]

    def test_load_by_indices(self, store: JSONStore[Sample]) -> None:
        store.dump([make_sample(step) for step in range(5)])
        assert [item.step for item in store.load(Sample, indices=[1, 3])] == [1, 3]

    def test_load_by_predicate_on_the_metadata(self, store: JSONStore[Sample]) -> None:
        store.dump([make_sample(step) for step in range(5)], meta=lambda item: {"step": item.step})

        def late(entry: EntryMeta) -> bool:
            return entry.meta["step"] >= 3

        assert [item.step for item in store.load(Sample, predicate=late)] == [3, 4]

    def test_a_validator_can_change_each_item_before_it_is_written(
        self, store: JSONStore[Sample]
    ) -> None:
        def doubled(item: Sample) -> Sample:
            return attrs.evolve(item, pressure=item.pressure * 2)

        store.dump([make_sample(0)], validator=doubled)
        assert next(iter(store.load(Sample))).pressure == 6000.0

    def test_a_validator_that_raises_aborts_the_write(self, store: JSONStore[Sample]) -> None:
        def refuse(item: Sample) -> Sample:
            raise ValueError("refused")

        with pytest.raises(StorageError, match="refused"):
            store.dump([make_sample(0)], validator=refuse)
        assert store.entries() == []

    def test_entries_of_a_store_that_was_never_written_are_empty(
        self, store: JSONStore[Sample]
    ) -> None:
        assert store.entries() == []

    def test_an_open_handle_writes_the_file_once_on_close(
        self, store: JSONStore[Sample], tmp_path: Path
    ) -> None:
        with store(mode="w"):
            store.dump([make_sample(0), make_sample(1)])
            assert [entry.idx for entry in store.entries()] == [0, 1]
        reopened = JSONStore[Sample](tmp_path / "samples.json")
        assert [item.step for item in reopened.load(Sample)] == [0, 1]

    def test_opening_in_write_mode_discards_existing_entries(
        self, store: JSONStore[Sample]
    ) -> None:
        store.dump([make_sample(0), make_sample(1)])
        with store(mode="w"):
            pass
        assert store.entries() == []

    def test_opening_in_append_mode_keeps_existing_entries(self, store: JSONStore[Sample]) -> None:
        store.dump([make_sample(0)])
        with store(mode="a"):
            assert [entry.idx for entry in store.entries()] == [0]
        assert [item.step for item in store.load(Sample)] == [0]


class TestStoreAnotherHostJustWrote:
    """A store that exists loads whole, though this host remembers its name as missing."""

    def test_the_file_is_read_after_the_directory_is_refreshed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "data.json"
        store: JSONStore[Sample] = JSONStore(path)
        store.dump([make_sample(step=3)])
        real_exists = Path.exists
        real_open = os.open
        refreshed: list[bool] = []

        def exists(self: Path, **kwargs: typing.Any) -> bool:
            if self == path and not refreshed:
                return False
            return real_exists(self, **kwargs)

        def open_directory(name: typing.Any, flags: int, *rest: typing.Any) -> int:
            if Path(name) == tmp_path:
                refreshed.append(True)
            return real_open(name, flags, *rest)

        monkeypatch.setattr(Path, "exists", exists)
        monkeypatch.setattr(os, "open", open_directory)
        assert len(store.entries()) == 1
