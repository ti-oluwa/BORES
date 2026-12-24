"""Tests for `bores.serde.stream`."""

import gc
import logging
import subprocess
import sys
import textwrap
import threading
import time
import typing
import weakref
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.errors import StreamError
from bores.serde import DataStream, Serializable
from bores.serde.stores.hdf5 import HDF5Store
from bores.serde.stores.zarr import ZarrStore
from bores.types import FloatArray, OneDimension, ThreeDimensions
from tests.serde.factories import Sample, make_sample

LARGE_ARRAYS: ThreeDimensions = (40, 40, 10)
"""Two float64 arrays of this shape hold about 0.25 MB."""

WORKER_THREAD_NAME = "stream-io-worker"


def produce(count: int, *, shape: ThreeDimensions = (4, 4, 2)) -> typing.Iterator[Sample]:
    for step in range(count):
        yield make_sample(step=step, shape=shape)


def saved_steps(store: HDF5Store) -> list[int]:
    return [sample.step for sample in store.load(Sample)]


def worker_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name == WORKER_THREAD_NAME]


def run_with_timeout(function: typing.Callable[[], None], *, seconds: float = 20.0) -> None:
    """Runs `function` in a thread and fails the test, instead of hanging it, if it never returns."""
    outcome: dict[str, BaseException] = {}

    def target() -> None:
        try:
            function()
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"did not finish within {seconds}s (deadlock)"
    if "error" in outcome:
        raise outcome["error"]


class FailingStore(HDF5Store):
    """Refuses to append the entries from a given step on."""

    FAIL_FROM_STEP = 2

    def append(self, item: Sample, validator=None, meta=None):  # type: ignore[no-untyped-def]
        if item.step >= self.FAIL_FROM_STEP:
            raise OSError("disk full")
        return super().append(item, validator=validator, meta=meta)


class InterruptedStore(HDF5Store):
    """Is interrupted, as by Ctrl-C, while it writes one step, once."""

    INTERRUPTED_STEP = 2

    def __init__(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)
        self.interrupted = False

    def append(self, item: Sample, validator=None, meta=None):  # type: ignore[no-untyped-def]
        if item.step == self.INTERRUPTED_STEP and not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt
        return super().append(item, validator=validator, meta=meta)


@pytest.fixture
def store(tmp_path: Path) -> HDF5Store:
    return HDF5Store(tmp_path / "stream.h5")


@pytest.fixture(params=[False, True], ids=["sync", "background"])
def background_io(request: pytest.FixtureRequest) -> bool:
    return request.param


class TestSaving:
    """The stream saves what passes through it, in batches."""

    def test_every_item_is_saved(self, store: HDF5Store, background_io: bool) -> None:
        stream = DataStream(
            Sample, source=produce(11), store=store, batch_size=4, background_io=background_io
        )
        with stream:
            assert [item.step for item in stream] == list(range(11))
        assert saved_steps(store) == list(range(11))

    def test_the_save_predicate_selects_what_is_saved(self, store: HDF5Store) -> None:
        stream = DataStream(
            Sample, source=produce(10), store=store, save=lambda item: item.step % 3 == 0
        )
        with stream:
            stream.drain()
        assert saved_steps(store) == [0, 3, 6, 9]

    def test_changes_the_consumer_makes_to_an_item_are_saved(self, store: HDF5Store) -> None:
        with DataStream(Sample, source=produce(5), store=store, batch_size=2) as stream:
            for item in stream:
                item.label = f"seen-{item.step}"
        assert [sample.label for sample in store.load(Sample)] == [f"seen-{n}" for n in range(5)]

    def test_replaying_after_the_stream_is_closed_reads_the_store(self, store: HDF5Store) -> None:
        stream = DataStream(Sample, source=produce(4), store=store, batch_size=2)
        stream.drain()
        stream.close()
        assert [item.step for item in stream] == [0, 1, 2, 3]
        assert stream.last().step == 3  # type: ignore[union-attr]

    def test_replaying_does_not_run_the_save_validator_again(self, store: HDF5Store) -> None:
        def stamp(item: Sample) -> Sample:
            item.label += "!"
            return item

        stream = DataStream(Sample, source=produce(2), store=store, validator=stamp)
        stream.drain()
        stream.close()
        assert [item.label for item in stream] == [f"state-{n}!" for n in range(2)]


class TestPut:
    """Items that do not come from the source are saved like those that do."""

    def test_the_items_are_saved_in_order(self, store: HDF5Store, background_io: bool) -> None:
        with DataStream(Sample, store=store, batch_size=2, background_io=background_io) as stream:
            for sample in produce(5):
                stream.put(sample)
        assert saved_steps(store) == list(range(5))
        assert stream.saved_count == 5

    def test_the_save_predicate_and_the_checkpoints_apply(self, tmp_path: Path) -> None:
        store = HDF5Store(tmp_path / "data.h5")
        checkpoints = HDF5Store(tmp_path / "checkpoints.h5")
        with DataStream(
            Sample,
            store=store,
            save=lambda sample: sample.step % 2 == 0,
            checkpoint_store=checkpoints,
            checkpoint_interval=2,
        ) as stream:
            for sample in produce(4):
                stream.put(sample)
        assert saved_steps(store) == [0, 2]
        assert saved_steps(checkpoints) == [1, 3]

    def test_a_stream_that_cannot_save_refuses_items(self, store: HDF5Store) -> None:
        with pytest.raises(StreamError, match="no store"):
            DataStream(Sample, source=produce(1)).put(make_sample())
        stream = DataStream(Sample, store=store)
        stream.close()
        with pytest.raises(StreamError, match="closed"):
            stream.put(make_sample())

    def test_a_failed_background_write_is_raised_by_a_later_put(self, tmp_path: Path) -> None:
        stream = DataStream(
            Sample,
            store=FailingStore(tmp_path / "data.h5"),
            batch_size=1,
            background_io=True,
        )

        def fill() -> None:
            for sample in produce(1000):
                stream.put(sample)

        with pytest.raises(StreamError, match="disk full"):
            run_with_timeout(fill)
        with pytest.raises(StreamError):
            stream.close()


class TestLeavingTheLoopEarly:
    """The item the consumer stopped on is saved too."""

    def test_until_saves_the_item_that_ended_the_run(
        self, store: HDF5Store, background_io: bool
    ) -> None:
        stream = DataStream(
            Sample, source=produce(10), store=store, batch_size=3, background_io=background_io
        )
        with stream:
            reached = [item.step for item in stream.until(lambda item: item.step == 6)]
        assert reached[-1] == 6
        assert saved_steps(store) == [0, 1, 2, 3, 4, 5, 6]

    def test_break_saves_the_last_item_handed_out(
        self, store: HDF5Store, background_io: bool
    ) -> None:
        stream = DataStream(
            Sample, source=produce(10), store=store, batch_size=3, background_io=background_io
        )
        with stream:
            for item in stream:
                if item.step == 4:
                    break
        assert saved_steps(store) == [0, 1, 2, 3, 4]

    def test_an_error_in_the_loop_still_saves_what_was_processed(
        self, store: HDF5Store, background_io: bool
    ) -> None:
        stream = DataStream(
            Sample, source=produce(10), store=store, batch_size=3, background_io=background_io
        )
        with pytest.raises(RuntimeError, match="boom"):
            with stream:
                for item in stream:
                    if item.step == 5:
                        raise RuntimeError("boom")
        assert saved_steps(store) == [0, 1, 2, 3, 4, 5]

    def test_close_saves_the_batch_of_a_stream_not_used_as_a_context_manager(
        self, store: HDF5Store
    ) -> None:
        stream = DataStream(Sample, source=produce(10), store=store, batch_size=100)
        for item in stream:
            if item.step == 2:
                break
        assert saved_steps(store) == []  # still waiting in the batch
        stream.close()
        assert saved_steps(store) == [0, 1, 2]


class TestCheckpoints:
    """Checkpoints are taken on their own schedule."""

    def test_they_do_not_depend_on_the_save_predicate(
        self, tmp_path: Path, store: HDF5Store
    ) -> None:
        checkpoints = HDF5Store(tmp_path / "checkpoints.h5")
        stream = DataStream(
            Sample,
            source=produce(6),
            store=store,
            save=lambda item: (
                item.step != 1
            ),  # the 2nd item is not saved, but still due a checkpoint
            checkpoint_store=checkpoints,
            checkpoint_interval=2,
        )
        with stream:
            stream.drain()
        assert saved_steps(checkpoints) == [1, 3, 5]


class TestFailedCheckpoints:
    """A checkpoint that cannot be saved is logged by default and raised on request."""

    @staticmethod
    def _stream(tmp_path: Path, *, raise_on_checkpoint_error: bool) -> DataStream:
        return DataStream(
            Sample,
            source=produce(4),
            checkpoint_store=FailingStore(tmp_path / "checkpoints.h5"),
            checkpoint_interval=1,
            raise_on_checkpoint_error=raise_on_checkpoint_error,
        )

    def test_the_default_keeps_going(self, tmp_path: Path) -> None:
        with self._stream(tmp_path, raise_on_checkpoint_error=False) as stream:
            assert len(list(stream)) == 4

    def test_raising_stops_the_stream(self, tmp_path: Path) -> None:
        with pytest.raises(StreamError, match="checkpoint"):
            with self._stream(tmp_path, raise_on_checkpoint_error=True) as stream:
                list(stream)


class TestDefaultBatchMemory:
    """A large batch size cannot hold unbounded memory unless the limit is lifted."""

    def test_a_limit_is_set_by_default(self) -> None:
        assert DataStream(Sample, source=produce(1)).max_batch_memory_usage is not None

    def test_the_limit_can_be_lifted(self) -> None:
        stream = DataStream(Sample, source=produce(1), max_batch_memory_usage=None)
        assert stream.max_batch_memory_usage is None


class TestBackgroundWriter:
    """`background_io=True` writes on a worker thread that is always stopped."""

    def test_no_thread_exists_until_something_is_written(self, store: HDF5Store) -> None:
        stream = DataStream(
            Sample, source=produce(3), store=store, batch_size=10, background_io=True
        )
        assert worker_threads() == []
        stream.drain()  # 3 items, less than a batch: the final flush starts the worker
        assert len(worker_threads()) == 1
        stream.close()
        assert worker_threads() == []

    def test_close_after_the_stream_is_consumed_saves_and_stops_the_worker(
        self, store: HDF5Store
    ) -> None:
        # `close()` did nothing once the stream was consumed: no wait, no stop, no data.
        stream = DataStream(
            Sample, source=produce(7), store=store, batch_size=3, background_io=True
        )
        stream.drain()
        stream.close()
        assert saved_steps(store) == list(range(7))
        assert worker_threads() == []
        stream.close()  # a second call changes nothing

    def test_a_slow_disk_makes_the_stream_wait_instead_of_failing(self, tmp_path: Path) -> None:
        class SlowStore(HDF5Store):
            def append(self, item, validator=None, meta=None):  # type: ignore[no-untyped-def]
                time.sleep(0.05)
                return super().append(item, validator=validator, meta=meta)

        slow = SlowStore(tmp_path / "slow.h5")
        stream = DataStream(
            Sample,
            source=produce(8),
            store=slow,
            batch_size=1,
            background_io=True,
            max_queue_size=1,
            queue_timeout=0.02,
        )
        with stream:
            stream.drain()
        assert saved_steps(slow) == list(range(8))

    @pytest.mark.parametrize(("limit", "most_waiting"), [(0.6, 2), (0.1, 1)])
    def test_batches_wait_until_the_memory_in_the_queue_is_within_its_limit(
        self, tmp_path: Path, limit: float, most_waiting: int
    ) -> None:
        # Each item is a batch of 0.25 MB. One that is over the limit by itself still gets through
        written: list[int] = []
        ahead: list[int] = []

        class CountingStore(HDF5Store):
            def append(self, item, validator=None, meta=None):  # type: ignore[no-untyped-def]
                time.sleep(0.01)
                written.append(item.step)
                return super().append(item, validator=validator, meta=meta)

        stream = DataStream(
            Sample,
            store=CountingStore(tmp_path / "data.h5"),
            batch_size=1,
            background_io=True,
            max_queue_memory_usage=limit,
        )
        with stream:
            for sample in produce(8, shape=LARGE_ARRAYS):
                stream.put(sample)
                ahead.append(sample.step + 1 - len(written))
        assert written == list(range(8))
        assert max(ahead) <= most_waiting

    def test_a_failing_write_raises_instead_of_deadlocking(self, tmp_path: Path) -> None:
        # The worker died with batches still queued and the run waited for them for ever.
        failing = FailingStore(tmp_path / "failing.h5")

        def run() -> None:
            stream = DataStream(
                Sample, source=produce(12), store=failing, batch_size=1, background_io=True
            )
            with stream:
                stream.drain()

        with pytest.raises(StreamError, match="disk full") as caught:
            run_with_timeout(run)
        assert "items were not saved" in str(caught.value)
        assert worker_threads() == []


_EXIT_SCRIPT = textwrap.dedent(
    """
    import sys

    import attrs
    import numpy as np

    from bores.serde import DataStream, Serializable
    from bores.serde.stores.hdf5 import HDF5Store

    @attrs.define
    class Item(Serializable):
        step: int
        values: np.ndarray

    def produce():
        for step in range(6):
            yield Item(step=step, values=np.arange(4.0) + step)

    path, mode = sys.argv[1], sys.argv[2]
    stream = DataStream(Item, source=produce(), store=HDF5Store(path), batch_size=2, background_io=True)
    stream.drain()
    if mode == "close":
        stream.close()
    print("script reached its end", flush=True)
    """
)


class TestInterpreterExit:
    """A process that used a stream always exits, and loses nothing."""

    @pytest.mark.parametrize("mode", ["close", "forgot_to_close"])
    def test_the_interpreter_exits_and_the_data_is_saved(self, tmp_path: Path, mode: str) -> None:
        # A non-daemon worker thread kept the interpreter from ever exiting in both cases.
        path = tmp_path / "exit.h5"
        result = subprocess.run(
            [sys.executable, "-c", _EXIT_SCRIPT, str(path), mode],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr
        assert "script reached its end" in result.stdout
        assert HDF5Store(path).count() == 6

    def test_streams_are_not_kept_alive_by_the_exit_hook(self, store: HDF5Store) -> None:
        finished = DataStream(Sample, source=produce(2), store=store)
        finished_reference = weakref.ref(finished)
        finished.drain()
        finished.close()
        del finished

        abandoned = DataStream(Sample, source=produce(2), store=store)
        abandoned_reference = weakref.ref(abandoned)
        del abandoned

        gc.collect()
        assert finished_reference() is None
        assert abandoned_reference() is None


class TestReplayAfterUnfinishedWrites:
    """A replay or a second loop gives what the stream holds, or says why it cannot."""

    def test_an_item_that_was_put_and_not_flushed_is_replayed(self, tmp_path: Path) -> None:
        store = HDF5Store(tmp_path / "put.h5")
        stream = DataStream(Sample, store=store, batch_size=10)
        stream.put(make_sample(step=0))
        assert [item.step for item in stream.replay()] == [0]
        assert [item.step for item in stream] == [0]

    def test_a_replay_waits_for_the_background_worker(self, tmp_path: Path) -> None:
        store = HDF5Store(tmp_path / "background.h5")
        with DataStream(Sample, store=store, batch_size=1, background_io=True) as stream:
            for step in range(30):
                stream.put(make_sample(step=step))
            assert [item.step for item in stream.replay()] == list(range(30))

    def test_an_item_left_in_the_batch_is_not_replayed_when_auto_save_is_off(
        self, tmp_path: Path
    ) -> None:
        stream = DataStream(
            Sample, store=HDF5Store(tmp_path / "manual.h5"), batch_size=10, auto_save=False
        )
        stream.put(make_sample(step=0))
        assert list(stream.replay()) == []
        stream.flush()
        assert [item.step for item in stream.replay()] == [0]

    def test_a_second_loop_after_an_early_exit_says_the_source_is_used(
        self, tmp_path: Path
    ) -> None:
        stream = DataStream(
            Sample,
            source=produce(5),
            store=HDF5Store(tmp_path / "break.h5"),
            batch_size=1,
            auto_replay=False,
        )
        iterator = iter(stream)
        next(iterator)
        iterator.close()
        with pytest.raises(StreamError, match="consumed"):
            list(stream)

    def test_a_second_loop_after_an_early_exit_replays_what_was_saved(
        self, tmp_path: Path
    ) -> None:
        stream = DataStream(
            Sample, source=produce(5), store=HDF5Store(tmp_path / "break.h5"), batch_size=1
        )
        iterator = iter(stream)
        next(iterator)
        next(iterator)
        iterator.close()
        assert [item.step for item in stream] == [0, 1]


class TestMemoryEstimate:
    """The size the stream counts for an item is near what the item holds."""

    @staticmethod
    def estimate(value: typing.Any) -> float:
        """Megabytes counted for a value."""
        return DataStream(Sample, source=iter(()))._estimate_item_size(value)  # type: ignore[arg-type]

    def test_a_long_list_of_long_strings_counts_the_text(self) -> None:
        assert self.estimate(["x" * 1000] * 20_000) == pytest.approx(20.0, rel=0.1)

    def test_a_long_list_of_numbers_counts_eight_bytes_each(self) -> None:
        assert self.estimate([1.5] * 20_000) == pytest.approx(20_000 * 16 / 2**20, rel=0.1)

    def test_an_array_in_deeply_nested_containers_is_counted(self) -> None:
        nested: typing.Any = np.zeros(1_000_000)
        for _ in range(8):
            nested = [nested]
        assert self.estimate(nested) == pytest.approx(8.0, rel=0.05)


class TestManyStatesInOneZarrStore:
    """One member writes all its states to one Zarr store with `put`, and reads them cheaply."""

    def test_a_thousand_puts_are_all_there_and_found_by_index(self, tmp_path: Path) -> None:
        store = ZarrStore(tmp_path / "member.zarr")
        with DataStream(Sample, store=store, batch_size=1) as stream:
            for step in range(1000):
                stream.put(make_sample(step=step))
        assert (store.count(), store.max_index()) == (1000, 999)
        assert [sample.step for sample in store.load(Sample, indices=[0, 500, 999])] == [
            0,
            500,
            999,
        ]
        assert stream.progress()["saved_count"] == 1000

    def test_a_reader_sees_the_finished_states_while_the_member_writes(
        self, tmp_path: Path
    ) -> None:
        store = ZarrStore(tmp_path / "member.zarr")
        with DataStream(Sample, store=store, batch_size=1) as stream:
            for step in range(5):
                stream.put(make_sample(step=step))
            reader = ZarrStore(tmp_path / "member.zarr")
            assert [sample.step for sample in reader.load(Sample)] == [0, 1, 2, 3, 4]


class TestFailedWrites:
    """A write that fails is reported, and what was not written is not lost silently."""

    def test_a_failing_flush_keeps_the_items_that_were_not_written(self, tmp_path: Path) -> None:
        stream = DataStream(
            Sample, source=produce(6), store=FailingStore(tmp_path / "f.h5"), batch_size=100
        )
        with pytest.raises(OSError, match="disk full"):
            stream.drain()  # the final flush writes steps 0 and 1, then fails
        assert [item.step for item in stream.get_pending_batch()] == [2, 3, 4, 5]
        assert stream.progress()["saved_count"] == 2

    def test_an_interrupted_flush_writes_no_item_twice(self, tmp_path: Path) -> None:
        store = InterruptedStore(tmp_path / "f.h5")
        stream = DataStream(Sample, source=produce(5), store=store, batch_size=100)
        with pytest.raises(KeyboardInterrupt):
            stream.drain()  # the final flush writes steps 0 and 1, then is interrupted
        assert stream.progress()["saved_count"] == 2
        stream.close()  # the flush that closing does writes what is left
        assert saved_steps(store) == [0, 1, 2, 3, 4]
        assert stream.progress()["saved_count"] == 5

    def test_a_failure_while_closing_is_raised(self, tmp_path: Path) -> None:
        stream = DataStream(
            Sample, source=produce(6), store=FailingStore(tmp_path / "f.h5"), batch_size=100
        )
        for item in stream:
            if item.step == 3:
                break
        with pytest.raises(OSError, match="disk full"):
            stream.close()


class TestConfiguration:
    """Settings that do nothing useful are reported once, and sensible defaults are quiet."""

    def test_the_default_save_flag_does_not_warn_without_a_store(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="bores.serde.stream"):
            DataStream(Sample, source=produce(2))
        assert caplog.records == []

    def test_a_save_predicate_without_a_store_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="bores.serde.stream"):
            DataStream(Sample, source=produce(2), save=lambda item: True)
        assert any("`save` provided" in record.message for record in caplog.records)

    def test_the_checkpoint_store_cannot_be_the_data_store(self, tmp_path: Path) -> None:
        shared = HDF5Store(tmp_path / "shared.h5")
        with pytest.raises(StreamError, match="different store"):
            DataStream(
                Sample,
                source=produce(2),
                store=shared,
                checkpoint_store=shared,
                checkpoint_interval=1,
            )


@attrs.define
class Holder(Serializable):
    """An item that holds arrays at different depths, and a property that must never run."""

    arrays: list[FloatArray[OneDimension]]
    named: dict[str, FloatArray[OneDimension]]

    @property
    def expensive(self) -> FloatArray[OneDimension]:
        raise AssertionError("properties must not be evaluated when measuring")


@attrs.define
class Report(Serializable):
    """An item with no arrays at all: text, bytes and a list of records."""

    text: str
    blob: bytes
    rows: list[dict[str, float]]


class TestBatchMemoryWithoutArrays:
    """Items made of text, bytes and records count towards the batch limit too."""

    def test_text_bytes_and_records_are_counted(self, tmp_path: Path) -> None:
        def reports() -> typing.Iterator[Report]:
            for _ in range(3):
                yield Report(text="x" * 1_000_000, blob=b"y" * 500_000, rows=[{"v": 1.0}] * 10)

        stream = DataStream(
            Report,
            source=reports(),
            store=HDF5Store(tmp_path / "reports.h5"),
            batch_size=100,
            max_batch_memory_usage=500.0,
        )
        iterator = iter(stream)
        next(iterator)
        next(iterator)
        assert stream.progress()["memory_usage"] >= 1.4  # about 1.5 MB of text and bytes
        iterator.close()
        stream.close()


class TestBatchMemory:
    """`max_batch_memory_usage` bounds the memory the unwritten batch can hold."""

    def test_the_batch_is_flushed_early_when_it_gets_too_big(self, store: HDF5Store) -> None:
        stream = DataStream(
            Sample,
            source=produce(6, shape=LARGE_ARRAYS),
            store=store,
            batch_size=1000,
            max_batch_memory_usage=0.4,
        )
        with stream:
            saved_while_running = [stream.progress()["saved_count"] for _ in stream]
        assert max(saved_while_running) > 0  # flushed before the stream ended
        assert saved_steps(store) == list(range(6))

    def test_progress_counts_the_arrays_the_batch_holds(self, store: HDF5Store) -> None:
        stream = DataStream(
            Sample,
            source=produce(3, shape=LARGE_ARRAYS),
            store=store,
            batch_size=100,
            max_batch_memory_usage=500.0,
        )
        iterator = iter(stream)
        next(iterator)
        next(iterator)  # the first item is batched when the second is asked for
        progress = stream.progress()
        assert progress["batch_pending"] == 1
        pressure_and_saturation = 2 * 40 * 40 * 10 * 8 / 1024 / 1024
        profiles = 2 * 8 * 8 / 1024 / 1024
        assert progress["memory_usage"] == pytest.approx(
            pressure_and_saturation + profiles, rel=0.01
        )
        iterator.close()
        stream.close()

    def test_measuring_follows_nested_arrays_and_never_runs_properties(
        self, tmp_path: Path
    ) -> None:
        def holders() -> typing.Iterator[Holder]:
            for _ in range(3):
                yield Holder(
                    arrays=[np.zeros(1024)],
                    named={"a": np.zeros(1024)},
                )

        stream = DataStream(
            Holder,
            source=holders(),
            store=HDF5Store(tmp_path / "holders.h5"),
            batch_size=100,
            max_batch_memory_usage=500.0,
        )
        iterator = iter(stream)
        next(iterator)
        next(iterator)
        # Two arrays, one list slot, and one mapping key (a slot and the one-character name)
        expected_bytes = 2 * 1024 * 8 + 8 + (8 + 1)
        assert stream.progress()["memory_usage"] == pytest.approx(expected_bytes / 1024 / 1024)
        iterator.close()
        stream.close()
