"""Tests for `bores.simulation.ensemble.results.states`."""

import multiprocessing
import pickle
import shutil
import threading
import typing
from pathlib import Path

import numpy as np
import pytest

from bores.precision import Precision
from bores.blackoil.state import BlackOilModelState
from bores.errors import ValidationError
from bores.simulation.case.run import run_case
from bores.simulation.ensemble.executors.attempts import clear_member_directory
from bores.simulation.ensemble.results.files import ResultFiles
from bores.simulation.ensemble.results.states import (
    MemberStates,
    StateOutput,
    StateWriteError,
    StateWriter,
    get_states_file,
)
from tests.simulation.factories import (
    build_case,
    keep_even_steps,
    refuse_step_three,
    write_states_until_killed,
)


@pytest.fixture(scope="module")
def states() -> list[BlackOilModelState]:
    """The states of a short run, in double precision."""
    return [update.state for update in run_case(build_case(), yield_states=True)]


def write_all(
    *, directory: Path, output: StateOutput, states: list[BlackOilModelState]
) -> StateWriter:
    """Writes the states and closes the writer."""
    writer = StateWriter(output=output, directory=directory)
    for state in states:
        writer.write(state=state)
    assert writer.close() is None
    return writer


class TestStateOutput:
    """What a member is asked to write is checked before any member runs."""

    @pytest.mark.parametrize(
        "settings",
        [
            {"format": "json"},
            {"on_write_error": "retry"},
            {"precision": np.int32},
            {"batch_size": 0},
            {"minimum_free_space": -1},
            {"checkpoint_interval": 0},
            {"checkpoint_store": "zarr"},
            {"format_options": {"no_such_option": 1}},
            {"select": "everything"},
        ],
        ids=lambda settings: next(iter(settings)),
    )
    def test_a_setting_that_cannot_work_is_refused(self, settings: dict[str, typing.Any]) -> None:
        with pytest.raises(ValidationError):
            StateOutput(**settings)

    @pytest.mark.parametrize("name", ["select", "save", "validator", "meta"])
    def test_a_function_that_cannot_be_sent_to_a_worker_is_refused_and_named(
        self, name: str
    ) -> None:
        with pytest.raises(ValidationError, match=f"`{name}`.*picklable"):
            StateOutput(**{name: lambda value: True})

    def test_module_level_functions_are_accepted_and_the_output_pickles(self) -> None:
        output = StateOutput(
            select=keep_even_steps, save=keep_even_steps, validator=refuse_step_three
        )
        assert pickle.loads(pickle.dumps(output)) == output

    @pytest.mark.parametrize("steps", [[3, 1, 3], (2,), {5}])
    def test_chosen_steps_are_a_set_of_numbers(self, steps: typing.Collection[int]) -> None:
        assert StateOutput(select=steps).select == frozenset(steps)

    def test_a_numpy_bool_is_a_switch(self) -> None:
        assert StateOutput(select=np.bool_(True)).select is True

    def test_the_precision_of_the_run_is_kept_unless_one_is_given(self) -> None:
        assert StateOutput().precision is None
        assert StateOutput(precision="float32").precision is Precision.SINGLE

    def test_checkpoints_are_in_the_format_of_the_states_unless_another_is_given(self) -> None:
        assert StateOutput(checkpoint_interval=2, format="hdf5").checkpoint_format == "hdf5"
        output = StateOutput(checkpoint_interval=2, checkpoint_store="hdf5")
        assert output.checkpoint_format == "hdf5"
        assert StateOutput().checkpoint_format is None

    def test_the_memory_planned_grows_with_the_queue_and_shrinks_with_the_precision(self) -> None:
        base = StateOutput()
        assert StateOutput(max_queue_size=6).memory_per_cell > base.memory_per_cell
        assert StateOutput(precision="float32").memory_per_cell == base.memory_per_cell // 2


class TestWritingStates:
    """The states a member makes are in its store, in order, with their step and time."""

    @pytest.mark.parametrize("background_io", [True, False], ids=["thread", "inline"])
    @pytest.mark.parametrize("format", ["zarr", "hdf5"])
    def test_every_state_is_written_and_read_back_equal(
        self,
        tmp_path: Path,
        states: list[BlackOilModelState],
        format: str,
        background_io: bool,
    ) -> None:
        if format == "hdf5":
            pytest.importorskip("h5py")
        output = StateOutput(format=format, background_io=background_io)
        writer = write_all(directory=tmp_path, output=output, states=states)
        stored = MemberStates(path=writer.path)
        assert writer.saved_count == stored.count == len(states)
        assert stored.steps == tuple(state.step for state in states)
        assert stored.times == pytest.approx(tuple(state.time for state in states))
        last = stored.load_latest()
        np.testing.assert_array_equal(last.reservoir.pressure, states[-1].reservoir.pressure)
        assert last.step == states[-1].step

    def test_the_states_are_in_the_precision_of_the_run_unless_one_is_given(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        assert states[0].reservoir.pressure.dtype == np.float64
        for dtype, expected in ((None, np.float64), ("float32", np.float32)):
            directory = tmp_path / str(dtype)
            directory.mkdir()
            writer = write_all(
                directory=directory, output=StateOutput(precision=dtype), states=states[:2]
            )
            loaded = MemberStates(path=writer.path).load(step=1)
            assert loaded.reservoir.pressure.dtype == expected

    def test_a_state_in_single_precision_is_written_in_single_precision(
        self, tmp_path: Path
    ) -> None:
        case = build_case().update(output_precision="single")
        produced = [update.state for update in run_case(case, yield_states={0})]
        writer = write_all(directory=tmp_path, output=StateOutput(), states=produced)
        assert MemberStates(path=writer.path).load(step=0).reservoir.pressure.dtype == np.float32

    def test_only_the_states_that_meet_the_criterion_are_written(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = write_all(
            directory=tmp_path, output=StateOutput(save=keep_even_steps), states=states
        )
        assert MemberStates(path=writer.path).steps == tuple(
            state.step for state in states if state.step % 2 == 0
        )

    def test_values_to_keep_with_each_state_are_stored_beside_its_step(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = write_all(
            directory=tmp_path,
            output=StateOutput(meta=describe_step, background_io=False),
            states=states[:3],
        )
        records = MemberStates(path=writer.path).records
        assert [record.meta["parity"] for record in records] == ["even", "odd", "even"]
        assert [record.meta["step"] for record in records] == [0, 1, 2]

    def test_checkpoints_are_kept_in_a_store_of_their_own(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        output = StateOutput(checkpoint_interval=4, background_io=False)
        writer = write_all(directory=tmp_path, output=output, states=states)
        stored = MemberStates(path=writer.path, checkpoints=tmp_path / "states.checkpoints.zarr")
        assert [state.step for state in stored.stream().checkpoints()] == [
            state.step for state in states if (state.step + 1) % 4 == 0
        ]


def describe_step(state: BlackOilModelState) -> dict[str, typing.Any]:
    return {"parity": "even" if state.step % 2 == 0 else "odd"}


class TestFailedWrites:
    """What a member does when a state cannot be written is the setting's."""

    @pytest.fixture
    def failing(self) -> dict[str, typing.Any]:
        """Settings that make the write of the state of step 3 fail, inline so that it is at once."""
        return {"validator": refuse_step_three, "background_io": False}

    def test_raise_stops_the_writing_with_an_error_and_keeps_the_states_before(
        self, tmp_path: Path, states: list[BlackOilModelState], failing: dict[str, typing.Any]
    ) -> None:
        writer = StateWriter(output=StateOutput(**failing), directory=tmp_path)
        with pytest.raises(StateWriteError, match="step 3 is refused"):
            for state in states:
                writer.write(state=state)
        writer.close()
        assert MemberStates(path=writer.path).steps == (0, 1, 2)
        assert writer.failure_count == 1

    def test_stop_asks_for_a_stop_and_writes_no_more(
        self, tmp_path: Path, states: list[BlackOilModelState], failing: dict[str, typing.Any]
    ) -> None:
        writer = StateWriter(
            output=StateOutput(on_write_error="stop", **failing), directory=tmp_path
        )
        for state in states:
            writer.write(state=state)
        assert writer.close() is None
        assert writer.stop_reason is not None and "step 3 is refused" in writer.stop_reason
        assert MemberStates(path=writer.path).steps == (0, 1, 2)

    def test_ignore_counts_the_failure_and_goes_on_with_the_next_state(
        self, tmp_path: Path, states: list[BlackOilModelState], failing: dict[str, typing.Any]
    ) -> None:
        writer = StateWriter(
            output=StateOutput(on_write_error="ignore", **failing), directory=tmp_path
        )
        for state in states:
            writer.write(state=state)
        assert writer.close() is None
        expected = tuple(state.step for state in states if state.step != 3)
        assert MemberStates(path=writer.path).steps == expected
        assert writer.failure_count == 1
        assert writer.describe_failures() is not None
        assert writer.stop_reason is None

    def test_a_failure_in_the_thread_is_found_by_a_later_write_and_ignored_or_raised(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = StateWriter(
            output=StateOutput(validator=refuse_step_three, on_write_error="ignore"),
            directory=tmp_path,
        )
        for state in states:
            writer.write(state=state)
        assert writer.close() is None
        written = MemberStates(path=writer.path).steps
        assert written[:3] == (0, 1, 2)
        assert 3 not in written and written[-1] == states[-1].step
        assert writer.failure_count >= 1

    def test_a_failure_in_the_thread_is_raised_by_a_later_write_or_by_the_close(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = StateWriter(output=StateOutput(validator=refuse_step_three), directory=tmp_path)
        raised = False
        try:
            for state in states:
                writer.write(state=state)
        except StateWriteError:
            raised = True
        error = writer.close()
        assert raised or isinstance(error, StateWriteError)
        assert MemberStates(path=writer.path).steps[:3] == (0, 1, 2)

    @pytest.mark.parametrize("on_write_error", ["raise", "stop", "ignore"])
    def test_a_disk_without_room_for_a_state_is_a_failed_write_and_nothing_is_written(
        self, tmp_path: Path, states: list[BlackOilModelState], on_write_error: str
    ) -> None:
        output = StateOutput(minimum_free_space=2**62, on_write_error=on_write_error)
        writer = StateWriter(output=output, directory=tmp_path)
        if on_write_error == "raise":
            with pytest.raises(StateWriteError, match="must stay free"):
                writer.write(state=states[0])
        else:
            writer.write(state=states[0])
            writer.write(state=states[1])
        assert writer.close() is None
        assert not writer.path.exists()
        assert writer.failure_count >= 1 and writer.saved_count == 0

    def test_a_disk_with_room_is_not_in_the_way(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = write_all(
            directory=tmp_path, output=StateOutput(minimum_free_space=0), states=states[:2]
        )
        assert writer.failure_count == 0


class TestReadingStates:
    """A reader asks for the steps and times without reading the arrays."""

    @pytest.fixture
    def stored(self, tmp_path: Path, states: list[BlackOilModelState]) -> MemberStates:
        writer = write_all(directory=tmp_path, output=StateOutput(), states=states)
        return MemberStates(path=writer.path)

    def test_a_state_is_found_by_its_step(self, stored: MemberStates) -> None:
        assert stored.load(step=5).step == 5

    def test_a_state_is_found_by_the_time_nearest_to_it(self, stored: MemberStates) -> None:
        last = stored.steps[-1]
        wanted = stored.times[-1]
        assert stored.load(time=wanted + 1e-6).step == last

    def test_a_time_farther_than_the_tolerance_finds_nothing(self, stored: MemberStates) -> None:
        with pytest.raises(ValidationError, match="within"):
            stored.load(time=1e6, tolerance=1.0)

    def test_a_step_that_was_not_written_is_named_with_those_that_were(
        self, stored: MemberStates
    ) -> None:
        with pytest.raises(ValidationError, match="Steps written"):
            stored.load(step=10_000)

    @pytest.mark.parametrize("arguments", [{}, {"step": 1, "time": 1.0}])
    def test_exactly_one_of_step_and_time_is_needed(
        self, stored: MemberStates, arguments: dict[str, typing.Any]
    ) -> None:
        with pytest.raises(ValidationError, match="either"):
            stored.load(**arguments)

    def test_iteration_reads_the_chosen_steps_in_the_order_written(
        self, stored: MemberStates
    ) -> None:
        assert [state.step for state in stored.iterate(steps=[4, 2])] == [2, 4]

    def test_iterating_the_handle_reads_every_state_in_the_order_of_the_steps(
        self, stored: MemberStates
    ) -> None:
        steps = [state.step for state in stored]
        assert steps == sorted(steps) == list(stored.steps)

    def test_a_pass_sees_only_the_states_written_when_it_started(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = write_all(directory=tmp_path, output=StateOutput(), states=states[:4])
        stored = MemberStates(path=writer.path)
        reader = iter(stored)
        more = StateWriter(output=StateOutput(), directory=tmp_path)
        for state in states[4:]:
            more.write(state=state)
        assert more.close() is None
        assert [state.step for state in reader] == [0, 1, 2, 3]
        assert stored.count == len(states)

    def test_a_damaged_state_is_an_error_when_the_pass_reaches_it(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = write_all(directory=tmp_path, output=StateOutput(), states=states[:3])
        stored = MemberStates(path=writer.path)
        reader = iter(stored)
        shutil.rmtree(writer.path / "entry_0000000001")
        reached = []
        with pytest.raises(IndexError):
            for state in reader:
                reached.append(state.step)
        assert reached == [0]

    def test_a_store_with_no_state_gives_nothing(self, tmp_path: Path) -> None:
        StateWriter(output=StateOutput(), directory=tmp_path).close()
        assert not (tmp_path / "states.zarr").exists()
        with pytest.raises(ValidationError, match="no states"):
            iter(MemberStates(path=tmp_path / "states.zarr"))

    def test_the_stream_is_a_data_stream_that_can_be_cut_short(self, stored: MemberStates) -> None:
        stream = stored.stream()
        assert stream.last() is not None and stream.last().step == stored.steps[-1]
        reached = list(stream.until(lambda state: state.step >= 2))
        assert [state.step for state in reached] == [0, 1, 2]

    def test_states_that_are_not_there_are_an_error_that_says_where(self, tmp_path: Path) -> None:
        missing = MemberStates(path=tmp_path / "states.zarr")
        assert not missing.exists
        with pytest.raises(ValidationError, match="no states"):
            assert missing.count == 0

    def test_a_reader_never_sees_damage_while_the_writer_goes_on(
        self, tmp_path: Path, states: list[BlackOilModelState]
    ) -> None:
        writer = StateWriter(output=StateOutput(), directory=tmp_path)
        done = threading.Event()
        errors: list[BaseException] = []
        counts: list[int] = []

        def read() -> None:
            stored = MemberStates(path=writer.path)
            try:
                while not done.is_set():
                    if not stored.exists:
                        continue
                    counts.append(stored.count)
                    if counts[-1]:
                        stored.load_latest()
            except BaseException as error:
                errors.append(error)

        reader = threading.Thread(target=read)
        reader.start()
        try:
            for _ in range(3):
                for state in states:
                    writer.write(state=state)
        finally:
            assert writer.close() is None
            done.set()
            reader.join(timeout=60)
        assert not errors
        assert counts == sorted(counts)
        assert MemberStates(path=writer.path).count == 3 * len(states)


class TestAWriterThatIsKilled:
    """A process killed while it writes leaves the states it had written, and nothing else."""

    @pytest.fixture
    def killed(self, tmp_path: Path, states: list[BlackOilModelState]) -> tuple[Path, int]:
        """The directory a writer was killed in, and the last step it told of."""
        context = multiprocessing.get_context("spawn")
        receiver, sender = context.Pipe(duplex=False)
        process = context.Process(
            target=write_states_until_killed,
            kwargs={
                "directory": str(tmp_path),
                "state_bytes": pickle.dumps(states[-1]),
                "connection": sender,
            },
        )
        process.start()
        sender.close()
        told = -1
        try:
            while told < 5:
                told = receiver.recv()
        finally:
            process.kill()
            process.join(timeout=60)
        return tmp_path, told

    def test_every_state_it_told_of_is_readable_and_no_other_is_damaged(
        self, killed: tuple[Path, int]
    ) -> None:
        directory, told = killed
        stored = MemberStates(path=directory / get_states_file(stem="states", format="zarr"))
        assert stored.count >= told + 1
        loaded = [state.step for state in stored]
        assert loaded == list(range(len(loaded)))

    def test_the_next_attempt_clears_what_was_left(self, killed: tuple[Path, int]) -> None:
        directory, _ = killed
        clear_member_directory(directory=directory, files=ResultFiles())
        assert not any(path.name.startswith("states") for path in directory.iterdir())
