"""Tests for `bores.simulation.ensemble.executors.process`."""

import contextlib
import errno
import functools
import os
import signal
import subprocess
import sys
import tempfile
import threading
import types
import typing
from multiprocessing import Pipe
from multiprocessing.connection import Listener
from pathlib import Path

import numba
import numpy as np
import psutil
import pytest

import bores
import bores.simulation.ensemble.executors.process as process_executor
from bores.constants import Constants, ConstantsContext
from bores.errors import EnsembleError, ValidationError
from bores.precision import output_precision
from bores.simulation.control import RunGroup
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.executors.base import MemberEnded
from bores.simulation.ensemble.executors.process import ProcessExecutor
from bores.simulation.ensemble.executors.worker import (
    WINDOWS_INTERRUPTED,
    RunAssignment,
    WorkerProcess,
)
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.resources.planning import MEBIBYTE, WINDOWS_WORKER_LIMIT
from bores.simulation.ensemble.results.base import EnsembleEvent, EnsembleSummary, EnsembleUpdate
from bores.simulation.ensemble.results.files import EnsembleOutput
from bores.simulation.ensemble.scheduler import FailureKind, MemberState, SchedulerOptions
from bores.simulation.monitoring.metrics import Metric
from bores.types import Integer, UnitSystem
from bores.units import UnitSystemContext
from tests.simulation.ensemble.executors.factories import PLENTY, posix_only, windows_only
from tests.simulation.ensemble.factories import failure_of, summary_of
from tests.simulation.factories import (
    build_case,
    build_case_in_the_parents_context,
    build_failing_case,
    crash_the_first_time,
    drain,
    exit_at_once,
    fail_to_build,
    kill_own_process,
    leave_with_sys_exit,
    make_stop_waiter,
    raise_access_violation,
    read_process_id,
    read_storage_bytes,
    read_thread_count,
    read_worker_number,
    run_out_of_memory,
    start_an_ensemble,
    sum_gas_saturation,
    sum_pressure,
)

REPOSITORY = Path(__file__).parents[4]


def list_workers(process: psutil.Process | None = None) -> list[psutil.Process]:
    """The processes a process started, without the helper Python keeps until it ends. On Windows
    the interpreter of a virtual environment is a launcher, whose child is no worker."""
    workers = []
    for child in (process or psutil.Process()).children(recursive=True):
        try:
            command = " ".join(child.cmdline())
            is_worker = "resource_tracker" not in command
            if sys.platform == "win32":
                is_worker = "--multiprocessing-fork" in command
        except psutil.ZombieProcess:
            is_worker = True
        except psutil.NoSuchProcess:
            is_worker = False
        if is_worker:
            workers.append(child)
    return workers


def make_ensemble(*members: typing.Any, **options: typing.Any) -> Ensemble:
    """An ensemble for two workers of one thread that tells of every step."""
    settings = {"worker_count": 2, "thread_count": 1, "progress_interval": 0, **options}
    return Ensemble(members, executor="process", **settings)


@pytest.fixture
def no_leftovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> typing.Iterator[None]:
    """Fails a test that leaves a process, running or zombie, or a file."""
    temporary = tmp_path / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    descriptors = psutil.Process().num_fds() if sys.platform != "win32" else 0
    yield
    assert list_workers() == []
    assert list(temporary.glob("bores-jobs-*")) == []
    if sys.platform != "win32":
        # The helper process has a pipe of its own, from the first test on
        assert psutil.Process().num_fds() <= descriptors + 1


class TestExecutorSettings:
    def test_the_executor_takes_the_limits_of_the_ensemble(self) -> None:
        ensemble = make_ensemble(
            build_case, growth_limit=1.5, low_memory=7 * MEBIBYTE, exit_timeout=2.5
        )
        executor = ProcessExecutor(ensemble=ensemble)
        assert (executor.growth_limit, executor.low_memory, executor.exit_timeout) == (
            1.5,
            7 * MEBIBYTE,
            2.5,
        )


class TestPlanForTheMembersThatRun:
    """A resumed ensemble has only the members that did not finish to run."""

    def test_the_workers_are_planned_for_the_members_that_are_left(self) -> None:
        ensemble = make_ensemble(*[build_case] * 6, thread_count=1)
        executor = ProcessExecutor(ensemble=ensemble)
        assert executor.worker_count == 2
        executor.plan_for(members=ensemble.members[:1])
        assert executor.worker_count == 1
        executor.plan_for(members=ensemble.members)
        assert executor.worker_count == 2
        executor.plan_for(members=())
        assert executor.worker_count == 1


class TestWaiting:
    """What the executor waits on, and what ends the wait, on the platforms that differ."""

    @pytest.fixture
    def executor(self) -> typing.Iterator[ProcessExecutor]:
        executor = ProcessExecutor(ensemble=make_ensemble(build_case))
        executor.open(jobs={})
        yield executor
        executor._workers.clear()
        executor.close()

    @staticmethod
    def make_worker(*, exit_code: int = 0) -> typing.Any:
        """A worker that runs member `a`, without a process."""
        assignment = RunAssignment(member_id="a", run_id="e/a", attempt=1, path=Path("unused"))
        return types.SimpleNamespace(
            outbox=Pipe(duplex=False)[0],
            process=types.SimpleNamespace(sentinel=1),
            assignment=assignment,
            memory=0,
            end=lambda timeout: exit_code,
        )

    def test_the_most_workers_windows_gets_can_be_waited_for_at_once(
        self, executor: ProcessExecutor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        waited: list[typing.Any] = []

        def wait(sources: list[typing.Any], timeout: float | None) -> list[typing.Any]:
            waited.extend(sources)
            return []

        monkeypatch.setattr(process_executor, "wait_for_any", wait)
        executor._workers.extend(self.make_worker() for _ in range(WINDOWS_WORKER_LIMIT))
        assert executor.wait(timeout=0) == ()
        # Windows can wait on nothing but these
        pipe_type = type(executor._wake_reader)
        assert all(isinstance(source, (pipe_type, int)) for source in waited)
        assert len(waited) <= 60

    def test_a_ctrl_c_that_ends_the_wait_with_an_error_raises_as_elsewhere(
        self, executor: ProcessExecutor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def wait(sources: list[typing.Any], timeout: float | None) -> list[typing.Any]:
            executor.interrupts._on_signal(signal.SIGINT, None)
            raise InterruptedError(errno.EINTR, "interrupted")

        monkeypatch.setattr(process_executor, "wait_for_any", wait)
        with pytest.raises(KeyboardInterrupt):
            executor.wait(timeout=None)

    @pytest.mark.parametrize("interrupted", [False, True], ids=["by itself", "with the ensemble"])
    def test_a_worker_ended_by_ctrl_break_fails_its_member_only_if_the_ensemble_goes_on(
        self, interrupted: bool, executor: ProcessExecutor
    ) -> None:
        if interrupted:
            executor.interrupts._on_signal(signal.SIGTERM, None)
        worker = self.make_worker(exit_code=WINDOWS_INTERRUPTED)
        executor._workers.append(worker)
        executor._handle_exit(worker)
        assert len(executor._events) == (0 if interrupted else 1)

    @pytest.mark.parametrize(
        ("error", "kind"),
        [
            (OSError(errno.ENOSPC, "No space left on device"), FailureKind.BUILD),
            (MemoryError(), FailureKind.OUT_OF_MEMORY),
        ],
        ids=["full disk", "no memory"],
    )
    def test_a_job_that_cannot_be_written_fails_its_member_and_is_no_crash(
        self,
        error: Exception,
        kind: FailureKind,
        executor: ProcessExecutor,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def dump(*args: typing.Any, **options: typing.Any) -> None:
            raise error

        executor._jobs = {"a": types.SimpleNamespace(run_id="e/a")}  # type: ignore[dict-item]
        monkeypatch.setattr(process_executor.pickle, "dump", dump)
        executor.launch(member_id="a", attempt=1)
        (event,) = executor.wait(timeout=0)
        assert isinstance(event, MemberEnded)
        assert event.status is MemberState.FAILED
        assert failure_of(event).kind is kind
        assert "could not be written" in failure_of(event).message

    @pytest.mark.parametrize("number", [errno.EPIPE, errno.EINVAL])
    def test_a_first_worker_that_ends_while_it_is_started_is_the_scripts_fault(
        self, number: int, executor: ProcessExecutor, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def start(*, settings: typing.Any) -> WorkerProcess:
            raise OSError(number, "the pipe is closed")

        monkeypatch.setattr(process_executor, "WorkerProcess", start)
        executor._jobs = {"a": types.SimpleNamespace(run_id="e/a")}  # type: ignore[dict-item]
        monkeypatch.setattr(process_executor.pickle, "dump", lambda *args, **options: None)
        executor.launch(member_id="a", attempt=1)
        with pytest.raises(EnsembleError, match="__main__"):
            executor.wait(timeout=0)
        executor._has_started_one = True
        with pytest.raises(OSError, match="the pipe is closed"):
            executor.launch(member_id="a", attempt=2)


@pytest.mark.integration
@pytest.mark.usefixtures("no_leftovers")
class TestEndToEnd:
    """A small ensemble runs through worker processes, whose summaries travel back to the parent."""

    def test_two_members_end_and_neither_fails(self) -> None:
        members = [
            Member(id="short", case=build_case, parameters={"days": 20.0}),
            Member(id="long", case=build_case, parameters={"days": 40.0}),
        ]
        *_, last = bores.run(make_ensemble(*members))
        summary = last.summary
        assert summary.finished == ("short", "long")
        for result in summary.results.values():
            assert result.status is MemberState.FINISHED
            assert result.summary is not None and result.summary.steps > 0


@pytest.mark.integration
@pytest.mark.usefixtures("no_leftovers")
class TestSameAsSerial:
    """The executor changes where the members run and nothing else."""

    def test_both_executors_give_the_same_results(self) -> None:
        metrics = [
            Metric(name="pressure", compute=sum_pressure),
            Metric(name="gas", compute=sum_gas_saturation),
        ]
        members = [
            Member(id="short", case=build_case, parameters={"days": 20.0}),
            Member(id="long", case=build_case, parameters={"days": 40.0}),
            Member(id="built", case=build_case()),
            Member(id="failing", case=build_failing_case),
            Member(id="unbuilt", case=fail_to_build),
        ]
        summaries: list[EnsembleSummary] = []
        for executor in ("serial", "process"):
            ensemble = Ensemble(
                members,
                executor=executor,
                worker_count=2,
                output=EnsembleOutput(history=True),
            )
            summaries.append(drain(ensemble, metrics=metrics)[1])

        serial, process = summaries
        assert process.finished == ("short", "long", "built")
        assert list(process.results) == list(serial.results)
        for id, expected in serial.results.items():
            result = process.results[id]
            assert (result.status, result.attempts) == (expected.status, expected.attempts)
            assert result.peak_memory is not None and result.peak_memory > 0
            if expected.failure is not None:
                assert result.failure is not None
                assert result.failure.kind is expected.failure.kind
                assert result.failure.error_type == expected.failure.error_type
            if expected.summary is None:
                assert result.summary is None
                continue
            assert result.summary is not None
            for field in ("steps", "rejections", "newton_iterations", "time", "ledger"):
                assert getattr(result.summary, field) == getattr(expected.summary, field)
            report, other = result.load_report(), expected.load_report()
            assert report.as_dataframe().equals(other.as_dataframe())
            steps, others = (
                one.load_history().steps_table().drop(columns=["wall_time"])
                for one in (result, expected)
            )
            assert np.isfinite(steps[["pressure", "gas"]].to_numpy()).all()
            assert steps.equals(others)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.usefixtures("no_leftovers")
class TestWorkers:
    """Workers are reused, keep to their threads, and are replaced when they went bad."""

    @staticmethod
    def run_and_read(ensemble: Ensemble, metric: Metric) -> dict[str, typing.Any]:
        """The last value of a metric for every member."""
        updates, _ = drain(ensemble, metrics=[metric])
        return {
            str(update.member): update.report.metrics[metric.name]
            for update in updates
            if update.report is not None
        }

    @pytest.mark.parametrize(
        ("limit", "expected"), [(1.25, [0, 0, 0]), (1.0, [0, 0, 1])], ids=["steady", "grown"]
    )
    def test_a_worker_is_reused_until_its_memory_has_grown(
        self, limit: float, expected: list[Integer]
    ) -> None:
        ensemble = make_ensemble(*[build_case] * 3, worker_count=1, growth_limit=limit)
        values = self.run_and_read(ensemble, Metric(name="id", compute=read_process_id))
        ids = list(dict.fromkeys(values.values()))
        assert [ids.index(value) for value in values.values()] == expected
        assert os.getpid() not in ids

    def test_a_worker_is_replaced_after_a_failed_member(self) -> None:
        ensemble = make_ensemble(build_case, build_failing_case, build_case, worker_count=1)
        values = self.run_and_read(ensemble, Metric(name="id", compute=read_process_id))
        assert values["0"] == values["1"] != values["2"]

    def test_a_worker_is_kept_after_an_error_in_building_the_case(self) -> None:
        ensemble = make_ensemble(
            build_case,
            fail_to_build,
            build_case,
            worker_count=1,
            scheduler_options=SchedulerOptions(retries=0),
        )
        values = self.run_and_read(ensemble, Metric(name="id", compute=read_process_id))
        assert set(values) == {"0", "2"}
        assert values["0"] == values["2"]

    @posix_only
    def test_a_worker_that_dies_or_leaves_is_replaced(self) -> None:
        ensemble = make_ensemble(
            build_case,
            exit_at_once,
            build_case,
            leave_with_sys_exit,
            build_case,
            worker_count=1,
            scheduler_options=SchedulerOptions(retries=0),
        )
        values = self.run_and_read(ensemble, Metric(name="id", compute=read_process_id))
        assert len({values["0"], values["2"], values["4"]}) == 3

    def test_a_worker_and_its_threads_have_a_name_and_a_replacement_another(self) -> None:
        ensemble = make_ensemble(
            build_case, build_failing_case, build_case, worker_count=1, name="kv"
        )
        values = self.run_and_read(ensemble, Metric(name="number", compute=read_worker_number))
        assert values == {"0": 1, "1": 1, "2": 2}

    def test_a_worker_has_the_output_precision_the_parent_had(self) -> None:
        ensemble = make_ensemble(build_case, worker_count=1)
        with output_precision(np.float32):
            values = self.run_and_read(ensemble, Metric(name="bytes", compute=read_storage_bytes))
        assert values == {"0": 4}

    def test_a_member_built_in_a_worker_sees_the_parents_constants_and_units(self) -> None:
        constants = Constants()
        constants.SATURATION_EPSILON = 3e-7
        ensemble = make_ensemble(build_case_in_the_parents_context, worker_count=1)
        with ConstantsContext(constants), UnitSystemContext(UnitSystem.SI):
            values = self.run_and_read(ensemble, Metric(name="bytes", compute=read_storage_bytes))
        assert values == {"0": 8}

    @pytest.mark.skipif(numba.get_num_threads() < 2, reason="needs two threads")
    def test_the_kernels_of_a_worker_get_its_threads_and_the_parent_keeps_its_own(self) -> None:
        before = (numba.get_num_threads(), dict(os.environ))
        ensemble = make_ensemble(build_case, worker_count=1, thread_count=2)
        values = self.run_and_read(ensemble, Metric(name="count", compute=read_thread_count))
        assert values == {"0": 2}
        assert (numba.get_num_threads(), dict(os.environ)) == before


@pytest.mark.integration
@pytest.mark.usefixtures("no_leftovers")
class TestCrashes:
    """A worker that dies takes only its own member with it."""

    @pytest.fixture(autouse=True)
    def enough_memory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """So that a kill counts as a crash on a machine that is short of memory too."""
        monkeypatch.setattr(process_executor, "available_memory", lambda info: PLENTY)

    @posix_only
    def test_the_others_run_and_the_failure_has_the_exit_code(self) -> None:
        ensemble = make_ensemble(
            build_case,
            exit_at_once,
            kill_own_process,
            start_an_ensemble,
            build_case,
            leave_with_sys_exit,
            scheduler_options=SchedulerOptions(retries=0),
        )
        _, summary = drain(ensemble)
        assert summary.finished == ("0", "4")
        failures = {id: failure_of(summary.results[id]) for id in summary.failed}
        for id, text in (("1", "exit code 3"), ("2", "SIGKILL")):
            assert failures[id].kind is FailureKind.CRASHED
            assert text in failures[id].message
        # Workers do not start workers
        assert failures["3"].kind is FailureKind.BUILD
        assert "inside a worker" in failures["3"].message
        assert failures["5"] is not None and failures["5"].kind is FailureKind.BUILD
        assert "no licence" in failures["5"].message

    @windows_only
    def test_a_crash_on_windows_has_the_code_of_its_exception(self) -> None:
        ensemble = make_ensemble(
            build_case,
            exit_at_once,
            raise_access_violation,
            scheduler_options=SchedulerOptions(retries=0),
        )
        _, summary = drain(ensemble)
        assert summary.finished == ("0",)
        for id, text in (("1", "exit code 3"), ("2", "0xC0000005")):
            failure = summary.results[id].failure
            assert failure is not None and failure.kind is FailureKind.CRASHED
            assert text in failure.message

    def test_a_crashed_member_is_tried_again_in_a_new_worker(self, tmp_path: Path) -> None:
        member = Member(
            case=crash_the_first_time, parameters={"marker": str(tmp_path / "crashed")}
        )
        _, summary = drain(
            make_ensemble(member, scheduler_options=SchedulerOptions(retries=1, backoff=0.0))
        )
        assert summary.finished == ("0",)
        assert summary.results["0"].attempts == 2

    def test_a_retry_is_an_event_with_the_exit_code_of_the_worker_that_died(
        self, tmp_path: Path
    ) -> None:
        member = Member(
            case=crash_the_first_time, parameters={"marker": str(tmp_path / "crashed")}
        )
        updates, _ = drain(
            make_ensemble(member, scheduler_options=SchedulerOptions(retries=1, backoff=0.0))
        )
        (retried,) = [u for u in updates if u.event is EnsembleEvent.MEMBER_RETRIED]
        assert (retried.member, retried.attempt, retried.result) == ("0", 2, None)
        assert failure_of(retried).kind is FailureKind.CRASHED
        assert "exit code 3" in failure_of(retried).message

    @pytest.mark.skipif(sys.platform != "linux", reason="needs a limit on the address space")
    def test_running_out_of_memory_does_not_spoil_the_next_member(self) -> None:
        ensemble = make_ensemble(
            run_out_of_memory,
            build_case,
            worker_count=1,
            scheduler_options=SchedulerOptions(retries=0),
        )
        _, summary = drain(ensemble)
        failure = summary.results["0"].failure
        assert failure is not None and failure.kind is FailureKind.OUT_OF_MEMORY
        assert summary.finished == ("1",)


@pytest.mark.usefixtures("no_leftovers")
class TestUnpicklable:
    """What cannot be sent to a worker is refused with a way out, and no worker is started."""

    def test_a_local_function_fails_its_member(self) -> None:
        _, summary = drain(make_ensemble(lambda: build_case()))
        failure = summary.results["0"].failure
        assert failure is not None and failure.kind is FailureKind.BUILD
        assert "executor='serial'" in failure.message
        assert summary.results["0"].attempts == 1

    def test_a_local_function_for_all_members_is_an_error(self, tmp_path: Path) -> None:
        ensemble = make_ensemble(build_case, output=EnsembleOutput(directory=tmp_path / "kv"))
        with pytest.raises(ValidationError, match="member_observers"):
            bores.run(ensemble, member_observers=lambda member: [])
        # The directory can be used once that is put right
        assert not (tmp_path / "kv").exists()


@pytest.mark.integration
@pytest.mark.usefixtures("no_leftovers")
class TestStop:
    """A stop reaches a member in the middle of a step, and the member ends after that step."""

    def test_one_member_stops_in_its_step_and_the_others_go_on(self) -> None:
        group = RunGroup(name="sweep")
        # A socket file in the test's directory would have too long a path on macOS
        with Listener(("localhost", 0)) as listener:
            observers = functools.partial(
                make_stop_waiter, members=("0",), step=2, address=listener.address
            )
            update: EnsembleUpdate | None = None
            for update in bores.run(
                make_ensemble(*[build_case] * 3), group=group, member_observers=observers
            ):
                if update.member == "0" and update.report is not None and update.report.step == 1:
                    with listener.accept() as connection:
                        assert connection.recv() == "held"
                    group.stop("enough", members=["0"])
            assert update is not None
        summary = update.summary
        assert (summary.stopped, summary.finished) == (("0",), ("1", "2"))
        result = summary.results["0"]
        assert result.reason == "enough"
        assert result.summary is not None and result.summary.steps == 2

    def test_stopping_the_group_stops_every_member(self) -> None:
        group = RunGroup(name="sweep")
        started = set()
        update: EnsembleUpdate | None = None
        for update in bores.run(
            make_ensemble(*[build_case] * 3),
            group=group,
            member_observers=functools.partial(make_stop_waiter, step=2),
        ):
            if update.report is not None:
                started.add(update.member)
                if started == {"0", "1"}:
                    group.stop("all")
        assert update is not None
        assert update.summary.stopped == ("0", "1", "2")
        assert {result.reason for result in update.summary.results.values()} == {"all"}
        assert update.summary.results["2"].attempts == 0

    def test_closing_the_generator_stops_the_members_and_keeps_what_they_did(self) -> None:
        updates = bores.run(
            make_ensemble(*[build_case] * 3),
            member_observers=functools.partial(make_stop_waiter, step=2),
        )
        update = next(update for update in updates if update.report is not None)
        updates.close()
        assert update.summary.stopped == ("0", "1", "2")
        assert summary_of(update.summary.results["0"]).steps == 2
        assert bores.active_runs() == ()


@pytest.mark.integration
@pytest.mark.usefixtures("no_leftovers")
class TestTimeout:
    """The time of a member counts from its first step. One that does not stop is killed."""

    @pytest.mark.parametrize("ignores_stop", [False, True], ids=["stops", "is killed"])
    def test_a_member_over_its_time_fails(self, ignores_stop: bool) -> None:
        ensemble = make_ensemble(
            build_case,
            member_timeout=0.05,
            scheduler_options=SchedulerOptions(grace=0.5 if ignores_stop else 60.0),
        )
        updates, summary = drain(
            ensemble,
            member_observers=functools.partial(
                make_stop_waiter, step=2, ignores_stop=ignores_stop
            ),
        )
        result = summary.results["0"]
        assert result.failure is not None and result.failure.kind is FailureKind.TIMEOUT
        # It takes far longer than that to start and load the kernels, which is not counted
        assert EnsembleEvent.MEMBER_PROGRESS in {update.event for update in updates}
        assert result.summary is not None and result.summary.steps == (1 if ignores_stop else 2)


SCRIPT = """
import functools, sys
import bores
from tests.simulation.factories import build_case, make_stop_waiter


class Printer(bores.EnsembleObserver):
    def on_member_progress(self, progress):
        print("step", progress.member, flush=True)

    def on_member_end(self, result):
        print("end", result.id, result.status.value, result.reason, flush=True)


if __name__ == "__main__":
    directory = next((value for value in sys.argv[1:] if value != "ignore"), None)
    ensemble = bores.Ensemble(
        [build_case] * 3,
        executor="process",
        worker_count=2,
        thread_count=1,
        progress_interval=0,
        output=bores.EnsembleOutput(directory=directory),
    )
    waiter = functools.partial(make_stop_waiter, step=2, ignores_stop="ignore" in sys.argv)
    try:
        for _ in bores.run(ensemble, observers=[Printer()], member_observers=waiter):
            pass
    except KeyboardInterrupt:
        print("interrupted", flush=True)
        sys.exit(130)
"""
"""An ensemble whose two workers are both held in a step until they are stopped."""

UNGUARDED_SCRIPT = """
import bores
from tests.simulation.factories import build_case

for _ in bores.run(bores.Ensemble([build_case], executor="process")):
    pass
"""


@pytest.mark.integration
@pytest.mark.slow
class TestScripts:
    """What a script leaves behind when it is interrupted or killed."""

    @pytest.fixture
    def start(self, tmp_path: Path) -> typing.Iterator[typing.Callable[..., subprocess.Popen]]:
        """Starts a script as its own process group, and kills what is left of it at the end."""
        started: list[subprocess.Popen] = []
        options: dict[str, typing.Any] = {"start_new_session": True}
        if sys.platform == "win32":
            options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}

        def start(content: str, *arguments: str) -> subprocess.Popen:
            path = tmp_path / "script.py"
            path.write_text(content)
            process = subprocess.Popen(
                [sys.executable, str(path), *arguments],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join([str(REPOSITORY), str(REPOSITORY / "src")]),
                    **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(tmp_path)),
                },
                **options,
            )
            started.append(process)
            return process

        yield start
        for process in started:
            if sys.platform == "win32":
                with contextlib.suppress(psutil.NoSuchProcess):
                    for child in psutil.Process(process.pid).children(recursive=True):
                        child.kill()
                process.kill()
            else:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            process.communicate()

    @staticmethod
    def read_until(process: subprocess.Popen, *lines: str) -> None:
        """Reads the output until every line has come."""
        missing = set(lines)
        while missing:
            assert process.stdout is not None and process.stderr is not None
            line = process.stdout.readline()
            assert line, process.stderr.read()
            missing.discard(line.strip())

    @staticmethod
    def wait_until_idle(process: subprocess.Popen) -> None:
        """
        Waits until the script waits for its workers. It handles a SIGTERM itself only then: in the
        caller's loop body its own handlers are back, and the default one ends the process.
        """
        watched = psutil.Process(process.pid)
        before = watched.cpu_times()
        while True:
            threading.Event().wait(timeout=0.2)
            after = watched.cpu_times()
            if after == before:
                return
            before = after

    @posix_only
    @pytest.mark.parametrize(
        ("number", "exit_code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)]
    )
    def test_the_first_signal_stops_the_members_in_order(
        self,
        number: signal.Signals,
        exit_code: Integer,
        start: typing.Callable[..., subprocess.Popen],
        tmp_path: Path,
    ) -> None:
        process = start(SCRIPT)
        self.read_until(process, "step 0", "step 1")
        workers = list_workers(psutil.Process(process.pid))
        assert len(workers) == 2
        if number == signal.SIGINT:
            # As a terminal does, to the workers too
            os.killpg(process.pid, number)
        else:
            process.send_signal(number)
        output, errors = process.communicate(timeout=60.0)
        assert process.returncode == exit_code
        assert sorted(line for line in output.splitlines() if line.startswith("end")) == [
            f"end {id} stopped Interrupted." for id in "012"
        ]
        assert "Traceback" not in errors
        assert psutil.wait_procs(workers, timeout=30.0)[1] == []
        assert list(tmp_path.glob("bores-*")) == []

    @posix_only
    def test_a_sigterm_to_all_processes_lets_the_members_write_their_results(
        self, start: typing.Callable[..., subprocess.Popen], tmp_path: Path
    ) -> None:
        directory = tmp_path / "kv"
        process = start(SCRIPT, str(directory))
        self.read_until(process, "step 0", "step 1")
        self.wait_until_idle(process)
        # As a queue system does when the time of a job is up
        os.killpg(process.pid, signal.SIGTERM)
        output, errors = process.communicate(timeout=60.0)
        assert process.returncode == 143, errors
        for id in "01":
            assert f"end {id} stopped Interrupted." in output
            assert (directory / "members" / id / "report.json").stat().st_size > 0

    @windows_only
    def test_the_first_ctrl_break_stops_the_members_in_order(
        self, start: typing.Callable[..., subprocess.Popen], tmp_path: Path
    ) -> None:
        process = start(SCRIPT)
        self.read_until(process, "step 0", "step 1")
        workers = list_workers(psutil.Process(process.pid))
        assert len(workers) == 2
        # Goes to the workers too. A Ctrl-C cannot be sent to one group of processes
        process.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
        output, errors = process.communicate(timeout=60.0)
        assert process.returncode == 128 + signal.SIGBREAK  # type: ignore[attr-defined]
        assert sorted(line for line in output.splitlines() if line.startswith("end")) == [
            f"end {id} stopped Interrupted." for id in "012"
        ]
        assert "Traceback" not in errors
        assert psutil.wait_procs(workers, timeout=30.0)[1] == []
        assert list(tmp_path.glob("bores-*")) == []

    @posix_only
    def test_the_second_ctrl_c_ends_members_that_do_not_stop(
        self, start: typing.Callable[..., subprocess.Popen]
    ) -> None:
        process = start(SCRIPT, "ignore")
        self.read_until(process, "step 0", "step 1")
        workers = list_workers(psutil.Process(process.pid))
        os.killpg(process.pid, signal.SIGINT)
        self.read_until(process, "stopping")
        os.killpg(process.pid, signal.SIGINT)
        # Well within the grace period of ten seconds
        output, _ = process.communicate(timeout=8.0)
        assert process.returncode == 130
        assert "end 0 stopped Interrupted." in output
        assert psutil.wait_procs(workers, timeout=30.0)[1] == []

    def test_the_workers_end_when_their_parent_is_killed(
        self, start: typing.Callable[..., subprocess.Popen]
    ) -> None:
        process = start(SCRIPT)
        self.read_until(process, "step 0", "step 1")
        workers = list_workers(psutil.Process(process.pid))
        assert len(workers) == 2
        # Not `process` itself, which may be the launcher of a virtual environment on Windows
        parent = workers[0].parent()
        assert parent is not None
        parent.kill()
        assert psutil.wait_procs(workers, timeout=30.0)[1] == []

    def test_a_script_without_a_main_guard_is_told_so(
        self, start: typing.Callable[..., subprocess.Popen]
    ) -> None:
        process = start(UNGUARDED_SCRIPT)
        _, errors = process.communicate(timeout=60.0)
        assert process.returncode == 1
        # One from the worker, one from the script, and no worker of a worker
        assert errors.count("Traceback") == 2
        assert errors.splitlines()[-1].startswith(EnsembleError.__module__)
        assert 'if __name__ == "__main__":' in errors.splitlines()[-1]
