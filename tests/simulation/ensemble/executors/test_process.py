"""Tests for `bores.simulation.ensemble.executors.process`."""

import contextlib
import functools
import os
import signal
import subprocess
import sys
import tempfile
import typing
from multiprocessing.connection import Listener
from pathlib import Path

import numba
import numpy as np
import psutil
import pytest

import bores
import bores.simulation.ensemble.executors.process as process_executor
from bores.errors import EnsembleError, ValidationError
from bores.simulation.control import RunGroup
from bores.simulation.ensemble.base import LOW_MEMORY, Ensemble
from bores.simulation.ensemble.executors.process import (
    InterruptWatch,
    ProcessExecutor,
    classify_exit,
    exceeds_baseline,
    hold_interrupts,
)
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.results.base import EnsembleEvent, EnsembleSummary
from bores.simulation.ensemble.results.files import EnsembleOutput
from bores.simulation.ensemble.scheduler import FailureKind, SchedulerOptions
from bores.simulation.monitoring.metrics import Metric
from bores.types import Integer
from tests.simulation.factories import (
    build_case,
    build_failing_case,
    crash_the_first_time,
    drain,
    exit_at_once,
    fail_to_build,
    kill_own_process,
    make_stop_waiter,
    read_process_id,
    read_thread_count,
    run_out_of_memory,
    start_an_ensemble,
    sum_gas_saturation,
    sum_pressure,
)

REPOSITORY = Path(__file__).parents[4]
PLENTY = 2**40
"""Bytes no machine of ours has too few of."""

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")


def list_workers(process: psutil.Process | None = None) -> list[psutil.Process]:
    """The processes a process started, without the helper Python keeps until it ends."""
    workers = []
    for child in (process or psutil.Process()).children(recursive=True):
        try:
            is_helper = "resource_tracker" in " ".join(child.cmdline())
        except psutil.ZombieProcess:
            is_helper = False
        if not is_helper:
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


class TestClassifyExit:
    """A death that a lack of memory can cause counts as one only when there was little."""

    @pytest.mark.parametrize("exit_code", [-9, -6, -11])
    @pytest.mark.parametrize(
        ("memory", "kind"),
        [
            (100 * MEBIBYTE, FailureKind.OUT_OF_MEMORY),
            (-5, FailureKind.OUT_OF_MEMORY),
            (PLENTY, FailureKind.CRASHED),
        ],
    )
    def test_a_kill_an_abort_and_a_segfault_depend_on_the_memory(
        self, exit_code: Integer, memory: Integer, kind: FailureKind
    ) -> None:
        found, message = classify_exit(
            exit_code=exit_code, memory_available=memory, platform="linux"
        )
        assert found is kind
        assert signal.Signals(-exit_code).name in message

    @pytest.mark.parametrize("exit_code", [0, 3, -15, -120, None])
    def test_other_exits_are_crashes_whatever_the_memory(self, exit_code: Integer | None) -> None:
        kind, message = classify_exit(exit_code=exit_code, memory_available=0, platform="linux")
        assert kind is FailureKind.CRASHED
        assert str(exit_code) in message

    @pytest.mark.parametrize(
        ("exit_code", "memory", "kind"),
        [
            (0xC0000017, PLENTY, FailureKind.OUT_OF_MEMORY),
            (0xC0000005, 0, FailureKind.OUT_OF_MEMORY),
            (0xC0000005, PLENTY, FailureKind.CRASHED),
            (1, 0, FailureKind.CRASHED),
        ],
    )
    def test_windows_has_codes_of_its_own(
        self, exit_code: Integer, memory: Integer, kind: FailureKind
    ) -> None:
        found, _ = classify_exit(exit_code=exit_code, memory_available=memory, platform="win32")
        assert found is kind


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


class TestLowMemory:
    @pytest.mark.parametrize(
        ("low_memory", "kind"),
        [(1000, FailureKind.OUT_OF_MEMORY), (10, FailureKind.CRASHED)],
    )
    def test_the_level_decides_when_a_kill_is_put_down_to_memory(
        self, low_memory: Integer, kind: FailureKind
    ) -> None:
        found, _ = classify_exit(
            exit_code=-9, memory_available=100, platform="linux", low_memory=low_memory
        )
        assert found is kind

    def test_it_defaults_to_the_constant(self) -> None:
        below, above = LOW_MEMORY - 1, LOW_MEMORY
        assert classify_exit(exit_code=-9, memory_available=below, platform="linux")[0] is (
            FailureKind.OUT_OF_MEMORY
        )
        assert classify_exit(exit_code=-9, memory_available=above, platform="linux")[0] is (
            FailureKind.CRASHED
        )


class TestExceedsBaseline:
    @pytest.mark.parametrize(
        ("growth_limit", "expected"), [(2.0, False), (1.1, True)], ids=["loose", "tight"]
    )
    def test_the_limit_is_a_setting(self, growth_limit: float, expected: bool) -> None:
        found = exceeds_baseline(memory=150, baseline=100, growth_limit=growth_limit)
        assert found is expected

    @pytest.mark.parametrize(
        ("memory", "baseline", "expected"),
        [(900, None, False), (125, 100, False), (126, 100, True), (50, 100, False)],
    )
    def test_a_quarter_above_the_level_after_the_first_member_is_too_much(
        self, memory: Integer, baseline: Integer | None, expected: bool
    ) -> None:
        assert exceeds_baseline(memory=memory, baseline=baseline) is expected


@posix_only
class TestInterruptWatch:
    """While it guards, a signal is noted and raises only where that is safe."""

    @pytest.mark.parametrize(
        ("number", "exception"),
        [(signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)],
    )
    def test_it_raises_at_the_end_and_puts_the_handler_back(
        self, number: signal.Signals, exception: type[BaseException]
    ) -> None:
        woken: list[Integer] = []
        watch = InterruptWatch(wake=lambda: woken.append(1))
        earlier = signal.getsignal(number)
        reached = False
        with pytest.raises(exception), watch.guard():
            signal.raise_signal(number)
            signal.raise_signal(number)
            reached = True
        assert reached
        assert (watch.count, len(woken)) == (2, 2)
        assert signal.getsignal(number) is earlier
        with watch.guard():
            pass

    def test_an_ignored_signal_and_a_handler_of_the_caller_are_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        heard: list[int] = []
        before = (
            signal.signal(signal.SIGINT, signal.SIG_IGN),
            signal.signal(signal.SIGTERM, lambda number, frame: heard.append(number)),
        )
        try:
            watch = InterruptWatch(wake=lambda: None)
            with watch.guard():
                signal.raise_signal(signal.SIGINT)
                signal.raise_signal(signal.SIGTERM)
        finally:
            signal.signal(signal.SIGINT, before[0])
            signal.signal(signal.SIGTERM, before[1])
        assert watch.count == 0
        assert heard == [signal.SIGTERM]


@posix_only
class TestHoldInterrupts:
    def test_a_press_in_the_block_comes_after_it(self) -> None:
        reached = False
        with pytest.raises(KeyboardInterrupt), hold_interrupts():
            os.kill(os.getpid(), signal.SIGINT)
            reached = True
        assert reached
        assert signal.SIGINT not in signal.pthread_sigmask(signal.SIG_BLOCK, ())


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

    @pytest.mark.skipif(numba.config.NUMBA_NUM_THREADS < 2, reason="needs two threads")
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
            scheduler_options=SchedulerOptions(retries=0),
        )
        _, summary = drain(ensemble)
        assert summary.finished == ("0", "4")
        failures = {id: summary.results[id].failure for id in summary.failed}
        for id, text in (("1", "exit code 3"), ("2", "SIGKILL")):
            assert failures[id].kind is FailureKind.CRASHED
            assert text in failures[id].message
        # Workers do not start workers
        assert failures["3"].kind is FailureKind.BUILD
        assert "inside a worker" in failures["3"].message

    def test_a_crashed_member_is_tried_again_in_a_new_worker(self, tmp_path: Path) -> None:
        member = Member(
            case=crash_the_first_time, parameters={"marker": str(tmp_path / "crashed")}
        )
        _, summary = drain(
            make_ensemble(member, scheduler_options=SchedulerOptions(retries=1, backoff=0.0))
        )
        assert summary.finished == ("0",)
        assert summary.results["0"].attempts == 2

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

    def test_a_local_function_for_all_members_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="member_observers"):
            drain(make_ensemble(build_case), member_observers=lambda member: [])


@pytest.mark.integration
@pytest.mark.usefixtures("no_leftovers")
class TestStop:
    """A stop reaches a member in the middle of a step, and the member ends after that step."""

    def test_one_member_stops_in_its_step_and_the_others_go_on(self) -> None:
        group = RunGroup(name="sweep")
        with Listener() as listener:
            observers = functools.partial(
                make_stop_waiter, members=("0",), step=2, address=listener.address
            )
            for update in bores.run(
                make_ensemble(*[build_case] * 3), group=group, member_observers=observers
            ):
                if update.member == "0" and update.report is not None and update.report.step == 1:
                    with listener.accept() as connection:
                        assert connection.recv() == "held"
                    group.stop("enough", members=["0"])
        summary = update.summary
        assert (summary.stopped, summary.finished) == (("0",), ("1", "2"))
        result = summary.results["0"]
        assert result.reason == "enough"
        assert result.summary is not None and result.summary.steps == 2

    def test_stopping_the_group_stops_every_member(self) -> None:
        group = RunGroup(name="sweep")
        started = set()
        for update in bores.run(
            make_ensemble(*[build_case] * 3),
            group=group,
            member_observers=functools.partial(make_stop_waiter, step=2),
        ):
            if update.report is not None:
                started.add(update.member)
                if started == {"0", "1"}:
                    group.stop("all")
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
        assert update.summary.results["0"].summary.steps == 2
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
    ensemble = bores.Ensemble(
        [build_case] * 3, executor="process", worker_count=2, thread_count=1, progress_interval=0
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


@posix_only
@pytest.mark.integration
@pytest.mark.slow
class TestScripts:
    """What a script leaves behind when it is interrupted or killed."""

    @pytest.fixture
    def start(self, tmp_path: Path) -> typing.Iterator[typing.Callable[..., subprocess.Popen]]:
        """Starts a script as its own process group, and kills what is left of it at the end."""
        started: list[subprocess.Popen] = []

        def start(content: str, *arguments: str) -> subprocess.Popen:
            path = tmp_path / "script.py"
            path.write_text(content)
            process = subprocess.Popen(
                [sys.executable, str(path), *arguments],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join([str(REPOSITORY), str(REPOSITORY / "src")]),
                    "TMPDIR": str(tmp_path),
                },
            )
            started.append(process)
            return process

        yield start
        for process in started:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()

    @staticmethod
    def read_until(process: subprocess.Popen, *lines: str) -> None:
        """Reads the output until every line has come."""
        missing = set(lines)
        while missing:
            line = process.stdout.readline()
            assert line, process.stderr.read()
            missing.discard(line.strip())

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
        process.kill()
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
