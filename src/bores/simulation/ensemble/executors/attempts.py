"""
Everything that happens where a member runs, in this process or in a worker.

`execute_member` turns a `MemberJob` into `MemberEvent`s, and is the same for every executor.
"""

import contextlib
import functools
import glob
import shutil
import threading
import time as clock
import traceback
import typing
from pathlib import Path

import attrs

from bores.errors import SimulationCaseError, UnsafePathError
from bores.files.locks import FileLock
from bores.files.operations import retry_while_open
from bores.files.safety import join_below
from bores.simulation.case.results import RunSummary, RunUpdate
from bores.simulation.case.run import run_case
from bores.simulation.control import RunHandle, RunStatus
from bores.simulation.ensemble.base import MESSAGE_CAUSES
from bores.simulation.ensemble.executors.base import (
    MemberEnded,
    MemberEvent,
    MemberJob,
    MemberProgressed,
    MemberStarted,
    MemberStatesSaved,
)
from bores.simulation.ensemble.observers import MemberProgress
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.results.base import MemberFailure
from bores.simulation.ensemble.results.files import (
    PARTIAL_SUFFIX,
    ResultFiles,
    dump_report,
    write_file,
)
from bores.simulation.ensemble.results.history import HistoryWriter
from bores.simulation.ensemble.results.states import StateWriteError, StateWriter
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.simulation.monitoring.metrics import read_peak_rss, read_process_rss
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport
from bores.types import Boolean, Integer, Number

__all__ = [
    "AttemptHandle",
    "GateObserver",
    "MemoryWatch",
    "ProgressRelay",
    "cut_text",
    "describe_error",
    "execute_member",
    "take_saved_events",
]


TEXT_LIMIT = 20_000
"""Characters of a failure's message, and of its traceback, that a result keeps. A library can raise
an error with megabytes of text, which every result, file and pipe message would carry. It protects
the ensemble and is no choice of the user, so it is not a setting."""


def cut_text(*, text: str, limit: Integer = TEXT_LIMIT, keep_end: Boolean = False) -> str:
    """
    Cuts a text that is too long and says how much was left out.

    :param text: The text.
    :param limit: Characters to keep.
    :param keep_end: Whether to keep the end and not the start, as for a traceback, where the error
        is last.
    :returns: The text, as it was if it is not longer than `limit`.
    """
    if len(text) <= limit:
        return text
    note = f"[{len(text) - limit} characters left out]"
    return f"{note}\n{text[-limit:]}" if keep_end else f"{text[:limit]}\n{note}"


class AttemptHandle(RunHandle):
    """
    The handle of one attempt at a member, held by whatever runs it.

    The member's own handle, the one in the `RunGroup`, has the same id and is the one
    `bores.stop(target=...)` finds, so this one stays out of the list of runs going.
    A new attempt gets a new one.
    """

    __slots__ = ("gate",)

    def __init__(self, *, id: str | None = None, is_gated: Boolean = False) -> None:
        """
        :param id: The id of the run.
        :param is_gated: Whether the run waits for `gate` to be set before its first solve, as one
            that is started while the pilot compiles the kernels does.
        """
        super().__init__(id=id)
        self.gate = threading.Event()
        """Set when the run may go on to its first solve."""
        if not is_gated:
            self.gate.set()

    def start(self, *, summary: RunSummary) -> None:
        """
        Marks the attempt as started.

        :param summary: The run's live summary.
        """
        with self._lock:
            self._summary = summary
            self._status = RunStatus.RUNNING


def _read_bytes(read: typing.Callable[[], Number | None]) -> int | None:
    """Calls a reader of MiB and gives bytes."""
    value = read()
    return None if value is None else int(value * MEBIBYTE)


class GateObserver(RunObserver):
    """
    Holds a run that has set itself up until its handle's gate opens, or it is asked to stop. What
    is built before this point is the work that a member that is started while the pilot compiles
    does in that time.
    """

    def __init__(self, *, handle: AttemptHandle, check_interval: Number = 0.1) -> None:
        """
        :param handle: The attempt's handle.
        :param check_interval: Seconds between looks at whether a waiting run was stopped.
        """
        self.handle = handle
        self.check_interval = check_interval
        """Seconds between looks at whether a waiting run was stopped."""

    def on_run_start(self, info: RunInfo) -> None:
        while not self.handle.gate.wait(timeout=float(self.check_interval)):
            if self.handle.stop_requested:
                return


class MemoryWatch:
    """
    Follows the resident memory of the process while one member runs.

    The operating system only keeps the peak of the whole process, which an earlier member may have
    set. So the memory is read at every step, and the system's peak counts if it rose meanwhile.
    """

    def __init__(self) -> None:
        self.initial_peak = _read_bytes(read_peak_rss)
        self.current: int | None = None
        """Bytes at the last reading."""
        self.highest: int | None = None
        """The largest reading."""
        self.sample()

    def sample(self) -> None:
        """Reads the memory."""
        self.current = _read_bytes(read_process_rss)
        if self.current is not None:
            self.highest = max(self.current, self.highest or 0)

    def get_peak(self) -> int | None:
        """
        :returns: Most bytes seen since the start, `None` if nothing could be read.
        """
        self.sample()
        peak = _read_bytes(read_peak_rss)
        if peak is not None and self.initial_peak is not None and peak > self.initial_peak:
            return max(peak, self.highest or 0)
        return self.highest


class ProgressRelay(RunObserver):
    """
    Turns what a run tells its observers into events, keeping only the latest step between two
    progress events.
    """

    def __init__(self, *, job: MemberJob, attempt: Integer, handle: AttemptHandle) -> None:
        """
        :param job: The member's job.
        :param attempt: Which attempt it is.
        :param handle: The attempt's handle, which has the run's live summary.
        """
        self.job = job
        self.attempt = attempt
        self.handle = handle
        self.events: list[MemberEvent] = []
        """Events not taken yet."""
        self.rejections = 0
        self.last_rejection: RejectionReport | None = None
        self.pending: StepReport | None = None
        """The latest step, if no event has told of it."""
        self.reported_at: float | None = None
        self.memory = MemoryWatch()
        self.has_started = False
        """Whether the run has begun, so that an error is not one of building the case."""
        self.writer: StateWriter | None = None
        """What writes the member's states, if it does."""

    def report_pending(self) -> None:
        """Makes the event of the latest step, if there is none yet."""
        if self.pending is None:
            return
        summary = self.handle.summary
        progress = MemberProgress(
            member=self.job.member_id,
            # A message of 600 wells is over the 64 KiB a pipe holds, and a parent that reads half of
            # one waits for the rest. The ensemble's displays have no use for the wells
            report=attrs.evolve(self.pending, wells=()),
            rejections=self.rejections,
            last_rejection=self.last_rejection,
            newton_iterations=0 if summary is None else summary.newton_iterations,
            state_count=0 if self.writer is None else self.writer.saved_count,
            state_failures=0 if self.writer is None else self.writer.failure_count,
        )
        self.events.append(
            MemberProgressed(
                member_id=self.job.member_id,
                attempt=self.attempt,
                progress=progress,
                memory=self.memory.current,
                time=0.0 if summary is None else summary.time,
            )
        )
        self.pending = None
        self.reported_at = clock.monotonic()

    def take(self) -> tuple[MemberEvent, ...]:
        """
        :returns: The events since the last call.
        """
        events = tuple(self.events)
        self.events.clear()
        return events

    def on_run_start(self, info: RunInfo) -> None:
        self.has_started = True
        self.events.append(
            MemberStarted(
                member_id=self.job.member_id,
                attempt=self.attempt,
                info=attrs.evolve(info, metrics=()),
            )
        )

    def on_step_accepted(self, report: StepReport) -> None:
        self.pending = report
        self.memory.sample()
        if (
            self.reported_at is None
            or clock.monotonic() - self.reported_at >= self.job.progress_interval
        ):
            self.report_pending()

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.rejections += 1
        self.last_rejection = report


def _get_error_chain(error: BaseException) -> list[BaseException]:
    """
    Lists an error and everything that led to it. The error first, then the
    causes it names and the errors that were being handled when it was raised.
    """
    chain: list[BaseException] = []
    links: list[BaseException | None] = [error]
    while links:
        link = links.pop()
        if link is not None and all(link is not known for known in chain):
            chain.append(link)
            links.extend((link.__context__, link.__cause__))
    return chain


def describe_error(
    *, error: BaseException, kind: FailureKind, message_causes: Integer = MESSAGE_CAUSES
) -> MemberFailure:
    """
    Puts an exception into text. The message has those of its causes too, which say what broke
    inside a schedule action or a deck load.

    :param error: The exception.
    :param kind: What kind of failure it is, unless a `MemoryError` is among what led to it.
    :param message_causes: Errors of the chain of causes the message takes in, at most.
    :returns: The failure.
    """
    messages = [str(error) or type(error).__name__]
    cause = error.__cause__
    while cause is not None and len(messages) < message_causes:
        messages.append(f"{type(cause).__name__}: {cause}")
        cause = cause.__cause__

    # A failed load wraps the `MemoryError` that made it fail
    out_of_memory = any(isinstance(link, MemoryError) for link in _get_error_chain(error))
    return MemberFailure(
        kind=FailureKind.OUT_OF_MEMORY if out_of_memory else kind,
        error_type=type(error).__name__,
        message=cut_text(text=" Caused by ".join(messages)),
        traceback=cut_text(
            text="".join(traceback.format_exception(type(error), error, error.__traceback__)),
            keep_end=True,
        ),
    )


def take_saved_events(
    *, writer: StateWriter, job: MemberJob, attempt: Integer
) -> tuple[MemberEvent, ...]:
    """
    Tells of the states that were written since the last call.

    :param writer: What writes the member's states.
    :param job: The member's job.
    :param attempt: Which attempt it is.
    :returns: A `MemberStatesSaved` if there are more states than were told of, else nothing.
    """
    count = writer.take_new_count()
    if count is None:
        return ()
    return (
        MemberStatesSaved(
            member_id=job.member_id,
            attempt=attempt,
            count=count,
            failures=writer.failure_count,
        ),
    )


def clear_member_directory(*, directory: Path, files: ResultFiles) -> None:
    """
    Removes what an earlier attempt at a member left, unfinished files of a killed one included.
    Only the stores of states and checkpoints, and what was partly written of them, may be
    directories: a result, report or history that is a directory is not removed.

    :param directory: The member's directory.
    :param files: The names of its files.
    :raises UnsafePathError: If one of the files is a directory.
    :raises OSError: If a file cannot be removed.
    """
    stem = glob.escape(files.states)
    for name in (files.result, files.report, files.history):
        retry_while_open(functools.partial(remove_path, directory / name, may_be_directory=False))

    for path in directory.glob(f"*{PARTIAL_SUFFIX}"):
        # What is partly written of a store is a directory, of anything else a file
        is_store = path.name.startswith((f"{files.states}.", f".{files.states}."))
        retry_while_open(functools.partial(remove_path, path, may_be_directory=is_store))

    # The stores of states and checkpoints, in whichever format and as far as they got
    for path in directory.glob(f"{stem}.*"):
        retry_while_open(functools.partial(remove_path, path, may_be_directory=True))


def remove_path(path: Path, *, may_be_directory: Boolean) -> None:
    """
    Removes a file or a link, or a directory if it may be one. It need not be there. A link is
    removed and not followed.

    :param path: What to remove.
    :param may_be_directory: Whether a directory is removed with what is in it. If not, one that is
        found is left alone and refused, since a name from a result file can be that of a
        directory of the user's.
    :raises UnsafePathError: If it is a directory and may not be.
    :raises OSError: If it cannot be removed.
    """
    if path.is_dir() and not path.is_symlink():
        if not may_be_directory:
            raise UnsafePathError(
                f"{path} is a directory where a file of a member's results is expected, so it is "
                "not removed. Move it away if it is yours."
            )
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def execute_member(
    *, job: MemberJob, attempt: Integer, handle: AttemptHandle
) -> typing.Generator[tuple[MemberEvent, ...], None, None]:
    """
    Runs one member where it is called: builds its case, runs it and writes its files.

    It yields the events of each part of the work, often none: after the case is built, after every
    accepted step, and at the end, when the last of them is a `MemberEnded`. The caller can do
    something else in between, such as pass on a stop. An error of the member is an event and is
    not raised. Closing the generator ends the run without a `MemberEnded`.

    :param job: The member's job.
    :param attempt: Which attempt it is, from 1.
    :param handle: A new handle, whose `stop` ends the run after its current step.
    :returns: A generator of tuples of events.
    """
    with contextlib.ExitStack() as stack:
        yield from _execute_member(job=job, attempt=attempt, handle=handle, stack=stack)


def _execute_member(
    *, job: MemberJob, attempt: Integer, handle: AttemptHandle, stack: contextlib.ExitStack
) -> typing.Generator[tuple[MemberEvent, ...], None, None]:
    """`execute_member`, with what is to be released at the end put on `stack`."""
    started = clock.monotonic()
    relay = ProgressRelay(job=job, attempt=attempt, handle=handle)
    failure: MemberFailure | None = None
    stepper: typing.Generator[typing.Any, None, None] | None = None
    history: HistoryWriter | None = None
    writer: StateWriter | None = None
    close_error: StateWriteError | None = None
    try:
        # The parent checked the places when it made the job, which was a while ago
        join_below(job.directory.parent.parent, job.directory.parent.name, job.directory.name)
        if job.lock is not None:
            join_below(job.lock.parent.parent, job.lock.parent.name, job.lock.name)
            stack.callback(FileLock(path=job.lock).acquire(wait=job.lock_timeout).release)

        job.directory.mkdir(parents=True, exist_ok=True)
        join_below(job.directory.parent.parent, job.directory.parent.name, job.directory.name)
        clear_member_directory(directory=job.directory, files=job.files)

        observers: list[RunObserver] = [relay, GateObserver(handle=handle)]
        if job.history:
            history = HistoryWriter(path=job.directory / job.files.history)
            observers.append(history)
        if job.member_observers is not None:
            observers.extend(job.member_observers(job.member_id))

        if job.states is not None:
            writer = StateWriter(output=job.states, directory=job.directory, stem=job.files.states)
            relay.writer = writer

        # The case is held by the run alone, so it goes when the run ends
        stepper = run_case(
            job.member.build_case(),
            # The states are made where the writer is, and no step goes by without control
            # returning here
            yield_states=False if job.states is None else job.states.select,
            yield_steps=job.states is not None,
            newton_options=job.newton_options,
            observers=observers,
            metrics=job.metrics,
            validate=job.validate,
            profile=job.profile,
            handle=handle,
            memory_limit=job.memory_limit,
            outputs=None
            if job.case_files is None
            else attrs.evolve(job.case_files, directory=job.directory, overwrite=True),
        )
        for item in stepper:
            saved: tuple[MemberEvent, ...] = ()
            if writer is not None:
                if isinstance(item, RunUpdate):
                    writer.write(state=item.state)

                # The writer holds the state until it is written, and nothing else may
                del item
                if writer.stop_reason is not None and not handle.stop_requested:
                    handle.stop(writer.stop_reason)
                saved = take_saved_events(writer=writer, job=job, attempt=attempt)

            yield (*relay.take(), *saved)
    except Exception as error:
        broke = error
        if (
            isinstance(error, SimulationCaseError)
            and error.summary is not None
            and error.summary is handle.summary
            and isinstance(error.__cause__, Exception)
        ):
            # The member's result has the summary, so its failure is what broke the run
            broke = error.__cause__

        # An error before the run has started is one of building the case, also a case that fails its
        # checks: nothing was simulated
        failure = describe_error(
            error=broke,
            kind=(
                FailureKind.STORAGE
                if isinstance(broke, StateWriteError)
                else FailureKind.SIMULATION
                if relay.has_started
                else FailureKind.BUILD
            ),
            message_causes=job.message_causes,
        )
        # Whoever keeps the error, such as a log handler or an observer, would keep the case too,
        # through the variables of the functions it passed
        for link in _get_error_chain(error):
            traceback.clear_frames(link.__traceback__)
    finally:
        if stepper is not None:
            stepper.close()

        stepper = None
        if writer is not None:
            # Before the report is written, and also when the generator is closed: what was handed
            # over is written, and a thread that writes does not outlive the member
            close_error = writer.close()

    if close_error is not None and failure is None:
        failure = describe_error(
            error=close_error, kind=FailureKind.STORAGE, message_causes=job.message_causes
        )

    summary = handle.summary
    if summary is not None:
        if summary.report is not None:
            try:
                write_file(
                    path=job.directory / job.files.report,
                    content=dump_report(value=summary.report.dump(), name=job.files.report),
                )
            except Exception as error:
                if failure is None:
                    # The run is over, so this kind says not to repeat it, also for a lack of memory
                    failure = attrs.evolve(
                        describe_error(
                            error=error,
                            kind=FailureKind.STORAGE,
                            message_causes=job.message_causes,
                        ),
                        kind=FailureKind.STORAGE,
                    )
        summary = attrs.evolve(summary, report=None)

    reason = handle.reason
    if failure is not None:
        status = MemberState.FAILED
    elif handle.status is RunStatus.STOPPED and not (
        summary is not None and summary.stopped_by_schedule
    ):
        status = MemberState.STOPPED
    else:
        status = MemberState.FINISHED

    # The last progress event may have been before the
    # last step, so make sure it is reported along with the end event.
    relay.report_pending()
    warnings = tuple(
        text
        for text in (
            history.describe_error() if history is not None else None,
            writer.describe_failures() if writer is not None else None,
        )
        if text is not None
    )
    saved = () if writer is None else take_saved_events(writer=writer, job=job, attempt=attempt)
    ended = MemberEnded(
        member_id=job.member_id,
        attempt=attempt,
        status=status,
        summary=summary,
        failure=failure,
        reason=reason if status is MemberState.STOPPED else None,
        wall_time=clock.monotonic() - started,
        warnings=warnings,
        peak_memory=relay.memory.get_peak(),
        state_count=0 if writer is None else writer.saved_count,
        state_failures=0 if writer is None else writer.failure_count,
    )
    yield (*relay.take(), *saved, ended)
