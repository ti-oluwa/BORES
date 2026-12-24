"""
Everything that happens where a member runs, in this process or in a worker.

`execute_member` turns a `MemberJob` into `MemberEvent`s, and is the same for every executor.
"""

import contextlib
import functools
import threading
import time as clock
import traceback
import typing
from pathlib import Path

import attrs

from bores.errors import SimulationCaseError
from bores.files import retry_while_open
from bores.serde.utils import safe_json_dumps
from bores.simulation.case.results import RunSummary
from bores.simulation.case.run import run_case
from bores.simulation.control import RunHandle, RunStatus
from bores.simulation.ensemble.base import MESSAGE_CAUSES
from bores.simulation.ensemble.executors.base import (
    MemberEnded,
    MemberEvent,
    MemberJob,
    MemberProgressed,
    MemberStarted,
)
from bores.simulation.ensemble.observers import MemberProgress
from bores.simulation.ensemble.resources.planning import MEBIBYTE
from bores.simulation.ensemble.results.base import MemberFailure
from bores.simulation.ensemble.results.files import (
    PARTIAL_SUFFIX,
    ResultFiles,
    write_file,
)
from bores.simulation.ensemble.results.history import HistoryWriter
from bores.simulation.ensemble.results.locks import FileLock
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
    `bores.stop(target=...)` finds, so this one stays out of the list of runs going. A new attempt
    gets a new one.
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

    # How often a waiting run looks at whether it was stopped. It is not a setting
    CHECK_INTERVAL = 0.1

    def __init__(self, *, handle: AttemptHandle) -> None:
        """
        :param handle: The attempt's handle.
        """
        self.handle = handle

    def on_run_start(self, info: RunInfo) -> None:
        while not self.handle.gate.wait(timeout=self.CHECK_INTERVAL):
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


def clear_member_directory(*, directory: Path, files: ResultFiles) -> None:
    """
    Removes what an earlier attempt at a member left, unfinished files of a killed one included.

    :param directory: The member's directory.
    :param files: The names of its files.
    :raises OSError: If a file cannot be removed.
    """
    names = (files.result, files.report, files.history)
    for path in (*(directory / name for name in names), *directory.glob(f"*{PARTIAL_SUFFIX}")):
        retry_while_open(functools.partial(path.unlink, missing_ok=True))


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
    try:
        if job.lock is not None:
            stack.callback(FileLock(path=job.lock, timeout=job.lock_timeout).release)
        job.directory.mkdir(parents=True, exist_ok=True)
        clear_member_directory(directory=job.directory, files=job.files)

        observers: list[RunObserver] = [relay, GateObserver(handle=handle)]
        if job.history:
            history = HistoryWriter(path=job.directory / job.files.history)
            observers.append(history)
        if job.member_observers is not None:
            observers.extend(job.member_observers(job.member_id))

        # The case is held by the run alone, so it goes when the run ends
        stepper = run_case(
            job.member.build_case(),
            newton_options=job.newton_options,
            observers=observers,
            metrics=job.metrics,
            validate=job.validate,
            handle=handle,
        )
        for _ in stepper:
            yield relay.take()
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
            kind=FailureKind.SIMULATION if relay.has_started else FailureKind.BUILD,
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

    summary = handle.summary
    if summary is not None:
        if summary.report is not None:
            try:
                write_file(
                    path=job.directory / job.files.report,
                    content=safe_json_dumps(summary.report.dump()),
                )
            except Exception as error:
                if failure is None:
                    # The run is over, so this kind says not to repeat it, also for a lack of memory
                    failure = attrs.evolve(
                        describe_error(
                            error=error,
                            kind=FailureKind.SIMULATION,
                            message_causes=job.message_causes,
                        ),
                        kind=FailureKind.SIMULATION,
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
    warning = history.describe_error() if history is not None else None
    ended = MemberEnded(
        member_id=job.member_id,
        attempt=attempt,
        status=status,
        summary=summary,
        failure=failure,
        reason=reason if status is MemberState.STOPPED else None,
        wall_time=clock.monotonic() - started,
        warnings=() if warning is None else (warning,),
        peak_memory=relay.memory.get_peak(),
    )
    yield (*relay.take(), ended)
