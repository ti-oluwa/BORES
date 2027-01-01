"""
The main loop of an ensemble run.

`run_ensemble` feeds the events of the executor to the scheduler, the observers, the members' handles
and the results, and yields an `EnsembleUpdate` for each.
"""

import collections
import contextlib
import functools
import logging
import os
import threading
import time as clock
import typing

import attrs

from bores.errors import EnsembleError, ValidationError
from bores.simulation.case.results import RunSummary
from bores.simulation.control import (
    RunGroup,
    RunStatus,
    active_runs,
    leave_current,
    make_current,
)
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.displays import build_ensemble_display_observer, describe_counts
from bores.simulation.ensemble.executors.base import (
    Executor,
    MemberEnded,
    MemberEvent,
    MemberJob,
    MemberObserverFactory,
    MemberProgressed,
    MemberStarted,
    MemberStatesSaved,
)
from bores.simulation.ensemble.executors.process import ProcessExecutor
from bores.simulation.ensemble.executors.serial import SerialExecutor
from bores.simulation.ensemble.executors.worker import MISSING_GUARD, WORKER_MARKER
from bores.simulation.ensemble.members import Member, MemberSource, estimate_memory
from bores.simulation.ensemble.observers import (
    ENSEMBLE_HOOKS,
    EnsembleInfo,
    EnsembleObserver,
    has_ensemble_hooks,
)
from bores.simulation.ensemble.resources.planning import estimate_member_memory
from bores.simulation.ensemble.results.base import (
    EnsembleEvent,
    EnsembleSummary,
    EnsembleUpdate,
    MemberFailure,
    MemberResult,
)
from bores.simulation.ensemble.results.directory import ResultsDirectory
from bores.simulation.ensemble.results.states import MemberStates, get_states_file
from bores.simulation.ensemble.scheduler import (
    FailureKind,
    MemberRecord,
    MemberState,
    Scheduler,
    SchedulerMember,
    SchedulerOptions,
)
from bores.simulation.monitoring.displays import Display
from bores.simulation.monitoring.metrics import Metric, MetricRecorder
from bores.simulation.monitoring.observers import notify
from bores.simulation.monitoring.reports import StepReport
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.types import Boolean, Integer, Number

__all__ = ["run_ensemble"]

logger = logging.getLogger(__name__)


def build_executor(
    *, ensemble: Ensemble, shared: typing.Mapping[str, typing.Any] | None = None
) -> Executor:
    """
    Makes the executor an ensemble asks for.

    :param ensemble: The ensemble.
    :param shared: What every member gets besides its own case, by the name of the argument of `run`
        it came from.
    :returns: The executor, not opened yet.
    :raises ValidationError: For `"process"`, in a process that may not start others, or if what the
        members share cannot be sent to one.
    """
    if ensemble.executor == "process":
        return ProcessExecutor(ensemble=ensemble, shared=shared)
    return SerialExecutor()


HANDLE_STATUSES: dict[MemberState, RunStatus] = {
    MemberState.FINISHED: RunStatus.COMPLETED,
    MemberState.FAILED: RunStatus.FAILED,
    MemberState.STOPPED: RunStatus.STOPPED,
    MemberState.SKIPPED: RunStatus.STOPPED,
}
"""What a member's handle says after each way it can end."""


_going_names: set[str] = set()
"""The names of the ensembles going in this process, whose members have not all started."""
_going_lock = threading.Lock()


@contextlib.contextmanager
def reserve_run_ids(*, name: str, member_ids: typing.Sequence[str]) -> typing.Iterator[None]:
    """
    Makes sure the runs of an ensemble's members can have their ids until the ensemble is over, so
    that a clash is an error at the start and not a member that fails on the way.

    :param name: The first part of the ids.
    :param member_ids: Ids of the members.
    :returns: A context manager.
    :raises ValidationError: If an ensemble of that name, or a run with one of the ids, is going.
    """
    active = {handle.id for handle in active_runs()}
    clash = next((id for id in member_ids if f"{name}/{id}" in active), None)
    if clash is not None:
        raise ValidationError(f"A run with the id {f'{name}/{clash}'!r} is already going.")

    with _going_lock:
        if name in _going_names:
            raise ValidationError(
                f"An ensemble named {name!r} is already going. Give this one another name."
            )
        _going_names.add(name)
    try:
        yield
    finally:
        with _going_lock:
            _going_names.discard(name)


class EnsembleRun:
    """One run of an ensemble: it moves events from the executor to everyone who needs them."""

    def __init__(
        self,
        *,
        ensemble: Ensemble,
        executor: Executor,
        storage: ResultsDirectory,
        group: RunGroup,
        observers: list[EnsembleObserver],
        metrics: tuple[Metric, ...],
        newton_options: NewtonOptions | None,
        member_observers: MemberObserverFactory | None,
        validate: Boolean,
        profile: Boolean | None = None,
    ) -> None:
        """
        :param ensemble: The ensemble.
        :param executor: What runs its members.
        :param storage: Where its results go. It is released when the ensemble ends.
        :param group: Gets a handle for each member.
        :param observers: The live observers. One that raises is taken out.
        :param metrics: Metrics of every member.
        :param newton_options: Newton options of every member.
        :param member_observers: Makes the observers of a member's run.
        :param validate: Whether to validate each case.
        :param profile: Whether each member is profiled, `None` for what its spec says.
        """
        self.ensemble = ensemble
        self.executor = executor
        self.group = group
        self.observers = observers
        self.metrics = metrics
        self.members = {str(member.id): member for member in ensemble.members}
        self.storage = storage
        self.summary = EnsembleSummary(
            name=ensemble.name,
            member_ids=ensemble.member_ids,
            directory=None if self.storage.is_temporary else self.storage.path,
        )
        if ensemble.output.resume:
            for member in self.members.values():
                result = self.storage.read_finished(member=member, metrics=metrics)
                if result is not None:
                    self.summary.add(result=result)

        self.resumed_ids = tuple(self.summary.results)
        self.jobs = {
            member_id: MemberJob(
                member_id=member_id,
                run_id=f"{group.name}/{member_id}",
                member=member,
                directory=self.storage.get_member_directory(member_id),
                lock=self.storage.get_member_lock(member_id),
                # As long as a worker whose parent was killed can still be there
                lock_timeout=ensemble.scheduler_options.grace + ensemble.exit_timeout,
                history=ensemble.output.history,
                progress_interval=ensemble.progress_interval,
                files=self.storage.files,
                message_causes=ensemble.message_causes,
                metrics=metrics,
                newton_options=newton_options,
                member_observers=member_observers,
                validate=validate,
                profile=profile,
                states=ensemble.output.states,
                case_files=ensemble.output.case_files,
            )
            for member_id, member in self.members.items()
            if member_id not in self.summary.results_by_id
        }
        # A resumed ensemble has fewer members to run, so fewer workers can be of use
        self.executor.plan_for(members=[self.members[member_id] for member_id in self.jobs])
        self.share_memory_budget()
        self.scheduler = Scheduler(
            members=[
                SchedulerMember(
                    id=member_id,
                    memory=self.estimate(member) or 0,
                    priority=member.priority,
                )
                for member_id, member in self.members.items()
            ],
            pool=executor,
            clock=clock.monotonic,
            options=self.build_scheduler_options(),
            finished_ids=self.resumed_ids,
        )
        self.default_memory = self.estimate_cells(cell_count=0)
        """
        Bytes assumed for a member whose size is not known: that of the largest one of those
        that has started.
        """
        self.scheduler.set_default_memory(memory=self.default_memory)

        self.started = clock.monotonic()
        self.is_closed = False
        self.stop_requests: collections.deque[tuple[str, str]] = collections.deque()
        """Stops asked for, by any thread, that the scheduler has not heard of."""
        self.received: collections.deque[MemberEvent] = collections.deque()
        """Events the executor handed over that have not been handled. The caller can leave the loop
        at any update, so `finish` takes in the rest."""
        self.live_summaries: dict[str, RunSummary] = {}
        """How far each running member got, which is all there is if its worker dies."""
        self.started_at: dict[str, float] = {}
        """When each running member started."""
        self.live_memory: dict[str, int] = {}
        """Most memory each running member was seen to use."""
        self.live_states: dict[str, MemberStatesSaved] = {}
        """The last word of each running member on the states it has written."""
        self.last_events: dict[str, MemberEnded] = {}
        """How the last attempt at a member ended, until its result is made."""

        self.handles = {member_id: group.add(id=member_id) for member_id in self.members}
        for member_id, handle in self.handles.items():
            if member_id in self.summary.results_by_id:
                handle.finish(status=RunStatus.COMPLETED)
            else:
                handle.set_stop_callback(functools.partial(self.request_stop, member_id))

    def build_scheduler_options(self) -> SchedulerOptions:
        """
        :returns: The ensemble's scheduler options with its own limits and the executor's.
        """
        ensemble = self.ensemble
        changes: dict[str, typing.Any] = {
            "worker_count": self.executor.worker_count,
            "memory_budget": self.executor.memory_budget,
        }
        if ensemble.maximum_failures is not None:
            changes["maximum_failures"] = ensemble.maximum_failures
        if ensemble.member_timeout is not None:
            changes["timeout"] = ensemble.member_timeout
        if ensemble.scheduler_options.pilot is None:
            changes["pilot"] = self.executor.uses_pilot
        return attrs.evolve(ensemble.scheduler_options, **changes)

    def request_stop(self, member_id: str, reason: str) -> None:
        """
        Notes that a member's handle was stopped. Called by the thread that stopped it, so it only
        leaves a note for the loop, which owns the scheduler.

        :param member_id: Id of the member.
        :param reason: Why.
        """
        self.stop_requests.append((member_id, reason))
        self.executor.wake()

    def drive(self) -> typing.Generator[EnsembleUpdate, None, None]:
        """
        Runs the ensemble to its end.

        :returns: A generator of the updates.
        :raises EnsembleError: If more members failed than allowed, after the last update.
        """
        error: BaseException | None = None
        try:
            updates = self.advance()
            while True:
                with self.executor.guard():
                    update = next(updates, None)

                if update is None:
                    break
                self.summary.wall_time = clock.monotonic() - self.started
                # A member's run makes itself the current one, but `stop()` in the caller's loop
                # is meant for the ensemble
                make_current(self.group)
                yield update

            limit = self.scheduler.options.maximum_failures
            if limit is not None and self.scheduler.failure_count > limit:
                error = EnsembleError(self.summary.describe_failures(), summary=self.summary)
            self.close(error=error)
            yield EnsembleUpdate(event=EnsembleEvent.ENSEMBLE_ENDED, summary=self.summary)
        except BaseException as raised:
            error = raised
            raise
        finally:
            self.close(error=error)

        if error is not None:
            raise error

    def advance(self) -> typing.Iterator[EnsembleUpdate]:
        """
        The loop: stops, scheduler, executor, events, until every member has ended.

        :returns: An iterator of the members' updates.
        """
        info = EnsembleInfo(
            name=self.ensemble.name,
            member_ids=self.ensemble.member_ids,
            resumed_ids=self.resumed_ids,
            executor=self.ensemble.executor,
            worker_count=self.executor.worker_count,
            thread_count=self.executor.thread_count,
            metrics=self.metrics,
            pilot=bool(self.scheduler.options.pilot) and bool(self.jobs),
            directory=self.summary.directory,
        )
        notify(self.observers, "on_ensemble_start", info, summary=self.summary)
        logger.info(
            "Ensemble %s starts: %d members, %d finished earlier, %s executor.",
            info.name,
            len(info.member_ids),
            len(info.resumed_ids),
            info.executor,
        )
        self.executor.open(jobs=self.jobs)
        # Last, so an ensemble that cannot start leaves the directory unused
        self.storage.write_manifest()
        while True:
            while self.stop_requests:
                member_id, reason = self.stop_requests.popleft()
                self.scheduler.stop_member(member_id=member_id, reason=reason)

            self.scheduler.advance()
            yield from self.collect_retried()
            yield from self.collect_ended()
            if self.scheduler.is_done:
                return

            wakeup = self.scheduler.next_wakeup()
            timeout = None if wakeup is None else max(0.0, wakeup - clock.monotonic())
            self.received.extend(self.executor.wait(timeout=timeout))
            while self.received:
                yield from self.handle_event(self.received.popleft())

    def handle_event(self, event: MemberEvent) -> typing.Iterator[EnsembleUpdate]:
        """
        Passes one event on.

        :param event: What an executor heard. One of an attempt that is over is ignored.
        :returns: An iterator of the updates it leads to.
        """
        member_id = event.member_id
        record = self.scheduler.record(member_id)
        if record.state is not MemberState.RUNNING or record.attempts != event.attempt:
            return

        if isinstance(event, MemberStarted):
            handle = self.handles[member_id]
            summary = RunSummary()
            if handle.status is RunStatus.PENDING:
                handle.start(summary=summary)
            else:
                # Tried again: the handle goes on with the summary it has
                summary = handle.summary or summary
                for field in attrs.fields(RunSummary):
                    default = field.default
                    setattr(
                        summary,
                        field.name,
                        default.factory() if isinstance(default, attrs.Factory) else default,  # type: ignore[arg-type]
                    )

            self.live_summaries[member_id] = summary
            self.started_at[member_id] = clock.monotonic()
            if self.estimate(self.members[member_id]) is None:
                # The others like it are likely as large
                estimate = self.estimate_cells(cell_count=event.info.n_active_cells)
                self.default_memory = max(self.default_memory, estimate)
                self.scheduler.set_default_memory(memory=self.default_memory)

            notify(
                self.observers,
                "on_member_start",
                member_id,
                attrs.evolve(event.info, metrics=self.metrics),
                summary=self.summary,
            )
            yield self.build_update(event=EnsembleEvent.MEMBER_STARTED, member=member_id)
        elif isinstance(event, MemberProgressed):
            self.scheduler.report_progress(member_id=member_id)
            self.report_memory(member_id=member_id, memory=event.memory)
            progress = event.progress
            summary = self.live_summaries[member_id]
            summary.steps = progress.report.step
            summary.rejections = progress.rejections
            summary.newton_iterations = progress.newton_iterations
            summary.time = event.time
            summary.wall_time = clock.monotonic() - self.started_at[member_id]
            notify(self.observers, "on_member_progress", progress, summary=self.summary)
            yield self.build_update(
                event=EnsembleEvent.MEMBER_PROGRESS, member=member_id, report=progress.report
            )
        elif isinstance(event, MemberStatesSaved):
            self.live_states[member_id] = event
            states = self.get_states(member_id=member_id)
            yield EnsembleUpdate(
                event=EnsembleEvent.STATE_SAVED,
                member=member_id,
                states=states,
                state_count=event.count,
                summary=self.summary,
            )
        else:
            self.last_events[member_id] = event
            if event.status is MemberState.FINISHED:
                self.scheduler.report_completed(member_id=member_id)
            elif event.status is MemberState.STOPPED:
                self.scheduler.report_stopped(member_id=member_id, reason=event.reason)
            else:
                failure = event.failure
                self.scheduler.report_failure(
                    member_id=member_id,
                    kind=failure.kind if failure is not None else FailureKind.CRASHED,
                    message=failure.message if failure is not None else "",
                )
                logger.warning(
                    "Member %s failed at attempt %d (%s).",
                    member_id,
                    event.attempt,
                    failure.message if failure is not None else "no reason given",
                )
            yield from self.collect_ended()

    def get_states_file(self, *, member_id: str) -> str | None:
        """
        :param member_id: Id of the member.
        :returns: The name of the member's store of states in its directory, `None` if this run
            writes none.
        """
        output = self.ensemble.output.states
        if output is None:
            return None
        return get_states_file(stem=self.storage.files.states, format=output.format)

    def get_states(self, *, member_id: str) -> MemberStates | None:
        """
        :param member_id: Id of the member.
        :returns: The handle to the member's states, `None` if this run writes none.
        """
        file = self.get_states_file(member_id=member_id)
        if file is None:
            return None
        return MemberStates(path=self.storage.get_member_directory(member_id) / file)

    def share_memory_budget(self) -> None:
        """
        Gives each member's job its part of the memory budget: the budget over the workers, or
        what the member is expected to need with its tolerance where that is more. A member is
        never given more than the budget.
        """
        budget = self.executor.memory_budget
        if budget is None:
            return

        share = budget // max(1, int(self.executor.worker_count))
        for member_id, job in self.jobs.items():
            estimate = self.estimate(self.members[member_id]) or 0
            limit = min(budget, max(share, int(self.ensemble.memory_tolerance * estimate)))
            self.jobs[member_id] = attrs.evolve(job, memory_limit=limit)

    def estimate(self, member: Member) -> int | None:
        """
        :param member: The member.
        :returns: Its expected memory by the ensemble's settings, `None` if nothing is known.
        """
        return estimate_memory(
            member,
            worker_floor=self.ensemble.worker_memory_floor,
            memory_per_cell=self.ensemble.planned_memory_per_cell,
        )

    def estimate_cells(self, *, cell_count: Integer) -> int:
        """
        :param cell_count: Active cells.
        :returns: The memory of a member of that size by the ensemble's settings.
        """
        return estimate_member_memory(
            cell_count=cell_count,
            worker_floor=self.ensemble.worker_memory_floor,
            memory_per_cell=self.ensemble.planned_memory_per_cell,
        )

    def report_memory(self, *, member_id: str, memory: Integer | None) -> None:
        """
        Notes what a member uses, and corrects what the scheduler assumes if it is clearly more.

        :param member_id: Id of the member.
        :param memory: Bytes its process has, `None` if that is not known.
        """
        if memory is None:
            return
        self.live_memory[member_id] = max(int(memory), self.live_memory.get(member_id, 0))
        estimate = self.estimate(self.members[member_id]) or self.default_memory
        if memory > self.ensemble.memory_tolerance * estimate:
            self.scheduler.report_memory(member_id=member_id, memory=memory)

    def build_update(
        self,
        *,
        event: EnsembleEvent,
        member: str,
        report: StepReport | None = None,
        result: MemberResult | None = None,
    ) -> EnsembleUpdate:
        """
        :param event: What happened.
        :param member: Id of the member.
        :param report: Its latest step.
        :param result: How it ended.
        :returns: The update.
        """
        return EnsembleUpdate(
            event=event,
            member=member,
            report=report,
            result=result,
            summary=self.summary,
        )

    def collect_retried(self) -> typing.Iterator[EnsembleUpdate]:
        """
        Tells of every member that was started again since the last call.

        :returns: An iterator of an update for each.
        """
        while (record := self.scheduler.take_retried()) is not None:
            earlier = self.last_events.get(record.id)
            failure = earlier.failure if earlier is not None else None
            if failure is None or failure.kind is not record.failure_kind:
                failure = MemberFailure(
                    kind=record.failure_kind or FailureKind.CRASHED, message=record.message or ""
                )

            notify(
                self.observers,
                "on_member_retry",
                record.id,
                record.attempts,
                failure,
                summary=self.summary,
            )
            yield EnsembleUpdate(
                event=EnsembleEvent.MEMBER_RETRIED,
                member=record.id,
                attempt=record.attempts,
                failure=failure,
                summary=self.summary,
            )

    def collect_ended(self) -> typing.Iterator[EnsembleUpdate]:
        """
        Makes the result of every member that has ended since the last call, also of those the
        scheduler ended by itself: skipped, stopped before their start, or killed.

        :returns: An iterator of an update for each.
        """
        while (record := self.scheduler.take_ended()) is not None:
            result = self.build_result(record=record)
            self.summary.add(result=result)
            try:
                self.storage.write_result(result=result)
            except (OSError, TypeError, ValueError):
                logger.exception("The result of member %s could not be written.", record.id)

            for warning in result.warnings:
                logger.warning("Member %s: %s", record.id, warning)

            self.finish_handle(result=result)
            notify(self.observers, "on_member_end", result, summary=self.summary)
            yield self.build_update(
                event=EnsembleEvent.MEMBER_ENDED, member=record.id, result=result
            )

    def build_result(self, *, record: MemberRecord) -> MemberResult:
        """
        Puts together what the scheduler and the member itself say about its end.

        :param record: The scheduler's record of a member that has ended.
        :returns: The result.
        """
        member_id = record.id
        ended = self.last_events.pop(member_id, None)
        if ended is not None and ended.attempt != record.attempts:
            ended = None

        live = self.live_summaries.pop(member_id, None)
        started_at = self.started_at.pop(member_id, None)
        peak_memory = self.live_memory.pop(member_id, None)
        if ended is not None and ended.peak_memory is not None:
            peak_memory = int(ended.peak_memory)

        saved = self.live_states.pop(member_id, None)
        state_count = 0 if saved is None else saved.count
        state_failures = 0 if saved is None else saved.failures
        if ended is not None:
            state_count, state_failures = ended.state_count, ended.state_failures

        states_file = self.get_states_file(member_id=member_id)
        if (
            states_file is not None
            and not (self.storage.get_member_directory(member_id) / states_file).exists()
        ):
            # A member that never got to write one has no store
            states_file = None

        failure: MemberFailure | None = None
        if record.state is MemberState.FAILED and record.failure_kind is not None:
            failure = MemberFailure(kind=record.failure_kind, message=record.message or "")
            if ended is not None and ended.failure is not None:
                # The record's message is cut short
                failure = attrs.evolve(ended.failure, kind=record.failure_kind)

        wall_time: Number = 0.0
        if ended is not None:
            wall_time = ended.wall_time
        elif started_at is not None:
            wall_time = clock.monotonic() - started_at
        return MemberResult(
            id=member_id,
            status=record.state,
            parameters=self.members[member_id].parameters,
            summary=ended.summary if ended is not None and ended.summary is not None else live,
            failure=failure,
            reason=record.reason,
            attempts=record.attempts,
            wall_time=wall_time,
            warnings=ended.warnings if ended is not None else (),
            peak_memory=peak_memory,
            directory=self.storage.get_member_directory(member_id),
            metrics=self.metrics,
            storage=self.storage,
            files=self.storage.files,
            states_file=states_file,
            state_count=state_count,
            state_failures=state_failures,
        )

    def finish_handle(self, *, result: MemberResult) -> None:
        """
        Ends a member's handle as `run` would for one case.

        :param result: How the member ended.
        """
        handle = self.handles[result.id]
        summary, live = result.summary, handle.summary
        if summary is not None and live is not None and live is not summary:
            for field in attrs.fields(RunSummary):
                setattr(live, field.name, getattr(summary, field.name))

        status = HANDLE_STATUSES[result.status]
        reason = result.reason
        if summary is not None and summary.stopped_by_schedule and result.failure is None:
            status, reason = RunStatus.STOPPED, summary.stop_reason
        handle.finish(status=status, reason=reason)

    def handle_received(self) -> None:
        """Handles every event that has come in, for when nobody asks for the updates any more."""
        while self.received:
            for _ in self.handle_event(self.received.popleft()):
                pass

    def close(self, *, error: BaseException | None) -> None:
        """
        Ends what is still running, records it as stopped and tells the observers. Only the first
        call does anything.

        :param error: What ended the ensemble early, if anything did.
        """
        if self.is_closed:
            return
        self.is_closed = True
        reason = "The ensemble was closed."
        with self.executor.guard():
            if isinstance(error, (KeyboardInterrupt, SystemExit)):
                reason = "Interrupted."
                self.group.stop(reason)
            self.finish(reason=reason, error=error)

    def finish(self, *, reason: str, error: BaseException | None) -> None:
        """
        Does the work of `close`.

        :param reason: Why the members that still run are stopped.
        :param error: What ended the ensemble early, if anything did.
        """
        try:
            # What happened before the end counts as it would have, had the caller gone on
            self.handle_received()
            self.scheduler.stop_all(reason=reason)
            self.received.extend(self.executor.close())
            self.handle_received()

            for member_id in self.scheduler.running_ids:
                self.scheduler.report_stopped(member_id=member_id, reason=reason)

            for _ in self.collect_ended():
                pass
        finally:
            leave_current(self.group)
            self.storage.release()
            self.summary.wall_time = clock.monotonic() - self.started
            logger.info("Ensemble %s ended: %s.", self.summary.name, describe_counts(self.summary))
            notify(self.observers, "on_ensemble_end", self.summary, error)


@typing.overload
def run_ensemble(
    ensemble: Ensemble,
    *,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[EnsembleObserver] = (),
    member_observers: MemberObserverFactory | None = None,
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    group: RunGroup | None = None,
) -> typing.Generator[EnsembleUpdate, None, None]: ...
@typing.overload
def run_ensemble(
    ensemble: typing.Iterable[MemberSource],
    *,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[EnsembleObserver] = (),
    member_observers: MemberObserverFactory | None = None,
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    group: RunGroup | None = None,
) -> typing.Generator[EnsembleUpdate, None, None]: ...


def run_ensemble(
    ensemble: Ensemble | typing.Iterable[MemberSource],
    *,
    newton_options: NewtonOptions | None = None,
    observers: typing.Sequence[EnsembleObserver] = (),
    member_observers: MemberObserverFactory | None = None,
    metrics: typing.Sequence[Metric] = (),
    display: Display = "none",
    every: Integer = 1,
    validate: Boolean = True,
    profile: Boolean | None = None,
    group: RunGroup | None = None,
) -> typing.Generator[EnsembleUpdate, None, None]:
    """
    Runs the members of an ensemble, one after another or in worker processes, yielding progress.

    Arguments that make no sense are refused here, before the first member runs. The members run as
    the generator is iterated over. Each works on a copy of its case, so an ensemble can be run
    again. A member that fails does not raise: its `MemberResult` says why.

    **Scheduling happens when you ask for the next update.** The members run in worker processes
    meanwhile, but starting the next member, stopping one that took too long and the retry of a
    failed one are done by the loop that the generator is, which runs only inside `next`. A loop
    body that takes ten minutes leaves the workers that finish in the meantime idle for that long.
    Keep the body short, and do slow work in `observers=` or `member_observers=`, which run as the
    updates come in and not in the caller's loop body, or in another thread.

    **Close the generator if the loop may end early.** Leaving it with a `break` or an exception
    leaves the members to the garbage collector. `with contextlib.closing(run(...)) as updates:`
    stops the running members after their current step and ends the workers, and still leaves the
    results in `summary`, as the last update shows it.

    :param ensemble: The ensemble: its members, the executor that runs them, the limits on workers,
        memory, time and failures, and what to write to disk. Or several cases, decks,
        `DeckMember`s or `Member`s, which become an `Ensemble` with its defaults.
    :param newton_options: Newton options that take the place of those of every member's case.
        `None` (the default) uses each case's own.
    :param observers: `EnsembleObserver`s told of the start and the end of the ensemble and of its
        members, and of the latest step of each running one. One that raises is logged and dropped.
        None by default.
    :param member_observers: A function that is given a member's id and returns the `RunObserver`s
        of its run. They hear of every step, and live in the process the member runs in, so with
        worker processes it has to pickle. `None` (the default) for no such observers.
    :param metrics: `Metric`s evaluated in every member's run, each as often as its `every` says.
        One that raises is recorded as `NaN`. None by default.
    :param display: How to show progress, one display for all members: `"panel"` for a live
        terminal panel, `"bar"` for a progress bar, `"log"` for lines in the log, or `"none"` (the
        default).
    :param every: Accepted steps of a member between two lines of the log, 1 by default. The bar
        and the panel ignore it.
    :param validate: Whether to check each member's case with `SimulationCase.validate` before it
        runs. `True` by default.
    :param profile: Whether each member times its phases and counts its work. `None` (the
        default) takes `output_options.profile` of the member's run spec.
    :param group: The `RunGroup` to add a handle to for each member, to stop them together or one
        by one. Its name takes the place of the ensemble's in the run ids. `None` (the default)
        makes one with the ensemble's name for the time of the run.
    :returns: A generator of `EnsembleUpdate`: one when a member starts, moves on, is started again
        after a failure (`EnsembleEvent.MEMBER_RETRIED`) or ends, and a last one when the ensemble
        ends. Its `summary` is one live object with every member's
        result so far.
    :raises ValidationError: If an observer has none of the hooks of an `EnsembleObserver`, two metrics share a name,
        `display` is unknown, or what the members share cannot be sent to a worker process. While
        iterating, at the first item, if the results directory cannot be used or an ensemble of the
        same name is going.
    :raises EnsembleError: If this is a worker process that runs its parent's script again. While
        iterating, after the last update, if more members failed than `Ensemble.maximum_failures`.
    """
    if os.environ.get(WORKER_MARKER, str(os.getpid())) != str(os.getpid()):
        raise EnsembleError(MISSING_GUARD)

    ensemble = ensemble if isinstance(ensemble, Ensemble) else Ensemble(ensemble)
    for observer in observers:
        if not has_ensemble_hooks(observer):
            hooks = ", ".join(f"`{hook}`" for hook in ENSEMBLE_HOOKS)
            raise ValidationError(
                f"An ensemble is watched by `EnsembleObserver`s, not by a "
                f"{type(observer).__name__}, which has none of the hooks {hooks}. To give each member's run its own observers, pass "
                "`member_observers`, a function of the member's id. For the steps of every member, "
                "pass `output=EnsembleOutput(history=True)` to the ensemble and call "
                "`MemberResult.load_history()`."
            )

    # Refuses repeated names, which would otherwise fail every member
    MetricRecorder(metrics)
    live = list(observers)
    shown = build_ensemble_display_observer(display, every=every)
    if shown is not None:
        live.insert(0, shown)
    executor = build_executor(
        ensemble=ensemble,
        shared={
            "metrics": tuple(metrics),
            "member_observers": member_observers,
            "newton_options": newton_options,
        },
    )

    def drive() -> typing.Generator[EnsembleUpdate, None, None]:
        # Made at the first item, so a generator that is never used leaves no files or handles
        with contextlib.ExitStack() as stack:
            members = (
                group if group is not None else stack.enter_context(RunGroup(name=ensemble.name))
            )
            stack.enter_context(reserve_run_ids(name=members.name, member_ids=ensemble.member_ids))
            storage = ResultsDirectory(output=ensemble.output, ensemble=ensemble)
            stack.callback(storage.release)
            yield from EnsembleRun(
                ensemble=ensemble,
                executor=executor,
                storage=storage,
                group=members,
                observers=live,
                metrics=tuple(metrics),
                newton_options=newton_options,
                member_observers=member_observers,
                validate=validate,
                profile=profile,
            ).drive()

    return drive()
