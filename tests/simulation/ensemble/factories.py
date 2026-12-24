"""Ensembles and events shared by the tests of the ensemble."""

import collections
import typing

import attrs

from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.executors.base import MemberProgressed
from bores.simulation.ensemble.members import Member
from bores.simulation.ensemble.observers import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.ensemble.results.base import EnsembleSummary, MemberFailure, MemberResult
from bores.simulation.monitoring.reports import RunInfo, StepReport
from bores.types import Integer, Number
from tests.simulation.factories import DAYS, build_case


def make_ensemble(*ids: str, **options: typing.Any) -> Ensemble:
    """An ensemble of like members that reports every step."""
    options.setdefault("progress_interval", 0)
    return Ensemble([Member(id=id, case=build_case) for id in ids], **options)


def make_info() -> RunInfo:
    return RunInfo(
        simulation_time=DAYS, n_cells=1, n_active_cells=1, components=("oil",), precision="float64"
    )


def make_progress(
    *, member: str, memory: Integer, time: Number = 0.0, newton_iterations: Integer = 0
) -> MemberProgressed:
    fields = {field.name: 0 for field in attrs.fields(StepReport)}
    report = StepReport(**{**fields, "step": 1, "wells": (), "metrics": {}})
    progress = MemberProgress(member=member, report=report, newton_iterations=newton_iterations)
    return MemberProgressed(
        member_id=member, attempt=1, progress=progress, memory=memory, time=time
    )


class Recorder(EnsembleObserver):
    """Keeps what it is told."""

    def __init__(self) -> None:
        self.info: EnsembleInfo | None = None
        self.events: list[tuple[str, str]] = []
        self.infos: dict[str, RunInfo] = {}
        self.steps: dict[str, list[StepReport]] = collections.defaultdict(list)
        self.progress_counts: dict[str, list[Integer]] = collections.defaultdict(list)
        self.progress_failures: dict[str, list[Integer]] = collections.defaultdict(list)
        self.ends: list[tuple[EnsembleSummary, BaseException | None]] = []
        self.retries: list[tuple[str, Integer, MemberFailure]] = []

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        self.info = info

    def on_member_start(self, member: str, info: RunInfo) -> None:
        self.events.append((member, "start"))
        self.infos[member] = info

    def on_member_progress(self, progress: MemberProgress) -> None:
        self.events.append((progress.member, "progress"))
        self.steps[progress.member].append(progress.report)
        self.progress_counts[progress.member].append(progress.state_count)
        self.progress_failures[progress.member].append(progress.state_failures)

    def on_member_retry(self, member: str, attempt: Integer, failure: MemberFailure) -> None:
        self.events.append((member, "retry"))
        self.retries.append((member, attempt, failure))

    def on_member_end(self, result: MemberResult) -> None:
        self.events.append((result.id, "end"))

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        self.ends.append((summary, error))


def summary_of(result: MemberResult) -> RunSummary:
    """The run summary of a member that has one."""
    assert result.summary is not None
    return result.summary


def failure_of(holder: typing.Any) -> MemberFailure:
    """The failure of a result, an update or an event that carries one."""
    assert holder.failure is not None
    return holder.failure
