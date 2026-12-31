"""What an ensemble gives back: how each member ended, the whole so far, and what happened last."""

import bisect
import enum
import glob
import typing
from pathlib import Path

import attrs
import numpy as np

from bores.dataframes import AnyDataFrame, Backend, Column, build_dataframe
from bores.errors import EnsembleError, SimulationError, ValidationError
from bores.filesystem.safety import join_below
from bores.logs.utils import escape_control_characters
from bores.schedule.summary import SummaryReport
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.results.files import MAXIMUM_REPORT_BYTES, ResultFiles, read_data
from bores.simulation.ensemble.results.history import read_history
from bores.simulation.ensemble.results.states import MemberStates
from bores.simulation.ensemble.scheduler import FailureKind, MemberState
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.reports import StepReport
from bores.types import Boolean, Integer, Number
from bores.utils import TABLE_WIDTH

if typing.TYPE_CHECKING:
    import pandas as pd
    import polars as pl

    from bores.simulation.ensemble.results.directory import ResultsDirectory

__all__ = ["EnsembleEvent", "EnsembleSummary", "EnsembleUpdate", "MemberFailure", "MemberResult"]


def get_parameter_column(*, name: str, values: list[typing.Any]) -> Column:
    """
    Makes the column of one parameter of the members for a data frame.

    :param name: The column's name.
    :param values: The parameter's value for each member, `None` for a member without it.
    :returns: A column of booleans, integers or floats if every value given is one, else of text,
        which is each value as `str` would write it.
    """
    given = [value for value in values if value is not None]
    if given and all(isinstance(value, (bool, np.bool_)) for value in given):
        return Column(
            name=name, values=[None if v is None else bool(v) for v in values], kind="bool"
        )
    if given and all(
        isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
        for value in given
    ):
        return Column(
            name=name, values=[None if v is None else int(v) for v in values], kind="int"
        )
    if given and all(
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        for value in given
    ):
        return Column(
            name=name,
            values=np.array([np.nan if v is None else v for v in values], dtype=np.float64),
            missing_is_null=True,
        )
    return Column(name=name, values=[None if v is None else str(v) for v in values], kind="str")


@attrs.frozen(kw_only=True)
class MemberFailure:
    """Why a member failed, as text, so it can be sent and stored whatever was raised."""

    kind: FailureKind
    """What went wrong: the simulation, building the case, the worker, the memory, the time or
    writing a file."""

    message: str
    """The error's message, followed by those of its causes."""

    error_type: str | None = None
    """Name of the exception's class, `None` if none was raised, as for a timeout."""

    traceback: str | None = None
    """The formatted traceback, if there was one."""


@attrs.frozen(kw_only=True, eq=False)
class MemberResult:
    """How a member ended. It is small: the summary vectors and the steps stay on disk."""

    id: str
    """Id of the member."""

    status: MemberState
    """`FINISHED`, `FAILED`, `STOPPED` or `SKIPPED` (not started, as too many others failed). A run
    ended by its own schedule is finished, and its summary has `stopped_by_schedule` set."""

    parameters: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """The member's parameters."""

    summary: RunSummary | None = None
    """
    What the run did, with `report=None` (see `load_report`), and how far it got if it did not
    finish. `None` if it never started.
    """

    failure: MemberFailure | None = None
    """Why it failed, `None` if it did not."""

    reason: str | None = None
    """Why it was stopped or skipped."""

    attempts: Integer = 0
    """Times it was started."""

    wall_time: Number = 0.0
    """Seconds its last attempt took, building the case included."""

    peak_memory: Integer | None = None
    """
    Most resident memory, in bytes, seen in its process while the member ran, `None` if it was not
    measured. It is the memory of the whole process, so with the serial executor it takes in what
    the caller holds.
    """

    warnings: tuple[str, ...] = ()
    """What is not as it should be though the run went on, such as a history cut short by a full
    disk."""

    resumed: Boolean = False
    """Whether it finished in an earlier run and was not run again."""

    states_file: str | None = None
    """Name, in `directory`, of the store of its model states, `None` if the ensemble wrote none."""

    state_count: Integer = 0
    """Model states written, as far as the member told: a member that was killed may have written
    more, which `load_states().count` says."""

    state_failures: Integer = 0
    """Writes of a state that failed."""

    directory: Path
    """Directory of its files. A temporary one is removed with the last result that uses it."""

    metrics: tuple[Metric, ...] = attrs.field(default=(), repr=False)
    """The metrics of the run, for the history."""

    storage: "ResultsDirectory | None" = attrs.field(default=None, repr=False)
    """What keeps a temporary directory in place."""

    files: ResultFiles = attrs.field(default=ResultFiles(), repr=False)
    """The names of the files in `directory`."""

    def load_report(self) -> SummaryReport:
        """
        Reads the summary vectors the run recorded, as `RunSummary.report` holds them after the run
        of one case. A failed or stopped member has those recorded until then.

        :returns: The report. `as_dataframe()` is the table of it.
        :raises ValidationError: If the member has none, since its run never started.
        """
        path = join_below(self.directory, self.files.report)
        if not path.exists():
            raise ValidationError(
                f"Member {self.id!r} ({self.status.value}) wrote no summary vectors."
            )
        return SummaryReport.load(read_data(path=path, maximum_bytes=MAXIMUM_REPORT_BYTES))

    def load_states(self) -> MemberStates:
        """
        Gives access to the model states the member wrote, which are read when asked for, one at
        a time. A failed, stopped or timed out member has those written before it ended.

        :returns: The handle to its states: `records`, `steps`, `times`, `load`, `load_latest`,
            `iterate` and `stream`.
        :raises ValidationError: If the ensemble wrote no states, or they were deleted.
        """
        if self.states_file is None:
            raise ValidationError(
                f"Member {self.id!r} ({self.status.value}) wrote no states: the ensemble was not "
                "asked to (pass `output=EnsembleOutput(directory=..., states=True)`), or the "
                "member ended before it wrote one."
            )
        path = join_below(self.directory, self.states_file)
        if not path.exists():
            raise ValidationError(
                f"The states of member {self.id!r} are not at {path}: it wrote none before it "
                "ended, or they were deleted."
            )
        checkpoints = next(
            self.directory.glob(f"{glob.escape(self.files.states)}.checkpoints.*"), None
        )
        return MemberStates(path=path, checkpoints=checkpoints)

    def load_history(self) -> HistoryObserver:
        """
        Reads every step of the run back.

        :returns: An observer as if it had watched the run. The `error` of a failed one has the
            message of the original, not its type.
        :raises ValidationError: If the run never started, or its history was not kept.
        """
        path = join_below(self.directory, self.files.history)
        if not path.exists():
            raise ValidationError(
                f"Member {self.id!r} ({self.status.value}) has no history. Pass "
                "`output=EnsembleOutput(history=True)` to the ensemble to keep it."
            )

        history = read_history(path=path, metrics=self.metrics)
        if self.summary is not None:
            has_report = (self.directory / self.files.report).exists()
            history.summary = attrs.evolve(
                self.summary, report=self.load_report() if has_report else None
            )
        if self.failure is not None:
            history.error = SimulationError(self.failure.message)
        return history


@attrs.define(kw_only=True, eq=False)
class EnsembleSummary:
    """What an ensemble has done so far. It is one live object, final after the last update."""

    name: str
    """The ensemble's name."""

    member_ids: tuple[str, ...]
    """Ids of all members, in the order they were given."""

    directory: Path | None = None
    """The results directory, `None` for a temporary one."""

    wall_time: Number = 0.0
    """Seconds since the ensemble started."""

    results_by_id: dict[str, MemberResult] = attrs.field(factory=dict, repr=False)
    """The results in the order the members ended. Read `results` for the members' order, and add
    one with `add`."""

    _positions: dict[str, int] = attrs.field(init=False, repr=False)
    """Where each member is in `member_ids`."""

    _ids: dict[MemberState, list[str]] = attrs.field(init=False, factory=dict, repr=False)
    """Ids of the members that ended in each way, in the order of the members."""

    def __attrs_post_init__(self) -> None:
        self._positions = {member_id: index for index, member_id in enumerate(self.member_ids)}
        for result in self.results_by_id.values():
            self._note(result=result)

    def _note(self, *, result: MemberResult) -> None:
        """Puts a result's id where it belongs among those that ended the same way."""
        ids = self._ids.setdefault(result.status, [])
        bisect.insort(ids, result.id, key=self._positions.__getitem__)

    def add(self, *, result: MemberResult) -> None:
        """
        Takes in how a member ended.

        :param result: The result of a member that has none yet.
        :raises ValidationError: If the member has one.
        """
        if result.id in self.results_by_id:
            raise ValidationError(f"Member {result.id!r} has ended before.")
        self.results_by_id[result.id] = result
        self._note(result=result)

    @property
    def results(self) -> dict[str, MemberResult]:
        """The result of every member that has ended, by id, in the order of the members. It is made
        at each call, so keep it rather than ask for it once for each member."""
        return {
            member_id: self.results_by_id[member_id]
            for member_id in self.member_ids
            if member_id in self.results_by_id
        }

    def get_ids(self, status: MemberState) -> tuple[str, ...]:
        """
        Lists the members that ended in one way.

        :param status: How they ended.
        :returns: Their ids, in the order of the members.
        """
        return tuple(self._ids.get(status, ()))

    @property
    def finished(self) -> tuple[str, ...]:
        """Ids of the members that ran to their end, in this run or an earlier one."""
        return self.get_ids(MemberState.FINISHED)

    @property
    def failed(self) -> tuple[str, ...]:
        """Ids of the members that failed."""
        return self.get_ids(MemberState.FAILED)

    @property
    def stopped(self) -> tuple[str, ...]:
        """Ids of the members that were stopped, before or during their run."""
        return self.get_ids(MemberState.STOPPED)

    @property
    def skipped(self) -> tuple[str, ...]:
        """Ids of the members that never started because too many others failed."""
        return self.get_ids(MemberState.SKIPPED)

    @typing.overload
    def as_dataframe(self, *, backend: typing.Literal["pandas"] = "pandas") -> "pd.DataFrame": ...
    @typing.overload
    def as_dataframe(self, *, backend: typing.Literal["polars"]) -> "pl.DataFrame": ...
    @typing.overload
    def as_dataframe(self, *, backend: Backend) -> AnyDataFrame: ...
    def as_dataframe(self, *, backend: Backend = "pandas") -> AnyDataFrame:
        """
        Tabulates the members that have ended, in the order of the members.

        The columns are `member`, `status`, a column for each parameter, then `steps`,
        `rejections`, `newton_iterations`, `time` (days simulated), `maximum_mass_balance_error`,
        `wall_time` (seconds), `peak_memory` (bytes), `attempts`, `states`, `failure` and
        `message` (why it failed, else why it was stopped or skipped, else its warnings). A
        parameter is a column of integers, booleans or floats where every member's value is
        one, and text otherwise; a member without the parameter has a missing value. A parameter
        named like another column is prefixed with `parameter_`. A member that never started has
        no steps and no mass balance error, which is missing. No member that ended gives the same
        columns with no rows.

        :param backend: `"pandas"` or `"polars"`. The library must be installed.
        :returns: A `pandas.DataFrame` or `polars.DataFrame`.
        :raises ImportError: If the library behind `backend` is not installed.
        """
        results = list(self.results.values())
        summaries = [
            result.summary if result.summary is not None else RunSummary() for result in results
        ]
        fixed = [
            "member",
            "status",
            "steps",
            "rejections",
            "newton_iterations",
            "time",
            "maximum_mass_balance_error",
            "wall_time",
            "peak_memory",
            "attempts",
            "states",
            "failure",
            "message",
        ]
        taken = set(fixed)
        names: dict[str, str] = {}
        for result in results:
            for name in result.parameters:
                if name not in names:
                    column = name
                    while column in taken:
                        column = f"parameter_{column}"
                    taken.add(column)
                    names[name] = column

        columns = [
            Column(name="member", values=[result.id for result in results], kind="str"),
            Column(name="status", values=[result.status.value for result in results], kind="str"),
        ]
        for name, column in names.items():
            columns.append(
                get_parameter_column(
                    name=column, values=[result.parameters.get(name) for result in results]
                )
            )
        columns += [
            Column(name="steps", values=[one.steps for one in summaries], kind="int"),
            Column(name="rejections", values=[one.rejections for one in summaries], kind="int"),
            Column(
                name="newton_iterations",
                values=[one.newton_iterations for one in summaries],
                kind="int",
            ),
            Column(
                name="time",
                values=np.array([one.time for one in summaries], dtype=np.float64),
            ),
            Column(
                name="maximum_mass_balance_error",
                values=np.array(
                    [
                        one.maximum_mass_balance_error if result.summary is not None else np.nan
                        for one, result in zip(summaries, results, strict=True)
                    ],
                    dtype=np.float64,
                ),
                missing_is_null=True,
            ),
            Column(
                name="wall_time",
                values=np.array([result.wall_time for result in results], dtype=np.float64),
            ),
            Column(
                name="peak_memory", values=[result.peak_memory for result in results], kind="int"
            ),
            Column(name="attempts", values=[result.attempts for result in results], kind="int"),
            Column(name="states", values=[result.state_count for result in results], kind="int"),
            Column(
                name="failure",
                values=[
                    result.failure.kind.value if result.failure is not None else None
                    for result in results
                ],
                kind="str",
            ),
            Column(
                name="message",
                values=[
                    result.failure.message
                    if result.failure is not None
                    else result.reason or " ".join(result.warnings) or None
                    for result in results
                ],
                kind="str",
            ),
        ]
        return build_dataframe(columns, backend=backend)

    def raise_for_failures(self) -> None:
        """
        Raises if a member failed, for a script that needs all of them.

        :raises EnsembleError: If a member failed, naming each with its message.
        """
        if self.failed:
            raise EnsembleError(self.describe_failures(), summary=self)

    def describe_failures(
        self, *, table: Boolean = False, table_width: Integer = TABLE_WIDTH
    ) -> str:
        """
        Says which members failed and why.

        :param table: Draw the failures as a table of member, kind and message, rather than lines.
        :param table_width: Columns the table is drawn within, if `table` is set.
        :returns: One line for each failed member under a heading, or a table of them.
        """
        failed = [
            (id, result.failure.kind.value, escape_control_characters(result.failure.message))
            for id, result in self.results.items()
            if result.failure is not None
        ]
        heading = f"{len(failed)} of {len(self.member_ids)} members of {self.name!r} failed:"
        if table:
            from bores.utils import render_table

            return render_table(
                title=heading,
                columns=("member", "kind", "message"),
                rows=[(str(id), kind, message) for id, kind, message in failed],
                width=table_width,
            )

        lines = [f"{id}: {kind}: {message}" for id, kind, message in failed]
        return "\n  ".join([heading, *lines])


class EnsembleEvent(enum.Enum):
    """What an `EnsembleUpdate` is about."""

    MEMBER_STARTED = "member_started"
    """A member's case is built and its run starts."""

    MEMBER_PROGRESS = "member_progress"
    """A running member moved on."""

    MEMBER_RETRIED = "member_retried"
    """A member that failed is started again. `EnsembleUpdate.attempt` is the new attempt and
    `failure` is what it failed with. It has no result yet."""

    STATE_SAVED = "state_saved"
    """More model states of a running member are written and can be read. `EnsembleUpdate.states`
    reads them and `MemberProgress.state_count` counts them."""

    MEMBER_ENDED = "member_ended"
    """A member finished, failed, was stopped or was skipped."""

    ENSEMBLE_ENDED = "ensemble_ended"
    """Every member has ended. The last update, and the only one if there was nothing to run."""


@attrs.frozen(kw_only=True)
class EnsembleUpdate:
    """What `run` yields for an ensemble."""

    event: EnsembleEvent
    """What happened."""

    member: str | None = None
    """Id of the member it happened to, `None` when the ensemble ended."""

    report: StepReport | None = None
    """The member's latest accepted step, for `MEMBER_PROGRESS`."""

    result: MemberResult | None = None
    """How the member ended, for `MEMBER_ENDED`. `result.summary` is its `RunSummary`."""

    states: MemberStates | None = None
    """The member's model states written so far, for `STATE_SAVED`."""

    state_count: Integer | None = None
    """How many are written, for `STATE_SAVED`."""

    attempt: Integer | None = None
    """Which attempt at the member starts, from 2, for `MEMBER_RETRIED`."""

    failure: MemberFailure | None = None
    """What the earlier attempt failed with, for `MEMBER_RETRIED`."""

    summary: EnsembleSummary
    """The ensemble so far. The same object every time."""
