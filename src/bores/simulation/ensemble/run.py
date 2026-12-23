"""
Running several cases as one ensemble: its members, how they are run, and what comes back.

```python
import bores

members = [
    bores.Member(id=f"rate-{rate}", case=build_case, parameters={"rate": rate})
    for rate in (5_000, 10_000, 20_000)
]
ensemble = bores.Ensemble(members, name="rates", maximum_failures=1)
for update in bores.run(ensemble, display="bar"):
    if update.result is not None:
        print(update.member, update.result.status)
update.summary.as_dataframe()
```

A member is a built case, a `DeckMember` (a deck and the changes that make the member differ) or a
function that builds the case. A deck or a function is the light form: its case is built just
before the member runs and dropped when it ends, so only running members take memory.

How the parts fit together:

- `Ensemble` describes the work and changes nothing when it runs, so it can be run again.
- `Scheduler` (`bores.simulation.ensemble.scheduler`) decides which member starts when, and what a failure
  or a stop means.
- An `Executor` carries that out. `SerialExecutor` runs the members in this process, one after
  another. `ProcessExecutor` (`bores.simulation.ensemble.executors.process`) runs them in worker processes,
  several at once.
- `execute_member` is everything that happens where a member runs. It turns one `MemberJob` into
  `MemberEvent`s, and is the same for every executor.
- `run_ensemble` connects them: it feeds the events to the scheduler, the observers, the members'
  handles and the results, and yields an `EnsembleUpdate` for each.

**What a worker process has to do.** It receives a `MemberJob` and an attempt number, both
picklable, makes an `AttemptHandle`, and sends on every event of
`execute_member(job=..., attempt=..., handle=...)`:

1. one `MemberStarted`, unless the case could not be built or the member was stopped first;
2. any number of `MemberProgressed`, of which the last holds the last accepted step;
3. one `MemberEnded`, always last.

The events are small. The summary vectors and the step history go to files in `MemberJob.directory`
and never travel. A stop request calls `AttemptHandle.stop(reason)`. A worker that dies sends no
`MemberEnded`, so the executor makes one, with `FailureKind.CRASHED` or `OUT_OF_MEMORY`. An event of
an attempt that is over is ignored. `bores.simulation.ensemble.executors.worker` is that worker.
"""

import collections
import collections.abc
import contextlib
import enum
import functools
import gc
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time as clock
import traceback
import types
import typing
import weakref
from pathlib import Path
from uuid import uuid4

import attrs
import numpy as np

from bores.deck.file import DEFAULT_KEYWORDS, DeckFile
from bores.deck.keywords.solution import tvdpf_tracer
from bores.errors import EnsembleError, SimulationError, ValidationError
from bores.grids.base import CellStatus
from bores.reservoir.temperature import Temperature
from bores.schedule.summary import SummaryReport
from bores.serde.utils import safe_json_dumps
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.results import RunSummary
from bores.simulation.case.run import run_case
from bores.simulation.control import RunGroup, RunHandle, RunStatus, leave_current, make_current
from bores.simulation.ensemble.displays import (
    EnsembleInfo,
    EnsembleObserver,
    MemberProgress,
    build_ensemble_display_observer,
    describe_counts,
)
from bores.simulation.ensemble.resources.planning import (
    DEFAULT_MEMORY_FRACTION,
    MEBIBYTE,
    MEMORY_PER_CELL,
    SERIAL_ROW_LIMIT,
    WORKER_MEMORY_FLOOR,
    estimate_member_memory,
)
from bores.simulation.ensemble.scheduler import (
    TERMINAL_STATES,
    FailureKind,
    MemberRecord,
    MemberState,
    Scheduler,
    SchedulerMember,
    SchedulerOptions,
    WorkerPool,
)
from bores.simulation.monitoring.displays import Display
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import (
    Metric,
    MetricRecorder,
    read_peak_rss,
    read_process_rss,
)
from bores.simulation.monitoring.observers import RunObserver, notify
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport, WellReport
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.ledger import MaterialBalanceLedger
from bores.types import Boolean, Integer, Number, UnitSystem
from bores.wells.model import TubingPerformance

if typing.TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "AttemptHandle",
    "DeckMember",
    "Ensemble",
    "EnsembleEvent",
    "EnsembleOutput",
    "EnsembleSummary",
    "EnsembleUpdate",
    "Executor",
    "ExecutorName",
    "Member",
    "MemberEnded",
    "MemberEvent",
    "MemberFailure",
    "MemberJob",
    "MemberObserverFactory",
    "MemberProgressed",
    "MemberResult",
    "MemberSource",
    "MemberStarted",
    "ResultFiles",
    "SerialExecutor",
    "count_active_cells",
    "describe_error",
    "estimate_memory",
    "execute_member",
    "run_ensemble",
]

logger = logging.getLogger(__name__)

PROGRESS_INTERVAL = 0.25
"""Default of `Ensemble.progress_interval`: seconds between two progress reports of a member."""

MEMORY_TOLERANCE = 1.25
"""Default of `Ensemble.memory_tolerance`: how far a member may go over the memory assumed for it
before the measurement counts instead."""

GROWTH_LIMIT = 1.25
"""Default of `Ensemble.growth_limit`: how far a worker's memory may stay above that after its first
member before it is replaced. A reused worker was measured to grow 1-2%."""

LOW_MEMORY = WORKER_MEMORY_FLOOR
"""Default of `Ensemble.low_memory`: free bytes below which a crash is put down to the memory. A
worker that loads its kernels needs about this much."""

EXIT_TIMEOUT = 5.0
"""Default of `Ensemble.exit_timeout`: seconds a worker with no work has to exit. It takes less than
one."""

WORKER_MARKER = "BORES_ENSEMBLE_WORKER"
"""Environment variable with the parent's process id that a worker process has until it is up. An
ensemble started there is the parent's own, run again as the worker imports the main module. It is
fixed on purpose: the parent and its workers have to agree on it, so it is not a setting."""

MISSING_GUARD = (
    'The script that runs the ensemble has to start it under `if __name__ == "__main__":`, or in '
    "a function called from there. A worker process imports the script to find its functions, and "
    "without the guard that starts the ensemble again."
)
"""What to tell the user when a worker runs the parent's ensemble as it starts. It is a message, so
it is fixed on purpose."""

MESSAGE_CAUSES = 5
"""Default of `Ensemble.message_causes`: errors of a chain of causes a failure message takes in, at
most."""

RESULTS_FORMAT = 1
"""Version of the files of a results directory. It is fixed on purpose: it says how to read them, so
it is not a setting."""

MANIFEST_FILE = "manifest.json"
"""Default of `EnsembleOutput.manifest_file`: the file that marks a directory as holding the results
of an ensemble."""

RESULT_FILE = "summary.json"
"""Default of `EnsembleOutput.result_file`: the file with how a member ended. It is written last, so
a member without one has not ended."""

REPORT_FILE = "report.json"
"""Default of `EnsembleOutput.report_file`: the file with a member's summary vectors."""

HISTORY_FILE = "history.jsonl"
"""Default of `EnsembleOutput.history_file`: the file with a member's step and rejection reports, one
JSON object on each line."""

VALID_ID = re.compile(r"[A-Za-z0-9_]([A-Za-z0-9._-]*[A-Za-z0-9_-])?")
"""What a member id or an ensemble name may be, so it can name a directory on every platform."""

ExecutorName: typing.TypeAlias = typing.Literal["serial", "process"]
"""What runs the members: this process, one after another, or worker processes."""

MemberObserverFactory: typing.TypeAlias = typing.Callable[[str], typing.Sequence[RunObserver]]
"""Given a member's id, makes the observers of its run, in the process the member runs in."""


# Members


def _rebuild_deck_member(fields: dict[str, typing.Any]) -> "DeckMember":
    """Makes a `DeckMember` from its fields, for a pickle."""
    return DeckMember(**fields)


@attrs.frozen(kw_only=True, eq=False)
class DeckMember:
    """
    A member's case as a recipe: a deck, the options to load it with, and the changes that make the
    member differ from the others.

    Give the deck as a path unless it is parsed already. A worker process then reads it itself and
    the parent holds nothing. A `DeckFile` is used as it is in this process, which saves parsing it
    for every member that shares it. It cannot be pickled, so a pickle of the member keeps its path,
    encoding, unit system and strictness, and the deck is read again.
    """

    deck: str | Path | DeckFile
    """The deck: a path, raw text (whatever `DeckFile` takes) or a parsed `DeckFile`."""

    encoding: str | None = None
    """Text encoding of the deck file, `DeckFile`'s default if not given. Not for a `DeckFile`."""

    unit_system: UnitSystem | None = None
    """Unit system of the deck, found in the deck if not given. Not for a `DeckFile`."""

    strict: Boolean | None = None
    """Whether a malformed deck is an error (see `DeckFile`). Not for a `DeckFile`."""

    title: str | None = None
    """Title of the case, the deck's own if not given."""

    temperature: Temperature | Number | None = None
    """Reservoir temperature, as `SimulationCase.from_deck` takes it."""

    tubing_performance: (
        TubingPerformance | typing.Mapping[str, TubingPerformance | None] | None
    ) = None
    """What relates each well's BHP to its THP, as `SimulationCase.from_deck` takes it."""

    options: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """Any other argument of `SimulationCase.from_deck`, by name."""

    changes: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """
    Arguments of `SimulationCase.update` for the loaded case, by name. 
    For a worker process, a change that is a function has to be a module-level one.
    """

    def __attrs_post_init__(self) -> None:
        if isinstance(self.deck, DeckFile):
            given = [
                name
                for name in ("encoding", "unit_system", "strict")
                if getattr(self, name) is not None
            ]
            if given:
                raise ValidationError(
                    f"The deck is parsed already, so {', '.join(given)} cannot be changed. Give "
                    "them to its `DeckFile`, or give the path of the deck instead."
                )

    def __reduce__(self) -> tuple[typing.Callable[..., "DeckMember"], tuple[dict]]:
        """
        Pickles a parsed deck as what it takes to read it again.

        :raises ValidationError: If the deck was not read from a file, or has keywords of its own.
        """
        fields = {field.name: getattr(self, field.name) for field in attrs.fields(DeckMember)}
        deck = self.deck
        if isinstance(deck, DeckFile):
            if deck.path is None:
                raise ValidationError(
                    "A deck parsed from text cannot be sent to another process. Give the member "
                    "the path of the deck, or its text."
                )
            defaults = {keyword.name: keyword for keyword in DEFAULT_KEYWORDS}
            custom = sorted(
                name
                for name, keyword in deck._registry.items()
                if defaults.get(name) is not keyword and tvdpf_tracer(name) is None
            )
            if custom:
                raise ValidationError(
                    f"A deck with its own keywords ({', '.join(custom)}) cannot be sent to another "
                    "process. Build the case in a module-level function instead."
                )
            fields.update(
                deck=deck.path,
                encoding=deck.encoding,
                unit_system=deck.unit_system,
                strict=deck.strict,
            )
        return _rebuild_deck_member, (fields,)

    def build(self) -> SimulationCase:
        """
        Loads the deck and applies the changes.

        :returns: The case.
        """
        deck = self.deck
        if not isinstance(deck, DeckFile):
            settings: dict[str, typing.Any] = {
                "encoding": self.encoding,
                "unit_system": self.unit_system,
                "strict": self.strict,
            }
            deck = DeckFile(
                deck, **{name: value for name, value in settings.items() if value is not None}
            )
        case = SimulationCase.from_deck(
            deck,
            title=self.title,
            temperature=self.temperature,
            tubing_performance=self.tubing_performance,
            **self.options,
        )
        return case.update(**self.changes) if self.changes else case


def _check_id(*, value: str, what: str) -> None:
    """Refuses an id that could not name a directory."""
    if not VALID_ID.fullmatch(value):
        raise ValidationError(
            f"{what} {value!r} is not valid: use letters, digits, `_`, `-` and `.`, and do not "
            "start with `-` or `.` or end with `.`."
        )


@attrs.frozen(kw_only=True, eq=False)
class Member:
    """One run of an ensemble: its id, its case or how to build it, and what sets it apart."""

    case: SimulationCase | DeckMember | typing.Callable[..., SimulationCase]
    """
    The case, a `DeckMember`, or a function that builds the case and is called with `parameters` as
    its keyword arguments. The function is called where the member runs, just before it does. For a
    worker process it has to be a module-level function.
    """

    id: str | None = None
    """
    Name of the member, unique in the ensemble without regard to case. 
    Its position if not given.
    """

    parameters: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """What sets the member apart, such as one entry of `sample_latin_hypercube`. It is kept with
    the result, and is the arguments of `case` when that is a function."""

    memory: Integer | None = None
    """Bytes the member is expected to use, estimated if not given."""

    priority: Integer = 0
    """Members with a higher priority start first."""

    def __attrs_post_init__(self) -> None:
        if self.id is not None:
            _check_id(value=self.id, what="The member id")
        if not isinstance(self.case, (SimulationCase, DeckMember)) and not callable(self.case):
            raise ValidationError(
                "A member's `case` must be a `SimulationCase`, a `DeckMember` or a function that "
                f"builds a case, but is a {type(self.case).__name__}."
            )

    def build_case(self) -> SimulationCase:
        """
        Makes the case the member runs. A case that exists already is copied with
        `SimulationCase.update`, so running the member leaves it as it is.

        :returns: A case that no other run uses.
        :raises ValidationError: If the member's function returns something else.
        """
        if isinstance(self.case, DeckMember):
            return self.case.build()

        case = self.case if isinstance(self.case, SimulationCase) else self.case(**self.parameters)
        if not isinstance(case, SimulationCase):
            raise ValidationError(
                "The function that builds the case must return a `SimulationCase`, but returned "
                f"a {type(case).__name__}."
            )
        # Any change makes a copy, with its own timer and well arrays
        return case.update(summary=SummaryReport())


MemberSource: typing.TypeAlias = (
    Member
    | DeckMember
    | SimulationCase
    | DeckFile
    | str
    | Path
    | typing.Callable[..., SimulationCase]
)
"""What an `Ensemble` makes a member from. A `DeckFile` or a path is loaded with no options."""


def _to_members(sources: typing.Iterable[MemberSource]) -> tuple[Member, ...]:
    """Makes the members of an ensemble, numbering those without an id."""
    if isinstance(sources, (str, bytes, os.PathLike)) or not isinstance(
        sources, collections.abc.Iterable
    ):
        raise ValidationError(
            "An ensemble takes several cases, decks or members, but was given one "
            f"{type(sources).__name__}. Put it in a list."
        )

    members = []
    for index, source in enumerate(sources):
        if isinstance(source, (str, Path, DeckFile)):
            source = DeckMember(deck=source)
        member = source if isinstance(source, Member) else Member(case=source)
        members.append(member if member.id is not None else attrs.evolve(member, id=str(index)))
    return tuple(members)


def _in_unit_interval(instance: typing.Any, attribute: typing.Any, value: Number) -> None:
    """Validates a field that has to be more than 0 and at most 1."""
    if not 0 < value <= 1:
        raise ValidationError(f"`{attribute.name}` must be in (0, 1], but is {value}.")


def _at_least(
    minimum: Number, *, exclusive: Boolean = False
) -> typing.Callable[[typing.Any, typing.Any, Number], None]:
    """Makes a validator for a field that has to be at least (or, if exclusive, above) `minimum`."""

    def validate(instance: typing.Any, attribute: typing.Any, value: Number) -> None:
        if value < minimum or (exclusive and value == minimum):
            relation = "more than" if exclusive else "at least"
            raise ValidationError(
                f"`{attribute.name}` must be {relation} {minimum}, but is {value}."
            )

    return validate


def _check_file_name(*, name: str, setting: str) -> None:
    """Checks that a setting is the name of a file, not a path."""
    if not isinstance(name, str) or not name or name in (".", "..") or "\0" in name:
        raise ValidationError(f"`{setting}` must be a file name, but is {name!r}.")
    if "/" in name or "\\" in name:
        raise ValidationError(f"`{setting}` must be a file name without a path, but is {name!r}.")


@attrs.frozen(kw_only=True)
class ResultFiles:
    """The names of the files of a results directory."""

    manifest: str = MANIFEST_FILE
    """File of the directory that marks it as holding the results of an ensemble."""

    result: str = RESULT_FILE
    """File of a member with how it ended."""

    report: str = REPORT_FILE
    """File of a member with its summary vectors."""

    history: str = HISTORY_FILE
    """File of a member with its steps."""

    def __attrs_post_init__(self) -> None:
        names = {field.name: getattr(self, field.name) for field in attrs.fields(type(self))}
        for setting, name in names.items():
            _check_file_name(name=name, setting=f"{setting}_file")
        if len(set(names.values())) != len(names):
            raise ValidationError(f"The file names must all differ, but are {names}.")


@attrs.frozen(kw_only=True)
class EnsembleOutput:
    """
    What an ensemble writes to disk, and where.

    A results directory holds `manifest.json` and, in `members/<id>`, `summary.json` (how the member
    ended), `report.json` (its summary vectors) and `history.jsonl` (its steps). The names are the
    defaults of the four `..._file` settings. The manifest records the other three, so a directory
    is read with the names it was written with.
    """

    directory: Path | None = attrs.field(
        default=None, converter=attrs.converters.optional(lambda value: Path(value).absolute())
    )
    """
    The results directory, made if it is missing. `None` for a temporary one, removed when the
    ensemble's results are no longer used.
    """

    resume: Boolean = False
    """
    Skip the members that finished in an earlier run into `directory` and take their results from
    it. The others, failed and stopped ones included, are run. A member is known by its id and
    parameters only: a change of its case is not noticed.
    """

    history: Boolean = False
    """Whether to write every step of every member, for `MemberResult.load_history`."""

    manifest_file: str = MANIFEST_FILE
    """Name of the file that marks the directory as holding results. A resume has to give the same."""

    result_file: str = RESULT_FILE
    """Name of the file of a member with how it ended. A resume takes the name the directory has."""

    report_file: str = REPORT_FILE
    """Name of the file of a member with its summary vectors. A resume takes the name the directory
    has."""

    history_file: str = HISTORY_FILE
    """Name of the file of a member with its steps. A resume takes the name the directory has."""

    @property
    def files(self) -> ResultFiles:
        """The four file names."""
        return ResultFiles(
            manifest=self.manifest_file,
            result=self.result_file,
            report=self.report_file,
            history=self.history_file,
        )

    def __attrs_post_init__(self) -> None:
        self.files  # noqa: B018 - checks the names
        if self.resume and self.directory is None:
            raise ValidationError("`resume` needs the `directory` of the earlier run.")


@attrs.frozen(eq=False)
class Ensemble:
    """
    Several cases to run as one, and how to run them. Pass it to `bores.run`.

    A failed member does not stop the others or raise, unless `maximum_failures` says so.
    """

    members: tuple[Member, ...] = attrs.field(converter=_to_members)
    """The members, made from any `MemberSource`. They start in this order, by priority."""

    name: str = attrs.field(factory=lambda: uuid4().hex[:8], kw_only=True)
    """Name of the ensemble. A member's run id is `"<name>/<member id>"`. Random if not given."""

    executor: ExecutorName = attrs.field(default="serial", kw_only=True)
    """
    `"serial"` runs the members in this process, one after another. `"process"` runs several at
    once, each in a worker process. A script that uses it needs `if __name__ == "__main__":` around
    what it runs, and members given as a function need a module-level one.
    """

    worker_count: Integer | None = attrs.field(default=None, kw_only=True)
    """Worker processes at once, chosen from the cores and the memory if not given. The serial
    executor runs one member at a time whatever it is."""

    thread_count: Integer | None = attrs.field(default=None, kw_only=True)
    """Threads for each worker, a share of the cores if not given. The serial executor leaves the
    threads as they are."""

    memory_budget: Integer | None = attrs.field(default=None, kw_only=True)
    """Bytes for all workers, a share of what is free if not given."""

    maximum_failures: Integer | None = attrs.field(default=None, kw_only=True)
    """Failed members to put up with. One more stops the rest and `run` raises `EnsembleError`: `0`
    stops at the first failure. `None` never gives up."""

    member_timeout: Number | None = attrs.field(default=None, kw_only=True)
    """Seconds a member may take from its first step (see `SchedulerOptions.timeout_from_first_step`).
    One that takes longer is stopped and counts as failed. `None` for no limit."""

    scheduler_options: SchedulerOptions = attrs.field(factory=SchedulerOptions, kw_only=True)
    """Retries and the other policies. Its `maximum_failures` and `timeout` give way to the two
    fields above when those are set, and its `worker_count` and `memory_budget` always do."""

    output: EnsembleOutput = attrs.field(factory=EnsembleOutput, kw_only=True)
    """What to write to disk, and where."""

    progress_interval: Number = attrs.field(
        default=PROGRESS_INTERVAL, kw_only=True, validator=attrs.validators.ge(0)
    )
    """Seconds between two progress reports of a member, at least. The steps in between are only
    seen by member observers and the history. `0` reports every step, except that with worker
    processes a loop that is slower than the members gets only the latest."""

    memory_tolerance: Number = attrs.field(
        default=MEMORY_TOLERANCE, kw_only=True, validator=_at_least(1.0)
    )
    """How many times the memory assumed for a member it may use before the measurement takes the
    place of the assumption. At least `1`."""

    message_causes: Integer = attrs.field(
        default=MESSAGE_CAUSES, kw_only=True, validator=_at_least(1)
    )
    """Errors of a chain of causes a failure message takes in, at most. At least `1`."""

    worker_memory_floor: Integer = attrs.field(
        default=WORKER_MEMORY_FLOOR, kw_only=True, validator=_at_least(0, exclusive=True)
    )
    """Bytes a member is assumed to need besides its workspace: those of a worker that holds no case.
    More than `0`."""

    memory_per_cell: Integer = attrs.field(
        default=MEMORY_PER_CELL, kw_only=True, validator=_at_least(0)
    )
    """Workspace bytes a member is assumed to need for each active cell. At least `0`."""

    serial_row_limit: Integer = attrs.field(
        default=SERIAL_ROW_LIMIT, kw_only=True, validator=_at_least(0)
    )
    """Worker processes only: cells up to which every member gets one thread, since more would sit
    idle. At least `0`."""

    memory_fraction: Number = attrs.field(
        default=DEFAULT_MEMORY_FRACTION, kw_only=True, validator=_in_unit_interval
    )
    """Worker processes only: share of the available memory the workers may use, if `memory_budget`
    is not given. More than `0` and at most `1`."""

    growth_limit: Number = attrs.field(
        default=GROWTH_LIMIT, kw_only=True, validator=_at_least(1.0)
    )
    """Worker processes only: a worker whose memory stays more than this many times above that after
    its first member is replaced after the member. At least `1`."""

    low_memory: Integer = attrs.field(default=LOW_MEMORY, kw_only=True, validator=_at_least(0))
    """Worker processes only: bytes of free memory below which the end of a worker by a kill, an
    abort or a segmentation fault is put down to the memory. At least `0`."""

    exit_timeout: Number = attrs.field(
        default=EXIT_TIMEOUT, kw_only=True, validator=_at_least(0, exclusive=True)
    )
    """Worker processes only: seconds a worker with no work has to exit before it is killed. More
    than `0`."""

    def __attrs_post_init__(self) -> None:
        _check_id(value=self.name, what="The ensemble name")
        if not self.members:
            raise ValidationError("An ensemble needs at least one member.")
        if self.executor not in typing.get_args(ExecutorName):
            raise ValidationError(
                f"`executor` must be one of {list(typing.get_args(ExecutorName))}, but is "
                f"{self.executor!r}."
            )

        # File systems that ignore case would put two such members in one directory
        counts = collections.Counter(member_id.casefold() for member_id in self.member_ids)
        repeated = [name for name in self.member_ids if counts[name.casefold()] > 1]
        if repeated:
            raise ValidationError(f"Member ids must be unique, repeated: {', '.join(repeated)}")

    @property
    def member_ids(self) -> tuple[str, ...]:
        """Ids of the members, in order."""
        return tuple(str(member.id) for member in self.members)


@attrs.frozen(kw_only=True)
class MemberFailure:
    """Why a member failed, as text, so it can be sent and stored whatever was raised."""

    kind: FailureKind
    """What went wrong: the simulation, building the case, the worker, the memory or the time."""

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

    resumed: Boolean = False
    """Whether it finished in an earlier run and was not run again."""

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
        path = self.directory / self.files.report
        if not path.exists():
            raise ValidationError(
                f"Member {self.id!r} ({self.status.value}) wrote no summary vectors."
            )
        return SummaryReport.load(json.loads(path.read_bytes()))

    def load_history(self) -> HistoryObserver:
        """
        Reads every step of the run back.

        :returns: An observer as if it had watched the run. The `error` of a failed one has the
            message of the original, not its type.
        :raises ValidationError: If the run never started, or its history was not kept.
        """
        path = self.directory / self.files.history
        if not path.exists():
            raise ValidationError(
                f"Member {self.id!r} ({self.status.value}) has no history. Pass "
                "`output=EnsembleOutput(history=True)` to the ensemble to keep it."
            )

        history = _read_history(path=path, metrics=self.metrics)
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
    """The results in the order the members ended. Read `results` for the members' order."""

    @property
    def results(self) -> dict[str, MemberResult]:
        """The result of every member that has ended, by id, in the order of the members."""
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
        return tuple(id for id, result in self.results.items() if result.status is status)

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

    def as_dataframe(self) -> "pd.DataFrame":
        """
        Tabulates the members that have ended.

        :returns: One row per member: its id, status, parameters, the numbers of its run and its
            failure. A parameter named like another column is prefixed with `parameter_`.
        """
        import pandas as pd

        rows = []
        for result in self.results.values():
            summary = result.summary if result.summary is not None else RunSummary()
            failure = result.failure
            numbers = {
                "steps": summary.steps,
                "rejections": summary.rejections,
                "newton_iterations": summary.newton_iterations,
                "time": summary.time,
                "maximum_mass_balance_error": summary.maximum_mass_balance_error,
                "wall_time": result.wall_time,
                "peak_memory": result.peak_memory,
                "attempts": result.attempts,
                "failure": failure.kind.value if failure is not None else None,
                "message": failure.message if failure is not None else result.reason,
            }
            taken = {"member", "status", *numbers}
            parameters = {
                f"parameter_{name}" if name in taken else name: value
                for name, value in result.parameters.items()
            }
            rows.append({
                "member": result.id,
                "status": result.status.value,
                **parameters,
                **numbers,
            })
        return pd.DataFrame(rows)

    def raise_for_failures(self) -> None:
        """
        Raises if a member failed, for a script that needs all of them.

        :raises EnsembleError: If a member failed, naming each with its message.
        """
        if self.failed:
            raise EnsembleError(self.describe_failures(), summary=self)

    def describe_failures(self) -> str:
        """
        Says which members failed and why.

        :returns: One line for each failed member under a heading.
        """
        lines = [
            f"{id}: {result.failure.kind.value}: {result.failure.message}"
            for id, result in self.results.items()
            if result.failure is not None
        ]
        heading = f"{len(lines)} of {len(self.member_ids)} members of {self.name!r} failed:"
        return "\n  ".join([heading, *lines])


class EnsembleEvent(enum.Enum):
    """What an `EnsembleUpdate` is about."""

    MEMBER_STARTED = "member_started"
    """A member's case is built and its run starts."""

    MEMBER_PROGRESS = "member_progress"
    """A running member moved on."""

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

    summary: EnsembleSummary
    """The ensemble so far. The same object every time."""


# The results directory


def _to_plain(value: typing.Any) -> typing.Any:
    """Turns what JSON has no form for into something it has. Used as a `json` default."""
    if isinstance(value, (np.generic, np.ndarray)):
        return value.tolist()
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, types.MappingProxyType):
        return dict(value)
    # A `repr` may hold an address, which differs on every run
    return f"<{type(value).__module__}.{getattr(value, '__qualname__', type(value).__qualname__)}>"


def _dump_parameters(parameters: typing.Mapping[str, typing.Any]) -> str:
    """Writes parameters as text that is the same for equal ones, to compare them on a resume."""
    return json.dumps(dict(parameters), default=_to_plain, sort_keys=True)


def _write_file(*, path: Path, content: bytes) -> None:
    """Writes a file whole or not at all: under a temporary name first, then renamed."""
    temporary = path.with_name(f"{path.name}.partial")
    temporary.write_bytes(content)
    os.replace(temporary, path)


class ResultsDirectory:
    """Where an ensemble keeps its files. A temporary one is removed when nothing refers to it."""

    def __init__(self, *, output: EnsembleOutput, ensemble: Ensemble) -> None:
        """
        :param output: Where to write, and whether to go on from what is there.
        :param ensemble: The ensemble, for its name and members.
        :raises ValidationError: If the directory holds results and they are not to be resumed.
        """
        self.is_temporary = output.directory is None
        self.files = output.files
        if output.directory is None:
            self.path = Path(tempfile.mkdtemp(prefix="bores-ensemble-"))
            weakref.finalize(self, shutil.rmtree, self.path, ignore_errors=True)
        else:
            self.path = output.directory
            if (self.path / self.files.manifest).exists() and not output.resume:
                raise ValidationError(
                    f"{self.path} has the results of an ensemble already. Pass `resume=True` to "
                    "go on from them, or choose another directory."
                )
            self.path.mkdir(parents=True, exist_ok=True)
            if output.resume:
                self.files = self._read_files(default=self.files)

        manifest = {
            "format": RESULTS_FORMAT,
            "name": ensemble.name,
            "members": ensemble.member_ids,
            "files": {
                "result": self.files.result,
                "report": self.files.report,
                "history": self.files.history,
            },
        }
        _write_file(
            path=self.path / self.files.manifest, content=json.dumps(manifest, indent=2).encode()
        )

    def _read_files(self, *, default: ResultFiles) -> ResultFiles:
        """
        :param default: The names to use for what the manifest does not name.
        :returns: The file names the directory was written with, so that what is there is read
            as written. The `default` if there is no manifest or it names none.
        """
        try:
            names = json.loads((self.path / default.manifest).read_bytes())["files"]
            return ResultFiles(
                manifest=default.manifest,
                result=names["result"],
                report=names["report"],
                history=names["history"],
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            if not isinstance(error, FileNotFoundError):
                logger.warning(
                    "The file names of %s are not in its manifest, so %s are used: %s",
                    self.path,
                    default,
                    error,
                )
            return default

    def get_member_directory(self, member_id: str) -> Path:
        """
        :param member_id: Id of a member.
        :returns: The directory of its files, which may not exist yet.
        """
        return self.path / "members" / member_id

    def write_result(self, *, result: MemberResult) -> None:
        """
        Writes how a member ended.

        :param result: The result.
        :raises OSError: If it cannot be written.
        """
        summary = result.summary
        content = {
            "format": RESULTS_FORMAT,
            "member": result.id,
            "status": result.status,
            "reason": result.reason,
            "attempts": result.attempts,
            "wall_time": result.wall_time,
            "peak_memory": result.peak_memory,
            "parameters": dict(result.parameters),
            "summary": None if summary is None else attrs.asdict(summary),
            "failure": None if result.failure is None else attrs.asdict(result.failure),
        }
        result.directory.mkdir(parents=True, exist_ok=True)
        _write_file(
            path=result.directory / self.files.result,
            content=json.dumps(content, default=_to_plain, indent=2).encode(),
        )

    def read_finished(self, *, member: Member, metrics: tuple[Metric, ...]) -> MemberResult | None:
        """
        Reads the result of a member an earlier run finished.

        :param member: The member.
        :param metrics: The metrics of this run, for the result's history.
        :returns: The result, `None` if the member did not finish or its file cannot be read.
        :raises ValidationError: If the member had other parameters then.
        """
        member_id = str(member.id)
        directory = self.get_member_directory(member_id)
        try:
            content = json.loads((directory / self.files.result).read_bytes())
            if content["format"] != RESULTS_FORMAT:
                raise ValueError(f"format {content['format']!r} is not {RESULTS_FORMAT}")
            if content["status"] != MemberState.FINISHED.value:
                return None
            summary = _load_run_summary(content["summary"])
            stored = _dump_parameters(content["parameters"])
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning(
                "Member %r is run again: its earlier result cannot be read: %s", member_id, error
            )
            return None

        if stored != _dump_parameters(member.parameters):
            raise ValidationError(
                f"Member {member_id!r} finished earlier with other parameters ({stored}). Give it "
                "another id, or use another directory."
            )
        return MemberResult(
            id=member_id,
            status=MemberState.FINISHED,
            parameters=member.parameters,
            summary=summary,
            reason=content["reason"],
            attempts=content["attempts"],
            wall_time=content["wall_time"],
            peak_memory=content["peak_memory"],
            resumed=True,
            directory=directory,
            metrics=metrics,
            storage=self,
            files=self.files,
        )


def _to_tuples(fields: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """Turns the lists of a JSON object back into tuples."""
    return {
        name: tuple(value) if isinstance(value, list) else value for name, value in fields.items()
    }


def _load_run_summary(fields: typing.Mapping[str, typing.Any]) -> RunSummary:
    """Makes a `RunSummary` from its JSON object."""
    summary = RunSummary(**_to_tuples(fields))
    if fields["ledger"] is not None:
        summary.ledger = MaterialBalanceLedger(**_to_tuples(fields["ledger"]))
    return summary


class HistoryWriter(RunObserver):
    """Writes each report of a run to a file as it comes, so a run that is killed keeps the steps
    it took. `_read_history` reads it."""

    def __init__(self, *, path: Path) -> None:
        """
        :param path: The file, made when the run starts.
        """
        self.path = path
        self.file: typing.TextIO | None = None

    def write(self, *, kind: str, report: RunInfo | StepReport | RejectionReport) -> None:
        """
        Appends one line.

        :param kind: `"info"`, `"step"` or `"rejection"`.
        :param report: What to write.
        """
        if self.file is not None:
            line = {"kind": kind, **attrs.asdict(report)}
            self.file.write(json.dumps(line, default=_to_plain) + "\n")

    def close(self) -> None:
        """Closes the file, if it is open."""
        if self.file is not None:
            self.file.close()
            self.file = None

    def on_run_start(self, info: RunInfo) -> None:
        # Line buffered, so what was written survives the process
        self.file = open(self.path, "w", buffering=1, encoding="utf-8")
        self.write(kind="info", report=attrs.evolve(info, metrics=()))

    def on_step_accepted(self, report: StepReport) -> None:
        self.write(kind="step", report=report)

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.write(kind="rejection", report=report)

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        self.close()


def _read_history(*, path: Path, metrics: tuple[Metric, ...]) -> HistoryObserver:
    """Rebuilds the history a `HistoryWriter` wrote. A last line cut short is left out."""
    history = HistoryObserver()
    with open(path, encoding="utf-8") as file:
        for line in file:
            if not line.endswith("\n"):
                break
            fields = _to_tuples(json.loads(line))
            kind = fields.pop("kind")
            if kind == "info":
                fields["metrics"] = metrics
                history.on_run_start(RunInfo(**fields))
            elif kind == "step":
                fields["wells"] = tuple(WellReport(**well) for well in fields["wells"])
                history.on_step_accepted(StepReport(**fields))
            else:
                history.on_step_rejected(RejectionReport(**fields))
    return history


# Where a member runs


@attrs.frozen(kw_only=True, eq=False)
class MemberJob:
    """Everything it takes to run one member, in any process."""

    member_id: str
    """Id of the member."""

    run_id: str
    """Id of its run, `"<ensemble name>/<member id>"`."""

    member: Member
    """The member, which builds its case."""

    directory: Path
    """Directory for its files."""

    history: Boolean = False
    """Whether to write every step."""

    progress_interval: Number = PROGRESS_INTERVAL
    """Seconds between two progress events, at least."""

    files: ResultFiles = ResultFiles()
    """The names of the files in `directory`."""

    message_causes: Integer = MESSAGE_CAUSES
    """Errors of a chain of causes a failure message takes in, at most."""

    metrics: tuple[Metric, ...] = ()
    """Metrics of the run."""

    newton_options: NewtonOptions | None = None
    """Newton options that take the place of the case's."""

    member_observers: MemberObserverFactory | None = None
    """Makes the run's own observers."""

    validate: Boolean = True
    """Whether to validate the case before it runs."""


@attrs.frozen(kw_only=True)
class MemberStarted:
    """A member's case is built and its run starts."""

    member_id: str
    """Id of the member."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    info: RunInfo
    """What the run is about, without its metrics, which the receiver has."""


@attrs.frozen(kw_only=True)
class MemberProgressed:
    """A member took steps."""

    member_id: str
    """Id of the member."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    progress: MemberProgress
    """Its latest step."""

    memory: Integer | None = None
    """Bytes of resident memory its process has, `None` where that cannot be read."""


@attrs.frozen(kw_only=True)
class MemberEnded:
    """An attempt at a member is over."""

    member_id: str
    """Id of the member."""

    attempt: Integer
    """Which attempt at the member it is, from 1."""

    status: MemberState
    """`FINISHED`, `STOPPED` or `FAILED`. The scheduler decides what becomes of a failure."""

    summary: RunSummary | None = None
    """What the run did, without its report, `None` if it never started."""

    failure: MemberFailure | None = None
    """Why it failed."""

    reason: str | None = None
    """Why it stopped."""

    wall_time: Number = 0.0
    """Seconds it took, building the case included."""

    peak_memory: Integer | None = None
    """Most resident memory seen in its process, in bytes."""


MemberEvent: typing.TypeAlias = MemberStarted | MemberProgressed | MemberEnded
"""What an executor hears from a running member."""


class AttemptHandle(RunHandle):
    """
    The handle of one attempt at a member, held by whatever runs it.

    The member's own handle, the one in the `RunGroup`, has the same id and is the one
    `bores.stop(target=...)` finds, so this one stays out of the list of runs going. A new attempt
    gets a new one.
    """

    __slots__ = ()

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
    """Turns what a run tells its observers into events, keeping only the latest step between two
    progress events."""

    def __init__(self, *, job: MemberJob, attempt: Integer) -> None:
        """
        :param job: The member's job.
        :param attempt: Which attempt it is.
        """
        self.job = job
        self.attempt = attempt
        self.events: list[MemberEvent] = []
        """Events not taken yet."""
        self.rejections = 0
        self.last_rejection: RejectionReport | None = None
        self.pending: StepReport | None = None
        """The latest step, if no event has told of it."""
        self.reported_at: float | None = None
        self.memory = MemoryWatch()

    def report_pending(self) -> None:
        """Makes the event of the latest step, if there is none yet."""
        if self.pending is None:
            return
        progress = MemberProgress(
            member=self.job.member_id,
            report=self.pending,
            rejections=self.rejections,
            last_rejection=self.last_rejection,
        )
        self.events.append(
            MemberProgressed(
                member_id=self.job.member_id,
                attempt=self.attempt,
                progress=progress,
                memory=self.memory.current,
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
    """Lists an error and everything that led to it, the error first: the causes it names and the
    errors that were being handled when it was raised."""
    chain: list[BaseException] = []
    links: list[BaseException | None] = [error]
    while links:
        link = links.pop()
        if link is not None and all(link is not known for known in chain):
            chain.append(link)
            links.extend((link.__context__, link.__cause__))
    return chain


def describe_error(
    *, error: Exception, kind: FailureKind, message_causes: Integer = MESSAGE_CAUSES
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
        message=" Caused by ".join(messages),
        traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)),
    )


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
    started = clock.monotonic()
    relay = ProgressRelay(job=job, attempt=attempt)
    failure: MemberFailure | None = None
    kind = FailureKind.BUILD
    stepper: typing.Generator[typing.Any, None, None] | None = None
    try:
        job.directory.mkdir(parents=True, exist_ok=True)
        for name in (job.files.result, job.files.report, job.files.history):
            # An earlier attempt may have left its own
            (job.directory / name).unlink(missing_ok=True)

        observers: list[RunObserver] = [relay]
        if job.history:
            observers.append(HistoryWriter(path=job.directory / job.files.history))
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
        kind = FailureKind.SIMULATION
        for _ in stepper:
            yield relay.take()
    except Exception as error:
        failure = describe_error(error=error, kind=kind, message_causes=job.message_causes)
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
                _write_file(
                    path=job.directory / job.files.report,
                    content=safe_json_dumps(summary.report.dump()),
                )
            except OSError as error:
                if failure is None:
                    failure = describe_error(
                        error=error, kind=FailureKind.SIMULATION, message_causes=job.message_causes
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

    relay.report_pending()
    ended = MemberEnded(
        member_id=job.member_id,
        attempt=attempt,
        status=status,
        summary=summary,
        failure=failure,
        reason=reason if status is MemberState.STOPPED else None,
        wall_time=clock.monotonic() - started,
        peak_memory=relay.memory.get_peak(),
    )
    yield (*relay.take(), ended)


def estimate_memory(
    member: Member,
    *,
    worker_floor: Integer = WORKER_MEMORY_FLOOR,
    memory_per_cell: Integer = MEMORY_PER_CELL,
) -> int | None:
    """
    Says how much memory a member is expected to use.

    :param member: The member.
    :param worker_floor: Bytes of a worker that holds no case.
    :param memory_per_cell: Workspace bytes per cell.
    :returns: Bytes: what the member says, or an estimate from the cells of its case. `None` if the
        case is not built yet, so nothing is known.
    """
    if member.memory is not None:
        return int(member.memory)
    if isinstance(member.case, SimulationCase):
        return estimate_member_memory(
            cell_count=count_active_cells(member.case),
            worker_floor=worker_floor,
            memory_per_cell=memory_per_cell,
        )
    return None


def count_active_cells(case: SimulationCase) -> int:
    """
    :param case: A case.
    :returns: The cells its grid marks active. The run may leave out more, such as those with
        almost no pore volume.
    """
    grid = case.model.reservoir.grid
    if grid.cell_statuses is None:
        return int(grid.n_cells)
    return int(np.count_nonzero(grid.cell_statuses == CellStatus.ACTIVE))


class Executor(WorkerPool, typing.Protocol):
    """
    What runs the members. The scheduler gives it the commands of a `WorkerPool`, and the loop of
    the ensemble asks it for the events they lead to.

    All methods but `wake` are called by the one thread that iterates over the ensemble. See the
    module docstring for what the events of a member have to be.
    """

    worker_count: Integer
    """Members it runs at once."""

    thread_count: Integer | None
    """Threads each member may use, `None` if it leaves them alone."""

    memory_budget: Integer | None
    """Bytes the running members may use together, `None` for no limit."""

    uses_pilot: Boolean
    """Whether one member is best run alone first, to fill the kernel cache."""

    def guard(self) -> typing.ContextManager[None]:
        """Held while the ensemble's own code runs, and never while the caller's does. An executor
        that has to end its members in order when the user interrupts them does so here."""
        ...

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        """Take the jobs of every member that may be launched, by member id. Called once."""
        ...

    def wait(self, *, timeout: Number | None) -> typing.Sequence[MemberEvent]:
        """Return the events that have come in, waiting for one if there is none. It may return
        none, and does after `timeout` seconds (`None` for no limit) or when `wake` is called."""
        ...

    def wake(self) -> None:
        """Make a `wait` return, the next one if none is going. Called from any thread."""
        ...

    def close(self) -> typing.Sequence[MemberEvent]:
        """End every member that still runs, let go of everything and return the last events. The
        members have been asked to stop before. May be called twice."""
        ...


class SerialExecutor:
    """
    Runs the members in this process, one at a time, a step for each `wait`.

    Between two steps the caller has control, so stops, timeouts and the failure policy work as with
    worker processes. A step, or the building of a case, cannot be interrupted, so `kill` takes
    effect after it. The time the caller takes between two updates counts towards the timeout.
    """

    worker_count: Integer = 1
    """One member runs at a time."""

    thread_count: Integer | None = None
    """The threads are left as they are."""

    memory_budget: Integer | None = None
    """There is no limit, since one member may always run."""

    uses_pilot: Boolean = False
    """There is never more than one member to compile for."""

    def __init__(self) -> None:
        self._jobs: typing.Mapping[str, MemberJob] = {}
        self._active_id: str | None = None
        self._handle: AttemptHandle | None = None
        self._events: typing.Generator[tuple[MemberEvent, ...], None, None] | None = None
        self._woken = threading.Event()

    def guard(self) -> typing.ContextManager[None]:
        """
        :returns: A context manager that does nothing, so Ctrl-C raises in the member's step.
        """
        return contextlib.nullcontext()

    def open(self, *, jobs: typing.Mapping[str, MemberJob]) -> None:
        """
        :param jobs: The jobs, by member id.
        """
        self._jobs = jobs

    def launch(self, *, member_id: str, attempt: Integer) -> None:
        """
        Makes a member the active one. The next `wait` builds its case.

        :param member_id: Id of the member.
        :param attempt: Which attempt it is, from 1.
        :raises RuntimeError: If another member is active.
        """
        if self._active_id is not None:
            raise RuntimeError(f"Member {self._active_id!r} is still running.")
        job = self._jobs[member_id]
        self._active_id = member_id
        self._handle = AttemptHandle(id=job.run_id)
        self._events = execute_member(job=job, attempt=attempt, handle=self._handle)

    def request_stop(self, *, member_id: str, reason: str | None) -> None:
        """
        Asks the active member to stop after its step.

        :param member_id: Id of the member. Another one is not running, so it is ignored.
        :param reason: Why.
        """
        if self._handle is not None and member_id == self._active_id:
            self._handle.stop(reason)

    def kill(self, *, member_id: str) -> None:
        """
        Ends the active member's run without waiting for it to stop.

        :param member_id: Id of the member. Another one is not running, so it is ignored.
        """
        if member_id == self._active_id:
            self._release()

    def wait(self, *, timeout: Number | None) -> typing.Sequence[MemberEvent]:
        """
        Takes the active member one step further. With none active, as during the delay before a
        retry, it waits.

        :param timeout: Seconds to wait at most when no member is active.
        :returns: The events of the step.
        """
        if self._events is None:
            self._woken.wait(timeout=None if timeout is None else float(timeout))
            self._woken.clear()
            return ()
        events = next(self._events)
        if any(isinstance(event, MemberEnded) for event in events):
            self._release()
        return events

    def wake(self) -> None:
        """Ends a wait for a retry early."""
        self._woken.set()

    def close(self) -> typing.Sequence[MemberEvent]:
        """
        Ends the active member's run, if there is one.

        :returns: No events.
        """
        self._release()
        return ()

    def _release(self) -> None:
        """Ends the active run and frees its case, which the run's own closures keep in cycles."""
        if self._events is None:
            return
        self._events.close()
        self._events = None
        self._handle = None
        self._active_id = None
        gc.collect()


def build_executor(*, ensemble: Ensemble) -> Executor:
    """
    Makes the executor an ensemble asks for.

    :param ensemble: The ensemble.
    :returns: The executor, not opened yet.
    :raises ValidationError: For `"process"`, in a process that may not start others.
    """
    if ensemble.executor == "process":
        from bores.simulation.ensemble.executors.process import ProcessExecutor

        return ProcessExecutor(ensemble=ensemble)
    return SerialExecutor()


# The loop


HANDLE_STATUSES: dict[MemberState, RunStatus] = {
    MemberState.FINISHED: RunStatus.COMPLETED,
    MemberState.FAILED: RunStatus.FAILED,
    MemberState.STOPPED: RunStatus.STOPPED,
    MemberState.SKIPPED: RunStatus.STOPPED,
}
"""What a member's handle says after each way it can end."""


class EnsembleRun:
    """One run of an ensemble: it moves events from the executor to everyone who needs them."""

    def __init__(
        self,
        *,
        ensemble: Ensemble,
        executor: Executor,
        group: RunGroup,
        observers: list[EnsembleObserver],
        metrics: tuple[Metric, ...],
        newton_options: NewtonOptions | None,
        member_observers: MemberObserverFactory | None,
        validate: Boolean,
    ) -> None:
        """
        :param ensemble: The ensemble.
        :param executor: What runs its members.
        :param group: Gets a handle for each member.
        :param observers: The live observers. One that raises is taken out.
        :param metrics: Metrics of every member.
        :param newton_options: Newton options of every member.
        :param member_observers: Makes the observers of a member's run.
        :param validate: Whether to validate each case.
        """
        self.ensemble = ensemble
        self.executor = executor
        self.group = group
        self.observers = observers
        self.metrics = metrics
        self.members = {str(member.id): member for member in ensemble.members}
        self.storage = ResultsDirectory(output=ensemble.output, ensemble=ensemble)
        self.summary = EnsembleSummary(
            name=ensemble.name,
            member_ids=ensemble.member_ids,
            directory=None if self.storage.is_temporary else self.storage.path,
        )
        if ensemble.output.resume:
            for member_id, member in self.members.items():
                result = self.storage.read_finished(member=member, metrics=metrics)
                if result is not None:
                    self.summary.results_by_id[member_id] = result
        self.resumed_ids = tuple(self.summary.results)

        self.jobs = {
            member_id: MemberJob(
                member_id=member_id,
                run_id=f"{group.name}/{member_id}",
                member=member,
                directory=self.storage.get_member_directory(member_id),
                history=ensemble.output.history,
                progress_interval=ensemble.progress_interval,
                files=self.storage.files,
                message_causes=ensemble.message_causes,
                metrics=metrics,
                newton_options=newton_options,
                member_observers=member_observers,
                validate=validate,
            )
            for member_id, member in self.members.items()
            if member_id not in self.summary.results_by_id
        }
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
        """Bytes assumed for a member whose size is not known: that of the largest one of those
        that has started."""
        self.scheduler.set_default_memory(memory=self.default_memory)

        self.started = clock.monotonic()
        self.is_closed = False
        self.stop_requests: collections.deque[tuple[str, str]] = collections.deque()
        """Stops asked for, by any thread, that the scheduler has not heard of."""
        self.live_summaries: dict[str, RunSummary] = {}
        """How far each running member got, which is all there is if its worker dies."""
        self.started_at: dict[str, float] = {}
        """When each running member started."""
        self.live_memory: dict[str, int] = {}
        """Most memory each running member was seen to use."""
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
        notify(self.observers, "on_ensemble_start", info)
        logger.info(
            "Ensemble %s starts: %d members, %d finished earlier, %s executor.",
            info.name,
            len(info.member_ids),
            len(info.resumed_ids),
            info.executor,
        )
        self.executor.open(jobs=self.jobs)
        while True:
            while self.stop_requests:
                member_id, reason = self.stop_requests.popleft()
                self.scheduler.stop_member(member_id=member_id, reason=reason)
            self.scheduler.advance()
            yield from self.collect_ended()
            if self.scheduler.is_done:
                return

            wakeup = self.scheduler.next_wakeup()
            timeout = None if wakeup is None else max(0.0, wakeup - clock.monotonic())
            for event in self.executor.wait(timeout=timeout):
                yield from self.handle_event(event)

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
                    setattr(summary, field.name, field.default)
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
            )
            yield self.build_update(event=EnsembleEvent.MEMBER_STARTED, member=member_id)
        elif isinstance(event, MemberProgressed):
            self.scheduler.report_progress(member_id=member_id)
            self.report_memory(member_id=member_id, memory=event.memory)
            progress = event.progress
            summary = self.live_summaries[member_id]
            summary.steps = progress.report.step
            summary.rejections = progress.rejections
            summary.wall_time = clock.monotonic() - self.started_at[member_id]
            notify(self.observers, "on_member_progress", progress)
            yield self.build_update(
                event=EnsembleEvent.MEMBER_PROGRESS, member=member_id, report=progress.report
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

    def estimate(self, member: Member) -> int | None:
        """
        :param member: The member.
        :returns: Its expected memory by the ensemble's settings, `None` if nothing is known.
        """
        return estimate_memory(
            member,
            worker_floor=self.ensemble.worker_memory_floor,
            memory_per_cell=self.ensemble.memory_per_cell,
        )

    def estimate_cells(self, *, cell_count: Integer) -> int:
        """
        :param cell_count: Active cells.
        :returns: The memory of a member of that size by the ensemble's settings.
        """
        return estimate_member_memory(
            cell_count=cell_count,
            worker_floor=self.ensemble.worker_memory_floor,
            memory_per_cell=self.ensemble.memory_per_cell,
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

    def collect_ended(self) -> typing.Iterator[EnsembleUpdate]:
        """
        Makes the result of every member that has ended since the last call, also of those the
        scheduler ended by itself: skipped, stopped before their start, or killed.

        :returns: An iterator of an update for each.
        """
        for record in self.scheduler.records():
            if record.state in TERMINAL_STATES and record.id not in self.summary.results_by_id:
                result = self.build_result(record=record)
                self.summary.results_by_id[record.id] = result
                try:
                    self.storage.write_result(result=result)
                except (OSError, TypeError, ValueError):
                    logger.exception("The result of member %s could not be written.", record.id)

                self.finish_handle(result=result)
                notify(self.observers, "on_member_end", result)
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
            summary=ended.summary if ended is not None else live,
            failure=failure,
            reason=record.reason,
            attempts=record.attempts,
            wall_time=wall_time,
            peak_memory=peak_memory,
            directory=self.storage.get_member_directory(member_id),
            metrics=self.metrics,
            storage=self.storage,
            files=self.storage.files,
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
            self.scheduler.stop_all(reason=reason)
            for event in self.executor.close():
                for _ in self.handle_event(event):
                    pass

            for member_id in self.scheduler.running_ids:
                self.scheduler.report_stopped(member_id=member_id, reason=reason)

            for _ in self.collect_ended():
                pass
        finally:
            leave_current(self.group)
            self.summary.wall_time = clock.monotonic() - self.started
            logger.info("Ensemble %s ended: %s.", self.summary.name, describe_counts(self.summary))
            notify(self.observers, "on_ensemble_end", self.summary, error)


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
    group: RunGroup | None = None,
) -> typing.Generator[EnsembleUpdate, None, None]:
    """
    Runs the members of an ensemble, one after another or in worker processes, yielding progress.

    Arguments that make no sense are refused here, before the first member runs. The members run as
    the generator is iterated over. Each works on a copy of its case, so an ensemble can be run
    again. A member that fails does not raise: its `MemberResult` says why.

    :param ensemble: The ensemble: its members, the executor that runs them, the limits on workers,
        memory, time and failures, and what to write to disk.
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
    :param group: The `RunGroup` to add a handle to for each member, to stop them together or one
        by one. Its name takes the place of the ensemble's in the run ids. `None` (the default)
        makes one with the ensemble's name for the time of the run.
    :returns: A generator of `EnsembleUpdate`: one when a member starts, moves on or ends, and a
        last one when the ensemble ends. Its `summary` is one live object with every member's
        result so far.
    :raises ValidationError: If an observer is not an `EnsembleObserver`, two metrics share a name,
        `display` is unknown, or the results directory cannot be used.
    :raises EnsembleError: If this is a worker process that runs its parent's script again. While
        iterating, after the last update, if more members failed than `Ensemble.maximum_failures`.
    """
    if os.environ.get(WORKER_MARKER, str(os.getpid())) != str(os.getpid()):
        raise EnsembleError(MISSING_GUARD)
    for observer in observers:
        if not isinstance(observer, EnsembleObserver):
            raise ValidationError(
                f"An ensemble is watched by `EnsembleObserver`s, not by a "
                f"{type(observer).__name__}. To give each member's run its own observers, pass "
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
    executor = build_executor(ensemble=ensemble)

    def drive() -> typing.Generator[EnsembleUpdate, None, None]:
        # Made at the first item, so a generator that is never used leaves no files or handles
        with contextlib.ExitStack() as stack:
            members = (
                group if group is not None else stack.enter_context(RunGroup(name=ensemble.name))
            )
            yield from EnsembleRun(
                ensemble=ensemble,
                executor=executor,
                group=members,
                observers=live,
                metrics=tuple(metrics),
                newton_options=newton_options,
                member_observers=member_observers,
                validate=validate,
            ).drive()

    return drive()
