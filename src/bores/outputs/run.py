"""
The result files of a run as it goes: which files, where, and the object that writes to them
at every accepted step.

`OutputPlan` says what a run writes. `RunOutputs` is what a run opens from it: it works out the
vectors the case's schedule records, writes the specification file, appends one row for each
accepted step to the summary file, appends a group to the restart file at the steps its cadence
asks for, and closes the files when the run ends, for any reason. A run that is continued from a
checkpoint cuts the files back to the checkpoint's time and appends to them. A failed write does
not stop the run. It is kept as an `OutputError`, logged once, and the step it failed at is left
out of the file: the next step is written.
"""

import datetime
import enum
import logging
import numbers
import os
import re
import typing
from pathlib import Path

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.files.locks import FileLock
from bores.files.names import to_path
from bores.files.safety import MAXIMUM_NAME_BYTES, check_name
from bores.outputs.connections import MINIMUM_PAIR_TRANSMISSIBILITY, sort_connections
from bores.outputs.evaluation import RowReader
from bores.outputs.grid import write_grid_file
from bores.outputs.initial import write_initial_file
from bores.outputs.naming import CaseFiles, OutputFile, SeparateFile, to_file_text
from bores.outputs.records import RecordFile, write_records
from bores.outputs.records.shapes import as_number_vector, as_whole_vector
from bores.outputs.reports.formats import BalanceReport, ReportFormat, RunReport
from bores.outputs.reports.periods import ReportStepTable
from bores.outputs.reports.sinks import (
    FLUSH_EVERY,
    LOG_MAXIMUM_BYTES,
    ROTATED_FILES,
    TABLE_MAXIMUM_BYTES,
)
from bores.outputs.restart import (
    RestartCadence,
    RestartDetails,
    RestartFile,
    RestartLayout,
    RestartMode,
    RestartSchedule,
    RestartWriter,
    build_restart_layout,
    date_after,
    get_period_index,
)
from bores.outputs.restart.layout import HeaderItem, get_phase_code
from bores.outputs.resume import SummaryCut, find_summary_cut
from bores.outputs.rft import RFTSchedule, RFTWriter, find_rft_cut
from bores.outputs.separate import (
    SeparateRestartWriter,
    SeparateSummaryCut,
    SeparateSummaryWriter,
    find_separate_restart_cut,
    find_separate_summary_cut,
)
from bores.outputs.summary import (
    DEFAULT_START_DATE,
    SPECIFICATION_NAME_WIDTH,
    SummaryFile,
    SummaryLayout,
    SummaryWriter,
    build_layout,
    collect_columns,
    layout_records,
    read_layout,
    write_column_records,
)
from bores.outputs.units import (
    FileQuantity,
    file_unit_system,
    get_units,
    to_file_factor,
    unit_code,
)
from bores.schedule.base import ScheduleContext, ScheduleItem
from bores.schedule.summary import (
    SHARED_VALUES_KEY,
    RecordSummary,
    Summary,
    SummaryReport,
    get_workspace,
)
from bores.simulation.runspec.options.output import RFTRequest
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PathOrStr,
    Phases,
    TwoDimensions,
    UnitSystem,
)
from bores.wells.summary import WellBottomHolePressure

__all__ = [
    "DEFAULT_CASE_NAME",
    "DEFAULT_FLUSH_INTERVAL",
    "OutputError",
    "OutputFormat",
    "OutputPlan",
    "OutputRequest",
    "ResumePoint",
    "RunOutputs",
    "collect_summary_quantities",
    "count_report_steps",
    "resolve_output_plan",
]

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel
    from bores.deck import DeckFile
    from bores.reservoir.model import Reservoir
    from bores.reservoir.state import ReservoirState
    from bores.simulation.runspec.options.output import OutputOptions
    from bores.solvers.assembly.topology import Connections
    from bores.timestep.targets import TimeTargets
    from bores.wells.runtime.compile import CompiledWellSystem
    from bores.wells.runtime.workspace import WellsWorkspace

logger = logging.getLogger(__name__)

DEFAULT_CASE_NAME = "CASE"
"""The base name of the files of a run whose plan gives none."""

DEFAULT_FLUSH_INTERVAL: Number = 30.0
"""Seconds between the times the summary file is forced to disk, unless the plan says otherwise."""


class OutputFormat(enum.Enum):
    """How a file is written: as the binary records that other programs read, or as text."""

    BINARY = "binary"
    """Binary records, the form every viewer reads."""

    FORMATTED = "formatted"
    """The same records as text, which can be read and compared as it is."""


MAXIMUM_CASE_NAME_BYTES: Integer = MAXIMUM_NAME_BYTES - 32
"""The most bytes of a case name: an extension, the name of the lock file and that of a file being
written add up to fewer than 32."""

MAXIMUM_FAILURES: Integer = 200
"""The most distinct failures of a run that are kept one by one. The rest are counted together."""

MAXIMUM_FAILURE_CHARACTERS: Integer = 2000
"""The most characters kept of the message of a failure."""

OTHER_FAILURES = ("other files", "OutputError", "Further failures, which are not kept one by one.")
"""What the failures past `MAXIMUM_FAILURES` are kept as."""

DEFAULT_REPORTS: tuple[ReportFormat, ...] = (RunReport(), ReportStepTable(), BalanceReport())
"""The reports a plan writes unless it is given others."""


OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE = "BORES_OUTPUT_DIR"
"""The environment variable that names the directory `outputs=True` writes under, each case in a
directory of its own. It only chooses the place and never turns writing on."""

DEFAULT_OUTPUT_DIRECTORY = "outputs"
"""The directory `outputs=True` writes under without the variable, relative to where the run is
started, so that files are never put beside a deck."""


def resolve_output_plan(
    outputs: "OutputRequest", *, options: "OutputOptions", title: str
) -> "OutputPlan | None":
    """
    Turns what a run is asked to write into a plan.

    :param outputs: `None` or `False` to write nothing, `True` for the files the case asks for in
        the default directory, a directory for those files there, or a plan taken as it is.
    :param options: The output options of the case.
    :param title: The title of the case, which names the files of a case without a deck file.
    :returns: The plan, `None` for nothing to write.
    """
    if outputs is None or outputs is False:
        return None
    if isinstance(outputs, OutputPlan):
        return outputs

    from bores.outputs.deck import make_output_plan

    name = options.file_name
    if name is None:
        try:
            check_name(title, what="case name")
            name = title
        except ValidationError:
            name = DEFAULT_CASE_NAME

    if outputs is True:
        root = os.environ.get(OUTPUT_DIRECTORY_ENVIRONMENT_VARIABLE) or DEFAULT_OUTPUT_DIRECTORY
        directory = Path(root) / name
    else:
        directory = to_path(outputs)
    return make_output_plan(options=options, directory=directory, name=name)


@attrs.frozen(kw_only=True, slots=True)
class OutputPlan:
    """Which files a run writes, where, and how often they are forced to disk."""

    directory: Path = attrs.field(converter=to_path)
    """The directory of the files. It is made if it is not there."""

    name: str = DEFAULT_CASE_NAME
    """The base name of the files, which is the name of each before its extension."""

    formats: tuple[OutputFormat, ...] = attrs.field(
        default=(OutputFormat.BINARY,), converter=tuple
    )
    """The forms to write the files in. Each is a file of its own, so both can be asked for."""

    restart: RestartCadence | RestartSchedule | None = attrs.field(factory=RestartCadence)
    """Which steps get a group in the restart file, `None` for no restart file. A `RestartSchedule`
    changes the cadence as the run goes. The state at the start and at the end of the run is
    always written."""

    column_summary: Boolean = False
    """Whether to write the summary by vector (`ESMRY`) too when the run ends."""

    report_steps_only: Boolean = False
    """Whether the summary gets a row at the start, at every report step and at the end of the run
    only, and not at every accepted step (`RPTONLY`)."""

    grid: Boolean = True
    """Whether to write the grid file (`EGRID`) when the run starts."""

    initial: Boolean = True
    """Whether to write the static properties file (`INIT`) when the run starts."""

    reports: tuple[ReportFormat, ...] = attrs.field(
        factory=lambda: DEFAULT_REPORTS, converter=tuple
    )
    """The text reports to write, each into the file of its extension (`.PRT`, `.DBG`, `.MSG`),
    several in one file in the order given. Empty for none."""

    rotated_reports: tuple[OutputFile, ...] = attrs.field(default=ROTATED_FILES, converter=tuple)
    """The report files that are rotated at `log_maximum_bytes`, keeping the newest lines. The
    others stop taking lines at `table_maximum_bytes`."""

    log_maximum_bytes: Integer = LOG_MAXIMUM_BYTES
    """The size of a rotated report."""

    table_maximum_bytes: Integer = TABLE_MAXIMUM_BYTES
    """The size of a report that is not rotated."""

    report_flush_every: Integer = FLUSH_EVERY
    """Accepted steps between the times the report files are flushed to the system, besides every
    `flush_interval` seconds."""

    rft: Boolean | tuple[RFTRequest, ...] = attrs.field(
        default=True, converter=lambda value: value if isinstance(value, bool) else tuple(value)
    )
    """
    The RFT file (`.RFT`): `True` writes it at the times the deck asks (`WRFT`, `WRFTPLT`),
    `False` never, and requests given here are used in place of the deck's. Nothing is made and
    nothing is done for a run that asks for none.
    """

    unified: Boolean = True
    """
    Whether one summary file and one restart file hold the whole run. Without it there is a
    summary file for each report step (`.S0001`) and a restart file for each group (`.X0001`),
    numbered by its report step (deck `MULTOUT`).
    """

    overwrite: Boolean = False
    """Whether to replace files that are there. Without it a run whose files exist is refused
    before its first step. A run that continues from a checkpoint appends to its files and
    replaces nothing."""

    flush_interval: Number = DEFAULT_FLUSH_INTERVAL
    """Seconds between the times the summary file is forced to disk. Each step is written to the
    system as it is accepted, so a killed run loses nothing of it, but a power cut loses at most
    this much of the run."""

    def __attrs_post_init__(self) -> None:
        check_name(self.name, what="case name")
        if len(self.name.encode("utf-8", errors="surrogatepass")) > MAXIMUM_CASE_NAME_BYTES:
            raise ValidationError(
                f"The case name must be at most {MAXIMUM_CASE_NAME_BYTES} bytes long, as the names "
                "of its files add to it."
            )

        for name, values, kind in (
            ("formats", self.formats, OutputFormat),
            ("reports", self.reports, ReportFormat),
            ("rotated_reports", self.rotated_reports, OutputFile),
        ):
            if not all(isinstance(value, kind) for value in values):
                raise ValidationError(f"`{name}` holds `{kind.__name__}` values, not {values!r}.")

        if not isinstance(self.rft, (bool, np.bool_)) and not all(
            isinstance(request, RFTRequest) for request in self.rft
        ):
            raise ValidationError(
                f"`rft` is `True`, `False` or `RFTRequest` values, not {self.rft!r}."
            )
        if not isinstance(self.restart, (RestartCadence, RestartSchedule, type(None))):
            raise ValidationError(
                f"`restart` is a `RestartCadence`, a `RestartSchedule` or `None`, not "
                f"{self.restart!r}."
            )
        if isinstance(self.flush_interval, bool) or not isinstance(
            self.flush_interval, numbers.Real
        ):
            raise ValidationError(
                f"`flush_interval` is a number of seconds, not {self.flush_interval!r}."
            )

        if not self.formats:
            raise ValidationError("An output plan needs at least one format to write.")

        if len(set(self.formats)) != len(self.formats):
            raise ValidationError(f"The formats {self.formats} repeat one.")

        for name in ("log_maximum_bytes", "table_maximum_bytes", "report_flush_every"):
            if not getattr(self, name) >= 1:
                raise ValidationError(f"`{name}` is at least 1, not {getattr(self, name)}.")

        if not self.flush_interval >= 0:
            raise ValidationError(
                f"`flush_interval` is seconds and cannot be negative, not {self.flush_interval}."
            )

    @classmethod
    def from_deck(
        cls,
        deck_file: "DeckFile",
        *,
        directory: "PathOrStr",
        name: str | None = None,
        **changes: typing.Any,
    ) -> "OutputPlan":
        """
        Makes the plan a deck asks for: the restart file by `RPTRST`, the text form by `FMTOUT`, the
        static properties file by `INIT`, and the name of the deck's file for the name of the files.

        :param deck_file: The deck.
        :param directory: Where the files go.
        :param name: The base name of the files, the name of the deck's file if left out.
        :param changes: Fields of the plan to set instead of what the deck says.
        :returns: The plan.
        """
        from bores.outputs.deck import load_output_plan

        return load_output_plan(deck_file=deck_file, directory=directory, name=name, **changes)

    @property
    def writes_restart(self) -> Boolean:
        """Whether the plan writes a restart file."""
        if isinstance(self.restart, RestartSchedule):
            return self.restart.is_written
        return self.restart is not None

    @property
    def restart_is_every_step(self) -> Boolean:
        """Whether the restart file gets a group at every accepted step, whenever the cadence is
        the one that asks for it."""
        cadences = (
            [cadence for _, cadence in self.restart.entries]
            if isinstance(self.restart, RestartSchedule)
            else [self.restart]
        )
        return any(
            cadence is not None and cadence.mode is RestartMode.EVERY_STEP for cadence in cadences
        )

    def get_restart_cadence(self, *, time: Number) -> RestartCadence | None:
        """
        Gives the cadence of the restart file in force at a time.

        :param time: The elapsed time, in the unit of the model.
        :returns: The cadence, `None` for none.
        """
        if isinstance(self.restart, RestartSchedule):
            return self.restart.at(time=time)
        return self.restart

    @property
    def files(self) -> CaseFiles:
        """The names of the files of the run."""
        return CaseFiles(directory=self.directory, name=self.name)


OutputRequest = OutputPlan | PathOrStr | bool | None
"""What a run is asked to write, see `resolve_output_plan`."""


@attrs.define(slots=True)
class OutputError:
    """A write that failed, with when, and how often the same failure came again."""

    step: Integer
    """The accepted step the failure was first met at, 0 for the start of the run."""

    time: Number
    """The elapsed time of that step, in the time unit of the model."""

    target: str
    """What was being written: a file, or a summary vector that could not be read."""

    kind: str
    """The name of the kind of error."""

    message: str
    """What the error said."""

    count: Integer = 1
    """How many times this same failure happened."""

    last_step: Integer = 0
    """The step it last happened at."""


@attrs.define(slots=True)
class FormatFiles:
    """The files of one form that a run writes."""

    format: OutputFormat
    """The form of the files."""

    specification: Path
    """The path of the specification file."""

    summary: Path
    """The path of the summary file."""

    restart: Path | None = None
    """The path of the restart file, `None` if the plan writes none."""

    grid: Path | None = None
    """The path of the grid file, `None` if the plan writes none."""

    initial: Path | None = None
    """The path of the static properties file, `None` if the plan writes none."""

    writer: SummaryWriter | SeparateSummaryWriter | None = None
    """The writer of the summary file, `None` until it is open and after it failed to open."""

    restart_writer: RestartWriter | SeparateRestartWriter | None = None
    """The writer of the restart file, `None` until it is open and after it failed to open."""


@attrs.frozen(kw_only=True, slots=True)
class ResumePoint:
    """
    What a run that continues from a checkpoint, or starts from a restart file, tells its files.
    """

    time: Number
    """The elapsed time the run goes on from, in the unit of the model."""

    steps: Integer | None = None
    """The accepted steps of the run up to the checkpoint, `None` for a run from a restart file,
    which does not hold them."""

    summary: SummaryReport | None = None
    """The vectors the checkpoint recorded, which a summary file that is not there yet starts
    with."""


def get_open_wells(wells: "CompiledWellSystem") -> NumberArray[OneDimension]:
    """
    :param wells: The compiled wells.
    :returns: Whether each well is in effect and open.
    """
    return (wells.schedule_statuses == 1) & (wells.open_statuses == 1)


def describe_vectors(
    layout: SummaryLayout, *, formatted: Boolean = False
) -> list[tuple[str, str, Integer, str]]:
    """
    Describes the vectors of a layout as a specification file holds them, to tell whether two
    layouts are of the same vectors. A name in a file is cut to the width of the file.

    :param layout: The layout.
    :param formatted: Whether the file is a text one, which holds some names differently.
    :returns: For each vector its keyword, name, number and unit.
    """
    return [
        (
            vector.mnemonic,
            to_file_text(vector.name, formatted=formatted)[:SPECIFICATION_NAME_WIDTH].strip(),
            vector.number,
            unit,
        )
        for vector, unit in zip(layout.vectors, layout.units, strict=True)
    ]


def merge_report_times(
    *, targets: "TimeTargets", until: Number, tolerance: Number
) -> NumberArray[OneDimension]:
    """
    Lists the times a run is made to land on, up to a time, each once: the times of the case and
    the occurrences of its recurring targets, with those within `tolerance` of each other taken as
    one and the start left out, as it is not a report step.

    :param targets: The times the case lands on.
    :param until: The last time to list.
    :param tolerance: How close two times must be to be one.
    :returns: The times, ascending.
    """
    pieces = [np.asarray(targets.times, dtype=np.float64)]
    for target in targets.periodic:
        last = until if target.end is None or target.end > until else target.end
        if last >= target.start:
            count = int((last - target.start) // target.every) + 1
            pieces.append(target.start + target.every * np.arange(count, dtype=np.float64))

    times = np.sort(np.concatenate(pieces))
    times = times[times > tolerance]
    if times.shape[0] == 0:
        return as_number_vector(times)

    # A time that is within the tolerance of the one kept before it is the same time
    kept = np.empty(times.shape[0], dtype=np.bool_)
    kept[0] = True
    last_kept = times[0]
    for index in range(1, times.shape[0]):
        kept[index] = times[index] - last_kept > tolerance
        if kept[index]:
            last_kept = times[index]
    return as_number_vector(times[kept])


def count_report_steps(*, targets: "TimeTargets", time: Number, tolerance: Number) -> Integer:
    """
    Counts the times a run is made to land on, up to a time. This is the number of the report
    step the run is at when it lands on `time`.

    :param targets: The times the case lands on.
    :param time: The elapsed time.
    :param tolerance: How close a target must be to count as reached.
    :returns: The number of distinct times of the targets at or before `time`: two targets at one
        time count once, and the occurrences of a recurring target count each. A target at the
        start does not count.
    """
    times = merge_report_times(targets=targets, until=time + tolerance, tolerance=tolerance)
    return int(np.searchsorted(times, time + tolerance, side="right"))


def collect_summary_quantities(
    items: typing.Iterable["ScheduleItem[CompiledBlackOilModel]"],
) -> dict[str, "Summary[CompiledBlackOilModel]"]:
    """
    Finds the vectors a schedule records.

    :param items: The items of the schedule.
    :returns: Each vector by its key, in the order the schedule first records them. A key that
        two items record is taken once.
    """
    found: dict[str, Summary[CompiledBlackOilModel]] = {}
    for item in items:
        action = item.action
        if isinstance(action, RecordSummary):
            for quantity in action.quantities:
                found.setdefault(
                    quantity.key, typing.cast("Summary[CompiledBlackOilModel]", quantity)
                )
    return found


class RunOutputs:
    """
    The files one run writes. Make it before the run, `start` it when the case is built, call
    `step` after each accepted step, and `finish` it when the run ends. Nothing here raises after
    the files are opened. Failures are kept in `errors`.
    """

    def __init__(self, *, plan: OutputPlan, resume: Boolean = False) -> None:
        """
        Checks that the files can be written, makes their directory, and takes the one claim to
        write them.

        :param plan: Which files to write.
        :param resume: Whether the run continues an earlier one, from a checkpoint or a restart
            file. The files that are there are then kept, cut back to where the run goes on from
            and appended to, and none is refused.
        :raises FileExistsError: If a file is there and the plan does not allow replacing it,
            and the run is not a continued one.
        :raises FileLockError: If another run is writing files of the same name in the directory.
        :raises OSError: If the directory cannot be made.
        """
        self.plan = plan
        """What to write."""

        self.resume = resume
        """Whether the files that are there are continued."""

        self.errors: list[OutputError] = []
        """The failures, one for each kind, with how many times each happened."""

        self.failures: dict[tuple[str, str, str], OutputError] = {}
        """The failures by what was written, the kind of error and its message."""

        self.files: list[FormatFiles] = []
        """The files of each form."""

        self.layout: SummaryLayout | None = None
        """The vectors of the summary file, once the run has started."""

        self.restart_layout: RestartLayout | None = None
        """What the groups of the restart file share, once the run has started."""

        self.quantities: list[Summary[CompiledBlackOilModel]] = []
        """The vectors to read at each step, in the order of the file."""

        self.reader = RowReader(quantities=())
        """What reads the vectors into a row."""

        self.values: NumberArray[OneDimension] = np.empty(0, dtype=np.float64)
        """The values of the vectors at the step in progress, reused for every step."""

        self.shared: dict[typing.Hashable, typing.Any] = {}
        """What the vectors read in one step share, as they do when the schedule records them."""

        self.extra: dict[str, object] = {}
        """The context extras of a step with the shared values, made by `get_extra`."""

        self.extra_source: typing.Mapping[str, object] | None = None
        """The extras `extra` was made from."""

        self.unit_system: UnitSystem | None = None
        """The unit system the values are in."""

        self.start_date: datetime.datetime = DEFAULT_START_DATE
        """The date that elapsed time `0` stands for."""

        self.last_sequence: Integer = -1
        """The number of the report step of the last group written to the restart file."""

        self.last_period: tuple[Integer, Integer] | None = None
        """The year and month of the last group written to the restart file."""

        self.last_row_time: Number = 0.0
        """The elapsed time of the last row given to `step`."""

        self.previous_row_time: Number = 0.0
        """The elapsed time of the row before it, which is when the last step began."""

        self.held_row: tuple[Number, Integer, Integer] | None = None
        """The time, step and report step number of a row left out because only report steps are
        written, which the run's end writes if the run ends there."""

        self.last_row_step: Integer = -1
        """The accepted steps of the run at the last row given to `step`."""

        self.last_restart_step: Integer = -1
        """The accepted steps of the run at the last group written to the restart file."""

        self.separate_cuts: dict[OutputFormat, SeparateSummaryCut] = {}
        """For a run that continues with a summary file for each report step, what they keep."""

        self.stale: list[Path] = []
        """The files of later report steps of a continued run, removed when the run starts."""

        self.rft_schedule: RFTSchedule | None = None
        """Which wells get an RFT when, `None` for a run that writes none."""

        self.rft_writers: dict[OutputFormat, RFTWriter] = {}
        """The writers of the RFT file, made at the first date that has a well to write."""

        self.resume_point: ResumePoint | None = None
        """Where the checkpoint is, for a run that continues."""

        self.summary_cuts: dict[Path, SummaryCut] = {}
        """For each summary file that continues, where it is cut back to, found when the run
        starts."""

        self.restart_cuts: dict[Path, tuple[Integer, Integer]] = {}
        """For each restart file that continues, the number of the report step it ends at and the
        byte offset to cut it back to, found when the run starts."""

        self.report_times: NumberArray[OneDimension] = np.empty(0, dtype=np.float64)
        """The times the case lands on, each once, up to `report_times_until`."""

        self.report_times_until: Number = -1.0
        """The time up to which `report_times` lists, `-1` before it is first made."""

        self.report_times_of: TimeTargets | None = None
        """The targets `report_times` was made from."""

        self.last_row_is_report: Boolean = False
        """Whether the last row given to `step` was at a time the case lands on."""

        self.closed = False
        """Whether the run has ended and the files are closed."""

        self.lock: FileLock | None = None
        """The claim on writing the files of this name in the directory."""

        names = plan.files
        for format in plan.formats:
            formatted = format is OutputFormat.FORMATTED
            self.files.append(
                FormatFiles(
                    format=format,
                    specification=names.path(OutputFile.SMSPEC, formatted=formatted),
                    summary=names.path(OutputFile.UNSMRY, formatted=formatted),
                    restart=names.path(OutputFile.UNRST, formatted=formatted)
                    if plan.writes_restart
                    else None,
                    grid=names.path(OutputFile.EGRID, formatted=formatted) if plan.grid else None,
                    initial=names.path(OutputFile.INIT, formatted=formatted)
                    if plan.initial
                    else None,
                )
            )
        self.column_path: Path | None = (
            names.path(OutputFile.ESMRY) if plan.column_summary else None
        )
        """The path of the column summary, `None` if the plan writes none."""

        plan.directory.mkdir(parents=True, exist_ok=True)
        # Taken before the files are looked at, so no run can write them between the two
        path = plan.directory / f".{plan.name}.outputs.writer"
        self.lock = FileLock(path=path, remove=True).acquire(wait=0)
        try:
            if not plan.overwrite and not resume:
                self.refuse_existing_files()
            elif plan.overwrite and not resume:
                self.remove_replaced_files()
        except BaseException:
            self.lock.release()
            raise

    @property
    def continues_files(self) -> Boolean:
        """
        Whether the run appends to summary or restart files of an earlier run, which then hold
        the state it starts at. Known once the run has started.
        """
        return (
            any(cut.rows for cut in self.summary_cuts.values())
            or bool(self.separate_cuts)
            or any(keep_until for _, keep_until in self.restart_cuts.values())
        )

    def refuse_existing_files(self) -> None:
        """
        Refuses to write over files that are there.

        :raises FileExistsError: If a file the plan writes is there.
        """
        plan = self.plan
        names = plan.files
        there = [
            path
            for files in self.files
            for path in (
                files.specification,
                files.summary,
                files.restart,
                files.grid,
                files.initial,
            )
            # A link that points nowhere is there too, and what it points at would be made
            if path is not None and os.path.lexists(path)
        ]
        if self.column_path is not None and os.path.lexists(self.column_path):
            there.append(self.column_path)

        there.extend(self.find_separate_files())
        if plan.rft:
            there.extend(
                path
                for format in plan.formats
                if os.path.lexists(
                    path := names.path(OutputFile.RFT, formatted=format is OutputFormat.FORMATTED)
                )
            )

        there.extend(
            path
            for path in (names.path(kind) for kind in self.get_report_files())
            if os.path.lexists(path)
        )
        if there:
            raise FileExistsError(
                f"The files {', '.join(str(path) for path in there)} are there already. Give "
                "another directory or name, or replace them with "
                "`outputs=OutputPlan(..., overwrite=True)` (`--overwrite` of "
                "`examples/case.py`)."
            )

    def find_separate_files(self) -> list[Path]:
        """
        Finds the files of single report steps of the forms the plan writes.

        :returns: Their paths.
        """
        names = self.plan.files
        return [
            path
            for format in self.plan.formats
            for kind in SeparateFile
            for _, path in names.separate_steps(kind, formatted=format is OutputFormat.FORMATTED)
        ]

    def remove_replaced_files(self) -> None:
        """
        Removes the files of an earlier run of this name that this run does not write, which a
        reader would take for its own, and the files of single report steps. Only files named
        exactly as a result file of the case are removed, so an input such as `NAME.DATA` is
        never touched.
        """
        names = self.plan.files
        written = {
            path
            for files in self.files
            for path in (
                files.specification,
                files.summary if self.plan.unified else None,
                files.restart if self.plan.unified else None,
                files.grid,
                files.initial,
            )
            if path is not None
        }
        if self.column_path is not None:
            written.add(self.column_path)

        written.update(names.path(kind) for kind in self.get_report_files())
        stale = [
            path
            for kind in OutputFile
            for formatted in (False, True)
            if not formatted or kind.formatted_extension is not None
            if (path := names.path(kind, formatted=formatted)) not in written
        ]
        stale.extend(
            path
            for formatted in (False, True)
            for kind in SeparateFile
            for _, path in names.separate_steps(kind, formatted=formatted)
        )
        # A run killed inside a whole-file write leaves the file it was writing
        unfinished = re.compile(rf"\.{re.escape(names.name)}\.[A-Z0-9]+\.[0-9a-f]{{8}}\.tmp")
        stale.extend(
            path for path in self.plan.directory.iterdir() if unfinished.fullmatch(path.name)
        )
        for path in stale:
            if not path.is_dir():
                path.unlink(missing_ok=True)

    def get_report_files(self) -> list[OutputFile]:
        """
        Gives the kinds of the text report files the plan writes.

        :returns: Each kind once, in the order the formats name them.
        """
        return list(dict.fromkeys(report.extension for report in self.plan.reports))

    def start(
        self,
        *,
        quantities: typing.Mapping[str, "Summary[CompiledBlackOilModel]"],
        unit_system: UnitSystem,
        dimensions: tuple[Integer, Integer, Integer],
        start_date: datetime.datetime | None,
        phases: Phases,
        active_cells: IntArray[OneDimension] | None = None,
        wells: "CompiledWellSystem | None" = None,
        resume_at: ResumePoint | None = None,
        reservoir: "Reservoir | None" = None,
        connections: "Connections | None" = None,
        time_targets: "TimeTargets | None" = None,
        time_tolerance: Number = 0.0,
        rft_requests: typing.Sequence[RFTRequest] = (),
    ) -> None:
        """
        Works out the layout and opens the files. A file that cannot be opened is tried again at
        the next step. For a run that continues, the files that are there are checked against the
        run and cut back to the checkpoint.

        :param quantities: The vectors to write by their keys.
        :param unit_system: The unit system the values are in.
        :param dimensions: The cells of the grid along `i`, `j` and `k`.
        :param start_date: The date that elapsed time `0` stands for.
        :param active_cells: The natural index of each active cell, ascending. Every cell if
            `None`.
        :param phases: The phases of the model and the components that move between them.
        :param wells: The compiled wells, `None` for a case without.
        :param resume_at: Where the checkpoint is, for a run that continues.
        :param reservoir: The reservoir, for the grid and static properties files.
        :param connections: The connections the solver uses, for the transmissibilities in them.
        :param time_targets: The times the case lands on. A run that continues drops the last group
            of its restart file when it is not at one of them, which is where the run before it
            was stopped.
        :param time_tolerance: How close a time must be to a target to be at it.
        :param rft_requests: What the deck asks for the RFT of wells.
        :raises ValidationError: If the run continues and a file that is there does not hold the
            vectors of the run, or ends before the checkpoint.
        """
        self.unit_system = unit_system
        self.layout = build_layout(
            keys=list(quantities),
            unit_system=unit_system,
            dimensions=dimensions,
            start_date=start_date,
        )
        self.start_date = self.layout.start_date
        self.warn_of_identical_vectors(layout=self.layout)
        self.quantities = [quantities[key] for key in self.layout.keys[2:]]
        self.values = np.empty(len(self.quantities), dtype=np.float64)
        self.reader = RowReader(quantities=self.quantities)
        if active_cells is None:
            active_cells = np.arange(dimensions[0] * dimensions[1] * dimensions[2], dtype=np.int64)

        self.restart_layout = build_restart_layout(
            dimensions=dimensions,
            active_cells=active_cells,
            unit_system=unit_system,
            start_date=self.layout.start_date,
            phases=phases,
            wells=wells,
        )
        if self.resume and resume_at is not None:
            self.check_resumable(
                resume_at=resume_at, time_targets=time_targets, time_tolerance=time_tolerance
            )

        requests = rft_requests if self.plan.rft is True else self.plan.rft or ()
        if requests and wells is not None and len(wells.names):
            self.rft_schedule = RFTSchedule(
                requests=requests,  # type: ignore[arg-type]
                names=[str(name) for name in wells.names],
            )
            if resume_at is not None:
                # What was due up to the checkpoint is in the file of the run before
                self.rft_schedule.skip_to(
                    time=resume_at.time,
                    tolerance=time_tolerance,
                    is_open=get_open_wells(wells),
                )

        if self.resume and resume_at is not None and self.plan.rft is not False:
            # Cut back now, so that no later date is left if none is written again
            file_time = resume_at.time * to_file_factor(
                quantity=FileQuantity.TIME, unit_system=unit_system
            )
            for format in self.plan.formats:
                path = self.plan.files.path(
                    OutputFile.RFT, formatted=format is OutputFormat.FORMATTED
                )
                if path.exists():
                    self.open_rft(
                        format=format,
                        keep_until=find_rft_cut(path=path, time=file_time),
                    )

        self.resume_point = resume_at
        if resume_at is not None:
            self.last_row_time = resume_at.time

        for path in self.stale:
            path.unlink(missing_ok=True)

        self.open_files(step=0, time=0.0)
        if reservoir is not None and connections is not None:
            self.write_static(reservoir=reservoir, connections=connections)

    def warn_of_identical_vectors(self, *, layout: SummaryLayout) -> None:
        """
        Warns if two vectors cannot be told apart in the specification file, as the names of
        two wells share their first 8 characters.

        :param layout: The vectors of the run.
        """
        described = describe_vectors(layout)
        if len(set(described)) == len(described):
            return

        logger.warning(
            "Two vectors have the same keyword, name and number in the specification file, as "
            "it cuts names to %d characters (such as wells of the same first characters), so a "
            "program that reads it cannot tell them apart. The column summary (ESMRY) holds "
            "them whole.",
            SPECIFICATION_NAME_WIDTH,
        )

    def write_static(self, *, reservoir: "Reservoir", connections: "Connections") -> None:
        """
        Writes the grid file and the static properties file, which are whole when the run starts.
        A failure is kept and the run goes on without the file.

        :param reservoir: The reservoir.
        :param connections: The connections the solver uses.
        """
        assert self.restart_layout is not None
        layout = self.restart_layout
        asked = [
            path
            for files in self.files
            for path in (files.grid, files.initial)
            if path is not None
        ]
        if not asked:
            return

        try:
            sorted_connections = sort_connections(
                rows=connections.rows,
                transmissibility=connections.transmissibility,
                row_to_cell=layout.active_cells,
                dimensions=layout.dimensions,
                minimum_pair_transmissibility=MINIMUM_PAIR_TRANSMISSIBILITY
                / to_file_factor(
                    quantity=FileQuantity.TRANSMISSIBILITY, unit_system=layout.unit_system
                ),
            )
        except Exception as error:
            for path in asked:
                self.fail(target=str(path), error=error, step=0, time=0.0)
            return

        for files in self.files:
            formatted = files.format is OutputFormat.FORMATTED
            if files.grid is not None:
                try:
                    write_grid_file(
                        path=files.grid,
                        grid=reservoir.grid,  # type: ignore[arg-type]
                        active_cells=layout.active_cells,
                        first_cells=sorted_connections.first_cells,
                        second_cells=sorted_connections.second_cells,
                        formatted=formatted,
                    )
                except Exception as error:
                    self.fail(target=str(files.grid), error=error, step=0, time=0.0)

            if files.initial is not None:
                try:
                    write_initial_file(
                        path=files.initial,
                        reservoir=reservoir,
                        layout=layout,
                        pore_volumes=reservoir.pore_volumes,
                        connections=sorted_connections,
                        formatted=formatted,
                    )
                except Exception as error:
                    self.fail(target=str(files.initial), error=error, step=0, time=0.0)

    def check_resumable(
        self,
        *,
        resume_at: ResumePoint,
        time_targets: "TimeTargets | None",
        time_tolerance: Number,
    ) -> None:
        """
        Checks the files that are there against the run that continues, and finds where each is
        cut back to. A file that is not there is started new.

        :param resume_at: Where the checkpoint is.
        :param time_targets: The times the case lands on, `None` to keep every group.
        :param time_tolerance: How close a time must be to a target to be at it.
        :raises ValidationError: If a summary file does not hold the vectors or the start date of
            the run or has no step at the checkpoint's time, or a restart file is of another grid,
            unit system or phases.
        """
        assert self.layout is not None and self.unit_system is not None
        file_time = resume_at.time * to_file_factor(
            quantity=FileQuantity.TIME, unit_system=self.unit_system
        )
        for files in self.files:
            formatted = files.format is OutputFormat.FORMATTED
            separate = None
            if not self.plan.unified:
                separate = find_separate_summary_cut(
                    files=self.plan.files, formatted=formatted, time=file_time
                )

            if files.specification.exists() and (
                files.summary.exists() if self.plan.unified else separate is not None
            ):
                with RecordFile(files.specification) as specification:
                    existing, _ = read_layout(specification)

                if existing.start_date != self.layout.start_date or describe_vectors(
                    existing, formatted=formatted
                ) != describe_vectors(self.layout, formatted=formatted):
                    raise ValidationError(
                        f"The files {str(files.specification)!r} and {str(files.summary)!r} "
                        "hold other vectors or another start date than this run, so a run cannot "
                        "continue "
                        "them. Give another name or directory, or `overwrite=True` to replace "
                        "them, and run from the start."
                    )

                cut = (
                    find_summary_cut(path=files.summary, time=file_time)
                    if separate is None
                    else separate.cut
                )
                if resume_at.time > 0 and (
                    cut.last_time is None
                    or not np.isclose(cut.last_time, np.float32(file_time), rtol=1e-6)
                ):
                    raise ValidationError(
                        f"The summary file {str(files.summary)!r} ends at "
                        f"{'no step' if cut.last_time is None else cut.last_time} and has no "
                        f"step at the checkpoint's time {file_time:g}, so a run cannot continue "
                        "it."
                    )

                if separate is None:
                    self.summary_cuts[files.summary] = cut
                else:
                    self.separate_cuts[files.format] = separate
                    self.stale.extend(separate.later)

            if files.restart is not None and not self.plan.unified:
                self.check_resumable_steps(
                    formatted=formatted,
                    file_time=file_time,
                    time_targets=time_targets,
                    time_tolerance=time_tolerance,
                )
            elif files.restart is not None and files.restart.exists():
                with RestartFile(files.restart) as restart:
                    self.check_same_model(restart=restart, path=files.restart)
                    kept, last, keep_until = restart.cut_after(time=file_time)
                    if kept and self.is_end_of_stopped_run(
                        file_time=restart.times[kept - 1],
                        time_targets=time_targets,
                        time_tolerance=time_tolerance,
                    ):
                        # The last group is the end of the run that was stopped, not a report
                        # step, so the report steps after it are numbered as in a whole run
                        kept -= 1
                        last, keep_until = restart.cut_at(kept=kept)

                    if kept:
                        date = self.date_of_file_time(time=restart.times[kept - 1])
                        self.last_period = (date.year, date.month)

                self.restart_cuts[files.restart] = (last, keep_until)

    def check_same_model(self, *, restart: RestartFile, path: Path) -> None:
        """
        Checks that a restart file that is to be continued is of the model of the run.

        :param restart: The file.
        :param path: Its path, for the message.
        :raises ValidationError: If it is of another grid, number of active cells, unit system or
            set of phases.
        """
        layout = self.restart_layout
        assert layout is not None
        if not len(restart):
            return

        header = restart.read("INTEHEAD", group=0)
        there = (
            *(int(header[item]) for item in (HeaderItem.NX, HeaderItem.NY, HeaderItem.NZ)),
            int(header[HeaderItem.ACTIVE_CELLS]),
            int(header[HeaderItem.UNIT_SYSTEM]),
            int(header[HeaderItem.PHASES]),
        )
        expected = (
            *layout.dimensions,
            layout.active_cells.shape[0],
            unit_code(layout.unit_system),
            get_phase_code(layout.phases),
        )
        if there != expected:
            raise ValidationError(
                f"The restart file {str(path)!r} is of another grid, unit system or phases than "
                "this run, so a run cannot continue it. Give another name or directory, or "
                "`overwrite=True` to replace it."
            )

    def is_end_of_stopped_run(
        self,
        *,
        file_time: Number,
        time_targets: "TimeTargets | None",
        time_tolerance: Number,
    ) -> Boolean:
        """
        Says whether the last restart group kept is the end of the run that was stopped and not a
        report step, so that the report steps after it are numbered as in a whole run.

        :param file_time: The time of the group, in the unit of the file.
        :param time_targets: The times the case lands on, `None` to keep every group.
        :param time_tolerance: How close a time must be to a target to be at it.
        :returns: Whether the group is to be dropped.
        """
        assert self.unit_system is not None
        if time_targets is None or self.plan.restart_is_every_step or not file_time > 0:
            return False
        time = file_time / to_file_factor(quantity=FileQuantity.TIME, unit_system=self.unit_system)
        return time_targets.snap(time, tolerance=time_tolerance) is None

    def check_resumable_steps(
        self,
        *,
        formatted: Boolean,
        file_time: Number,
        time_targets: "TimeTargets | None",
        time_tolerance: Number,
    ) -> None:
        """
        Finds which restart files of single report steps a continued run keeps.

        :param formatted: Whether they are text.
        :param file_time: The time of the checkpoint, in the unit of the file.
        :param time_targets: The times the case lands on, `None` to keep every group.
        :param time_tolerance: How close a time must be to a target to be at it.
        """
        kept, later = find_separate_restart_cut(
            files=self.plan.files, formatted=formatted, time=file_time
        )
        if kept and self.is_end_of_stopped_run(
            file_time=kept[-1][2], time_targets=time_targets, time_tolerance=time_tolerance
        ):
            later.append(kept.pop()[1])

        self.stale.extend(later)
        if kept:
            sequence, _, last_time = kept[-1]
            self.last_sequence = max(self.last_sequence, sequence)
            date = self.date_of_file_time(time=last_time)
            self.last_period = (date.year, date.month)

    def open_files(self, *, step: Integer, time: Number) -> None:
        """
        Opens the files that are not open: the specification, the summary file and the restart
        file.

        :param step: The step to name in a failure.
        :param time: The time to name in a failure.
        """
        assert self.layout is not None and self.unit_system is not None
        for files in self.files:
            formatted = files.format is OutputFormat.FORMATTED
            if files.writer is None:
                try:
                    self.open_summary(files=files, formatted=formatted)
                except Exception as error:
                    self.fail(target=str(files.summary), error=error, step=step, time=time)

            if files.restart is not None and files.restart_writer is None:
                try:
                    self.open_restart(files=files, formatted=formatted)
                except Exception as error:
                    self.fail(target=str(files.restart), error=error, step=step, time=time)

    def open_summary(self, *, files: FormatFiles, formatted: Boolean) -> None:
        """
        Opens the summary file of one form, new or continued, and writes its specification.

        :param files: The files of the form.
        :param formatted: Whether they are text.
        """
        assert self.layout is not None and self.unit_system is not None
        cut = self.summary_cuts.get(files.summary)
        write_records(
            path=files.specification,
            records=layout_records(self.layout, formatted=formatted),
            formatted=formatted,
        )
        if not self.plan.unified:
            separate = self.separate_cuts.get(files.format)
            files.writer = SeparateSummaryWriter(
                files=self.plan.files,
                layout=self.layout,
                model_unit_system=self.unit_system,
                formatted=formatted,
                cut=None if separate is None else separate.cut,
                sync_interval=self.plan.flush_interval,
            )
            resume_at = self.resume_point
            if separate is None and resume_at is not None and resume_at.summary is not None:
                self.write_recorded(writer=files.writer, report=resume_at.summary)
            return

        if cut is not None:
            files.writer = SummaryWriter(
                layout=self.layout,
                model_unit_system=self.unit_system,
                path=files.summary,
                formatted=formatted,
                append=True,
                keep_until=cut.keep_until,
                first_step=cut.rows,
                first_report=cut.last_report,
                sync_interval=self.plan.flush_interval,
            )
            return

        files.writer = SummaryWriter(
            layout=self.layout,
            model_unit_system=self.unit_system,
            path=files.summary,
            formatted=formatted,
            overwrite=self.plan.overwrite or self.resume,
            sync_interval=self.plan.flush_interval,
        )
        resume_at = self.resume_point
        if resume_at is not None and resume_at.summary is not None:
            self.write_recorded(writer=files.writer, report=resume_at.summary)

    def write_recorded(
        self, *, writer: SummaryWriter | SeparateSummaryWriter, report: SummaryReport
    ) -> None:
        """
        Writes the steps a checkpoint's report holds, for a summary file the run starts new.

        :param writer: The writer of the file.
        :param report: What the checkpoint recorded.
        """
        assert self.layout is not None
        present = [key for key in self.layout.keys[2:] if key in report.key_ids]
        if not present:
            return

        table = collect_columns(report=report, keys=present)
        values = np.full((table.times.shape[0], len(self.layout.keys) - 2), np.nan)
        places = {key: place for place, key in enumerate(self.layout.keys[2:])}
        values[:, [places[key] for key in present]] = table.values

        for row in range(table.times.shape[0]):
            # Which report step each belonged to is not recorded, so files for each report step
            # hold them all in the first
            writer.add_step(
                time=table.times[row],
                values=values[row],
                report=None if self.plan.unified else 1,  # type: ignore[arg-type]
                commit=False,
            )
        writer.commit()

    def open_restart(self, *, files: FormatFiles, formatted: Boolean) -> None:
        """
        Opens the restart file of one form, new or continued.

        :param files: The files of the form.
        :param formatted: Whether they are text.
        """
        assert self.restart_layout is not None and files.restart is not None
        if not self.plan.unified:
            files.restart_writer = SeparateRestartWriter(
                files=self.plan.files,
                layout=self.restart_layout,
                formatted=formatted,
                sync_interval=self.plan.flush_interval,
            )
            return

        cut = self.restart_cuts.get(files.restart)
        if cut is not None:
            last, keep_until = cut
            files.restart_writer = RestartWriter(
                layout=self.restart_layout,
                path=files.restart,
                formatted=formatted,
                append=True,
                keep_until=keep_until,
                sync_interval=self.plan.flush_interval,
            )
            self.last_sequence = max(self.last_sequence, last)
            return

        files.restart_writer = RestartWriter(
            layout=self.restart_layout,
            path=files.restart,
            formatted=formatted,
            overwrite=self.plan.overwrite or self.resume,
            sync_interval=self.plan.flush_interval,
        )

    def date_at(self, *, time: Number) -> datetime.datetime:
        """
        Gives the date of an elapsed time.

        :param time: The elapsed time, in the unit of the model.
        :returns: The date.
        """
        assert self.unit_system is not None
        return self.date_of_file_time(
            time=time * to_file_factor(quantity=FileQuantity.TIME, unit_system=self.unit_system)
        )

    def date_of_file_time(self, *, time: Number) -> datetime.datetime:
        """
        Gives the date of an elapsed time as a file counts it.

        :param time: The elapsed time, in the unit of the file.
        :returns: The date.
        """
        assert self.unit_system is not None
        seconds = get_units(FileQuantity.TIME).file_si[file_unit_system(self.unit_system)]
        return date_after(start=self.start_date, seconds=float(time) * float(seconds))

    def get_extra(self, *, extra: typing.Mapping[str, object]) -> typing.Mapping[str, object]:
        """
        Adds to the extras of a run's context the values its vectors share within one row, so that
        the context of a row needs no copy of its own. The result is made once for the same `extra`.

        :param extra: The extras of the run's context, which are not changed.
        :returns: The extras to build the context of each row with.
        """
        if self.extra_source is not extra:
            self.extra = {**extra, SHARED_VALUES_KEY: self.shared}
            self.extra_source = extra
        return self.extra

    def step(
        self,
        *,
        model: "CompiledBlackOilModel",
        context: ScheduleContext,
        step: Integer,
        is_report: Boolean,
        report_steps: Integer,
        final: Boolean = False,
    ) -> None:
        """
        Reads the vectors and appends their values as one row of each summary file. The row has
        the rates of the step that ended at `context.time` and the totals up to and including it.
        The row belongs to the report step it ends, if it is at a time the case lands on, and
        otherwise to the next one. The start belongs to the first.

        :param model: The model the vectors are read from.
        :param context: The context of the end of the step, which carries the run's workspace. Its
            extras should be those `get_extra` returns, so that the vectors share what they
            compute. They read the same values without, only more slowly.
        :param step: The number of accepted steps, 0 for the start.
        :param is_report: Whether the step ended at a time the case lands on.
        :param report_steps: How many such times are reached, this one included.
        :param final: Whether the run ends at this step. With `OutputPlan.report_steps_only`, a
            row of a step that is not a report step is left out unless it is the start or the end
            of the run. One that was not known to be the end is written when the run finishes.
        """
        if self.closed or self.layout is None:
            return

        time = context.time
        self.previous_row_time = self.last_row_time
        self.last_row_time = time
        self.last_row_step = step
        self.last_row_is_report = is_report
        report = report_steps if is_report and report_steps > 0 else report_steps + 1
        self.shared.clear()

        def note_unreadable(quantity: "Summary[CompiledBlackOilModel]", error: Exception) -> None:
            # Before the first step the wells have no rates yet, so a vector that reads them
            # cannot be read, and a file holds 0 for it as for a vector that is not defined
            if step > 0:
                self.fail(target=quantity.key, error=error, step=step, time=time)

        self.reader.read(model=model, context=context, out=self.values, on_error=note_unreadable)

        if step == 0:
            self.fill_initial_well_pressures(model=model, context=context)

        self.shared.clear()
        if self.plan.report_steps_only and step > 0 and not is_report and not final:
            # The vectors have been read, so those that keep a running value are up to date. The
            # row is kept in case the run ends here
            self.held_row = (time, step, report)
            return

        self.held_row = None
        self.write_row(time=time, step=step, report=report)

    def write_row(self, *, time: Number, step: Integer, report: Integer) -> None:
        """
        Appends the values the vectors were last read at as a row of each summary file.

        :param time: The elapsed time of the row.
        :param step: The number of accepted steps, to name in a failure.
        :param report: The number of the report step the row belongs to.
        """
        if any(files.writer is None for files in self.files):
            self.open_files(step=step, time=time)

        for files in self.files:
            if files.writer is None:
                continue
            try:
                files.writer.add_step(time=time, values=self.values, report=report)
            except Exception as error:
                self.fail(target=str(files.summary), error=error, step=step, time=time)

    def count_reports(self, *, targets: "TimeTargets", time: Number, tolerance: Number) -> Integer:
        """
        Counts the times the case lands on up to a time, as `count_report_steps` does, but from
        a list that is kept and made longer only when the run passes its end, so that a run of
        many steps does not list them again at every step.

        :param targets: The times the case lands on.
        :param time: The elapsed time.
        :param tolerance: How close a target must be to count as reached.
        :returns: The number of the report step the run is at.
        """
        reached = time + tolerance
        if targets is not self.report_times_of or reached > self.report_times_until:
            until = max(2.0 * reached, reached + 1.0)
            self.report_times = merge_report_times(
                targets=targets, until=until, tolerance=tolerance
            )
            self.report_times_until = until
            self.report_times_of = targets
        return int(np.searchsorted(self.report_times, reached, side="right"))

    def is_restart_due(
        self,
        *,
        time: Number,
        is_report: Boolean,
        report_steps: Integer,
    ) -> Boolean:
        """
        Says whether the restart file gets a group at an accepted step. The start and the end of
        the run are decided by the caller. The cadence in force when the step began decides, as a
        change of the deck takes effect from the step after it.

        :param time: The elapsed time of the step, in the unit of the model.
        :param is_report: Whether the step landed on a time the case lands on.
        :param report_steps: How many such times are reached, this one included.
        :returns: Whether a group is wanted.
        """
        cadence = self.plan.get_restart_cadence(time=self.previous_row_time)
        if cadence is None or self.closed or self.restart_layout is None:
            return False

        if cadence.mode is RestartMode.EVERY_STEP:
            return True
        if not is_report:
            return False

        if cadence.mode is RestartMode.REPORT_STEPS:
            return report_steps % cadence.frequency == 0

        date = self.date_at(time=time)
        last = self.last_period
        if last is None:
            return True

        # The first report step of a year or month, and of every `frequency`th of them
        mode = cadence.mode
        passed = get_period_index(date=date, mode=mode) - get_period_index(
            date=datetime.datetime(last[0], last[1], 1), mode=mode
        )
        return passed >= cadence.frequency

    def open_rft(self, *, format: OutputFormat, keep_until: Integer | None = None) -> RFTWriter:
        """
        Opens the RFT file of a form.

        :param format: The form.
        :param keep_until: For a file that is continued, where it is cut back to.
        :returns: The writer, which is kept in `rft_writers`.
        :raises OSError: If the file cannot be opened.
        """
        assert self.layout is not None and self.unit_system is not None
        writer = self.rft_writers[format] = RFTWriter(
            path=self.plan.files.path(OutputFile.RFT, formatted=format is OutputFormat.FORMATTED),
            dimensions=self.layout.dimensions,
            unit_system=self.unit_system,
            formatted=format is OutputFormat.FORMATTED,
            append=keep_until is not None,
            keep_until=keep_until,
            overwrite=self.plan.overwrite,
            sync_interval=self.plan.flush_interval,
        )
        return writer

    def find_rft_wells(
        self, *, wells: "CompiledWellSystem", time: Number, tolerance: Number
    ) -> list[int]:
        """
        Gives the wells whose RFT is due at a report step. It is asked once for each.

        :param wells: The compiled wells.
        :param time: The elapsed time, in the unit of the model.
        :param tolerance: How close a time must be to count as reached.
        :returns: The rows of the wells, empty for none.
        """
        if self.closed or self.rft_schedule is None:
            return []

        return self.rft_schedule.get_due(
            time=time, tolerance=tolerance, is_open=get_open_wells(wells)
        )

    def write_rft(
        self,
        *,
        reservoir: "ReservoirState",
        wells: "CompiledWellSystem",
        rows: typing.Sequence[int],
        depths: NumberArray[OneDimension],
        time: Number,
        step: Integer,
    ) -> None:
        """
        Appends the RFT of some wells to the RFT file of each form, with the state at a report
        step.

        :param reservoir: The state of every cell.
        :param wells: The compiled wells.
        :param rows: The rows of the wells, as `find_rft_wells` gives them.
        :param depths: The depth of the centre of every cell.
        :param time: The elapsed time, in the unit of the model.
        :param step: The accepted steps so far.
        """
        assert self.layout is not None and self.unit_system is not None
        file_time = time * to_file_factor(quantity=FileQuantity.TIME, unit_system=self.unit_system)
        for format in self.plan.formats:
            formatted = format is OutputFormat.FORMATTED
            path = self.plan.files.path(OutputFile.RFT, formatted=formatted)
            try:
                writer = self.rft_writers.get(format) or self.open_rft(format=format)
                writer.add_date(
                    time=time,
                    date=self.date_of_file_time(time=file_time),
                    rows=rows,
                    wells=wells,
                    pressure=reservoir.pressure,
                    water_saturation=reservoir.water_saturation,
                    gas_saturation=reservoir.gas_saturation,
                    depths=depths,
                )
            except Exception as error:
                self.fail(target=str(path), error=error, step=step, time=time)

    def write_restart(
        self,
        *,
        reservoir: "ReservoirState",
        wells: "CompiledWellSystem | None",
        well_workspace: "WellsWorkspace | None",
        time: Number,
        step: Integer,
        report_steps: Integer,
        connection_rates: NumberArray[TwoDimensions] | None = None,
        details: RestartDetails | None = None,
    ) -> None:
        """
        Appends a group to the restart files, with the state at an accepted step.

        :param reservoir: The state of every cell.
        :param wells: The compiled wells, `None` for the start, when the wells have not flowed.
        :param well_workspace: The rates and totals of the wells.
        :param time: The elapsed time of the step, in the unit of the model.
        :param step: The accepted steps so far, 0 for the start.
        :param report_steps: The times the case lands on that are reached, this one included.
        :param connection_rates: The surface oil, water and gas rates of each compiled
            connection.
        """
        if self.closed or self.restart_layout is None:
            return

        if any(files.restart is not None and files.restart_writer is None for files in self.files):
            self.open_files(step=step, time=time)

        sequence = 0 if step == 0 else max(report_steps, self.last_sequence + 1)
        wrote = False
        for files in self.files:
            if files.restart_writer is None:
                continue

            try:
                files.restart_writer.add_group(
                    sequence=sequence,
                    time=time,
                    time_steps=step,
                    reservoir=reservoir,
                    wells=wells,
                    well_workspace=well_workspace,
                    connection_rates=connection_rates,
                    details=details,
                )
                wrote = True
            except Exception as error:
                self.fail(target=str(files.restart), error=error, step=step, time=time)

        if wrote:
            self.last_restart_step = step
            self.last_sequence = sequence
            date = self.date_at(time=time)
            self.last_period = (date.year, date.month)

    def fill_initial_well_pressures(
        self, *, model: "CompiledBlackOilModel", context: ScheduleContext
    ) -> None:
        """
        Gives the bottom-hole pressure vectors of the first row the value a well holds before
        it flows: the pressure of the cell of its first open connection at the initial state.
        The rates of that row stay `0`, as nothing has flowed yet. A well that is not in effect
        or has no open connection keeps `0`.

        :param model: The model the vectors are read from.
        :param context: The context of the start, which carries the run's workspace.
        """
        wells = model.wells
        if wells is None:
            return

        workspace = get_workspace(context=context)
        pressures = workspace.reservoir.pressure
        perforations = wells.perforations
        for position, quantity in enumerate(self.quantities):
            if not isinstance(quantity, WellBottomHolePressure) or not np.isnan(
                self.values[position]
            ):
                continue

            well_row = wells.well_row(name=quantity.well_name)
            if wells.schedule_statuses[well_row] != 1:
                continue

            for row in perforations.connection_rows(well_row=well_row):
                if (
                    perforations.completion_statuses[row] == 1
                    and perforations.row_statuses[row] == 1
                ):
                    self.values[position] = pressures[perforations.get_cell_index(row=row)]
                    break

    def fail(self, *, target: str, error: BaseException, step: Integer, time: Number) -> None:
        """
        Keeps a failure, and logs it the first time it happens.

        :param target: What was being written.
        :param error: What went wrong.
        :param step: The step it happened at.
        :param time: The time of that step.
        """
        # A message may state a number of the step, which makes it new at every step
        message = str(error)[:MAXIMUM_FAILURE_CHARACTERS]
        key = (target, type(error).__name__, message)
        known = self.failures.get(key)
        if known is None and len(self.failures) >= MAXIMUM_FAILURES:
            key = OTHER_FAILURES
            known = self.failures.get(key)
            if known is None:
                target, message = key[0], key[2]

        if known is not None:
            known.count += 1
            known.last_step = step
            return

        failure = OutputError(
            step=step,
            time=time,
            target=target,
            kind=type(error).__name__,
            message=message,
            last_step=step,
        )
        self.failures[key] = failure
        self.errors.append(failure)
        logger.warning(
            "Could not write %s at step %d: %s: %s. The run goes on. That step is left out of the "
            "file; the next one is written.",
            target,
            step,
            failure.kind,
            message,
        )

    def finish(self, *, step: Integer, time: Number) -> None:
        """
        Forces the files to disk and closes them, and writes the column summary if the plan asks
        for it. The claim on the files is held until `release`. It is safe to call twice and never
        raises.

        :param step: The step to name in a failure.
        :param time: The time to name in a failure.
        """
        if self.closed:
            return

        held, self.held_row = self.held_row, None
        if held is not None:
            self.write_row(time=held[0], step=held[1], report=held[2])

        self.closed = True
        for format, rft_writer in self.rft_writers.items():
            try:
                rft_writer.close()
            except Exception as error:
                path = self.plan.files.path(
                    OutputFile.RFT, formatted=format is OutputFormat.FORMATTED
                )
                self.fail(target=str(path), error=error, step=step, time=time)
        self.rft_writers = {}

        for files in self.files:
            writer, files.writer = files.writer, None
            if writer is not None:
                try:
                    writer.close()
                except Exception as error:
                    self.fail(target=str(files.summary), error=error, step=step, time=time)

            restart_writer, files.restart_writer = files.restart_writer, None
            if restart_writer is not None:
                try:
                    restart_writer.close()
                except Exception as error:
                    self.fail(target=str(files.restart), error=error, step=step, time=time)

        if self.column_path is not None:
            try:
                self.write_columns()
            except Exception as error:
                self.fail(target=str(self.column_path), error=error, step=step, time=time)

    def release(self) -> None:
        """
        Lets go of the claim on the files, which `finish` leaves held so that the reports can
        write the end of the run before another run can take the files. Safe to call twice.
        """
        lock, self.lock = self.lock, None
        if lock is not None:
            lock.release()

    def write_columns(self) -> None:
        """
        Writes the column summary from the steps the summary file holds, which is the whole run
        also when the run was continued.
        """
        assert self.column_path is not None and self.unit_system is not None
        # A specification file stands for the summary files of the report steps
        source = next(
            (
                files.summary if self.plan.unified else files.specification
                for files in self.files
                if (files.summary if self.plan.unified else files.specification).exists()
            ),
            None,
        )
        if source is None or self.layout is None:
            return

        with SummaryFile(source) as file:

            def read_columns(start: Integer, stop: Integer) -> NumberArray[TwoDimensions]:
                # By place in the record, as the keys of two wells that share their first 8
                # characters are one in the file. The values are in the units of the files
                return file.read_records(
                    columns=as_whole_vector(np.arange(start + 2, stop + 2, dtype=np.int64))
                )

            write_column_records(
                layout=self.layout,
                times=as_number_vector(
                    file.read_records(columns=as_whole_vector(np.zeros(1, dtype=np.int64)))[:, 0]
                ),
                read_columns=read_columns,
                path=self.column_path,
                reports=file.read_report_numbers(last_ends_report=self.last_row_is_report),
            )
