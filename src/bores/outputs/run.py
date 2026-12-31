"""
The summary files of a run as it goes: which files, where, and the object that writes a row to
them at every accepted step.

`OutputPlan` says what a run writes. `RunOutputs` is what a run opens from it: it works out the
vectors the case's schedule records, writes the specification file, appends one row for each
accepted step to the summary file, and closes the files when the run ends, for any reason. A
failed write does not stop the run. It is kept as an `OutputError`, logged once, and the write is
tried again at the next step.
"""

import datetime
import enum
import logging
import typing
from pathlib import Path

import attrs
import numpy as np

from bores.errors import ValidationError
from bores.filesystem.safety import check_name
from bores.outputs.evaluation import RowReader
from bores.outputs.naming import CaseFiles, OutputFile
from bores.outputs.records import write_records
from bores.outputs.summary import (
    SummaryLayout,
    SummaryWriter,
    build_layout,
    layout_records,
)
from bores.schedule.base import ScheduleContext, ScheduleItem
from bores.schedule.summary import SHARED_VALUES_KEY, RecordSummary, Summary, get_workspace
from bores.types import Boolean, FloatArray, Integer, Number, OneDimension, UnitSystem
from bores.wells.summary import WellBottomHolePressure

__all__ = [
    "DEFAULT_CASE_NAME",
    "DEFAULT_FLUSH_INTERVAL",
    "OutputError",
    "OutputFormat",
    "OutputPlan",
    "RunOutputs",
    "collect_summary_quantities",
]

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel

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


@attrs.frozen(kw_only=True, slots=True)
class OutputPlan:
    """Which files a run writes, where, and how often they are forced to disk."""

    directory: Path = attrs.field(converter=Path)
    """The directory of the files. It is made if it is not there."""

    name: str = DEFAULT_CASE_NAME
    """The base name of the files, which is the name of each before its extension."""

    formats: tuple[OutputFormat, ...] = attrs.field(
        default=(OutputFormat.BINARY,), converter=tuple
    )
    """The forms to write the files in. Each is a file of its own, so both can be asked for."""

    overwrite: Boolean = False
    """Whether to replace files that are there. Without it a run whose files exist is refused
    before its first step."""

    flush_interval: Number = DEFAULT_FLUSH_INTERVAL
    """Seconds between the times the summary file is forced to disk. Each step is written to the
    system as it is accepted, so a killed run loses nothing of it, but a power cut loses at most
    this much of the run."""

    def __attrs_post_init__(self) -> None:
        check_name(self.name, what="case name")
        if not self.formats:
            raise ValidationError("An output plan needs at least one format to write.")
        if len(set(self.formats)) != len(self.formats):
            raise ValidationError(f"The formats {self.formats} repeat one.")
        if not self.flush_interval >= 0:
            raise ValidationError(
                f"`flush_interval` is seconds and cannot be negative, not {self.flush_interval}."
            )

    @property
    def files(self) -> CaseFiles:
        """The names of the files of the run."""
        return CaseFiles(directory=self.directory, name=self.name)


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

    writer: SummaryWriter | None = None
    """The writer of the summary file, `None` until it is open and after it failed to open."""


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
                found.setdefault(quantity.key, quantity)
    return found


class RunOutputs:
    """
    The files one run writes. Make it before the run, `start` it when the case is built, call
    `step` after each accepted step, and `finish` it when the run ends. Nothing here raises after
    the files are opened: a failure is kept in `errors`.
    """

    def __init__(self, *, plan: OutputPlan) -> None:
        """
        Checks that the files can be written, and makes their directory.

        :param plan: Which files to write.
        :raises FileExistsError: If a file is there and the plan does not allow replacing it.
        :raises OSError: If the directory cannot be made.
        """
        self.plan = plan
        """What to write."""

        self.errors: list[OutputError] = []
        """The failures, one for each kind, with how many times each happened."""

        self.failures: dict[tuple[str, str, str], OutputError] = {}
        """The failures by what was written, the kind of error and its message."""

        self.files: list[FormatFiles] = []
        """The files of each form."""

        self.layout: SummaryLayout | None = None
        """The vectors of the summary file, once the run has started."""

        self.quantities: list[Summary[CompiledBlackOilModel]] = []
        """The vectors to read at each step, in the order of the file."""

        self.reader = RowReader(quantities=())
        """What reads the vectors into a row."""

        self.values: FloatArray[OneDimension] = np.empty(0, dtype=np.float64)
        """The values of the vectors at the step in progress, reused for every step."""

        self.shared: dict[typing.Hashable, typing.Any] = {}
        """What the vectors read in one step share, as they do when the schedule records them."""

        self.extra: dict[str, object] = {}
        """The context extras of a step with the shared values, made by `get_extra`."""

        self.extra_source: typing.Mapping[str, object] | None = None
        """The extras `extra` was made from."""

        self.unit_system: UnitSystem | None = None
        """The unit system the values are in."""

        self.closed = False
        """Whether the run has ended and the files are closed."""

        names = plan.files
        for form in plan.formats:
            formatted = form is OutputFormat.FORMATTED
            self.files.append(
                FormatFiles(
                    format=form,
                    specification=names.path(OutputFile.SMSPEC, formatted=formatted),
                    summary=names.path(OutputFile.UNSMRY, formatted=formatted),
                )
            )
        if not plan.overwrite:
            there = [
                path
                for files in self.files
                for path in (files.specification, files.summary)
                if path.exists()
            ]
            if there:
                raise FileExistsError(
                    f"The files {', '.join(str(path) for path in there)} are there already. Give "
                    "`overwrite=True` to replace them, or another directory or name."
                )
        plan.directory.mkdir(parents=True, exist_ok=True)

    def start(
        self,
        *,
        quantities: typing.Mapping[str, "Summary[CompiledBlackOilModel]"],
        unit_system: UnitSystem,
        dimensions: tuple[Integer, Integer, Integer],
        start_date: datetime.datetime | None,
    ) -> None:
        """
        Works out the layout and opens the files. A file that cannot be opened is tried again at
        the next step.

        :param quantities: The vectors to write by their keys.
        :param unit_system: The unit system the values are in.
        :param dimensions: The cells of the grid along `i`, `j` and `k`.
        :param start_date: The date that elapsed time `0` stands for.
        """
        self.unit_system = unit_system
        self.layout = build_layout(
            keys=list(quantities),
            unit_system=unit_system,
            dimensions=dimensions,
            start_date=start_date,
        )
        self.quantities = [quantities[key] for key in self.layout.keys[2:]]
        self.values = np.empty(len(self.quantities), dtype=np.float64)
        self.reader = RowReader(quantities=self.quantities)
        self.open_files(step=0, time=0.0)

    def open_files(self, *, step: Integer, time: Number) -> None:
        """
        Opens the files that are not open: the specification and the summary file.

        :param step: The step to name in a failure.
        :param time: The time to name in a failure.
        """
        assert self.layout is not None and self.unit_system is not None
        for files in self.files:
            if files.writer is not None:
                continue

            formatted = files.format is OutputFormat.FORMATTED
            try:
                write_records(
                    path=files.specification,
                    records=layout_records(self.layout),
                    formatted=formatted,
                )
                files.writer = SummaryWriter(
                    layout=self.layout,
                    model_unit_system=self.unit_system,
                    path=files.summary,
                    formatted=formatted,
                    overwrite=self.plan.overwrite,
                    sync_interval=self.plan.flush_interval,
                )
            except Exception as error:
                self.fail(target=str(files.summary), error=error, step=step, time=time)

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
    ) -> None:
        """
        Reads the vectors and appends their values as one row of each summary file. The row has
        the rates of the step that ended at `context.time` and the totals up to and including it.

        :param model: The model the vectors are read from.
        :param context: The context of the end of the step, which carries the run's workspace. Its
            extras should be those `get_extra` returns, so that the vectors share what they
            compute. They read the same values without, only more slowly.
        :param step: The number of accepted steps, 0 for the start.
        """
        if self.closed or self.layout is None:
            return

        time = context.time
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
        if any(files.writer is None for files in self.files):
            self.open_files(step=step, time=time)

        for files in self.files:
            if files.writer is None:
                continue
            try:
                files.writer.add_step(time=time, values=self.values)
            except Exception as error:
                self.fail(target=str(files.summary), error=error, step=step, time=time)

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

            well_row = typing.cast(Integer, wells.well_row(name=quantity.well_name))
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
        message = str(error)
        known = self.failures.get((target, type(error).__name__, message))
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
        self.failures[target, failure.kind, message] = failure
        self.errors.append(failure)
        logger.warning(
            "Could not write %s at step %d: %s: %s. The run goes on and the write is tried again "
            "at the next step.",
            target,
            step,
            failure.kind,
            message,
        )

    def finish(self, *, step: Integer, time: Number) -> None:
        """
        Forces the files to disk and closes them. It is safe to call twice and never raises.

        :param step: The step to name in a failure.
        :param time: The time to name in a failure.
        """
        if self.closed:
            return

        self.closed = True
        for files in self.files:
            writer, files.writer = files.writer, None
            if writer is None:
                continue
            try:
                writer.close()
            except Exception as error:
                self.fail(target=str(files.summary), error=error, step=step, time=time)
