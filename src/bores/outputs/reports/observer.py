"""The observer that writes the text reports of a run, and attaches to its log for the messages."""

from __future__ import annotations

import copy
import datetime
import glob
import time as clock
import typing

from bores.logs.attach import SinkAttachment
from bores.logs.events import LogEvent
from bores.logs.utils import escape_control_characters
from bores.outputs.naming import OutputFile
from bores.outputs.reports.formats import ReportFormat
from bores.outputs.reports.header import format_footer, format_header, format_resumed_header
from bores.outputs.reports.periods import REGION_VECTORS, ReportStepTable
from bores.outputs.reports.sinks import CappedFileSink
from bores.outputs.summary import factors_for
from bores.types import Integer, Number

if typing.TYPE_CHECKING:
    from bores.outputs.run import RunOutputs
    from bores.simulation.case.results import RunSummary
    from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport

__all__ = ["LogDispatcher", "ReportObserver"]


class LogDispatcher:
    """A log sink that hands each record of the run to the formats that listen to its level."""

    def __init__(self, observer: ReportObserver) -> None:
        self.observer = observer
        """The observer whose formats are given the records."""

    def write(self, event: LogEvent) -> None:
        self.observer.give_event(event=event)

    def flush(self) -> None:
        return

    def close(self) -> None:
        return


class ReportObserver:
    """
    Writes the text reports of a plan. A run gives it to its observers when its plan asks for
    reports. A write that fails is kept as an output error of the run, and does not stop it.
    """

    def __init__(
        self,
        *,
        outputs: RunOutputs,
        rotated_files: typing.Iterable[OutputFile] | None = None,
        log_maximum_bytes: Integer | None = None,
        table_maximum_bytes: Integer | None = None,
        flush_every: Integer | None = None,
    ) -> None:
        """
        :param outputs: The files of the run, which holds the plan and takes the failures.
        :param rotated_files: The reports that keep the newest lines at their limit, which is
            `log_maximum_bytes`. The others stop at theirs. `None` is the plan's
            `rotated_reports`.
        :param log_maximum_bytes: The size of a rotated report. `None` is the plan's.
        :param table_maximum_bytes: The size of the other reports. `None` is the plan's.
        :param flush_every: Steps between the times the files are flushed to the system. `None`
            is the plan's `report_flush_every`.
        """
        self.outputs = outputs
        """The files of the run."""

        plan = outputs.plan
        self.rotated_files = tuple(
            plan.rotated_reports if rotated_files is None else rotated_files
        )
        """The reports that keep the newest lines at their limit."""

        self.log_maximum_bytes = (
            plan.log_maximum_bytes if log_maximum_bytes is None else log_maximum_bytes
        )
        """The size of a rotated report."""

        self.table_maximum_bytes = (
            plan.table_maximum_bytes if table_maximum_bytes is None else table_maximum_bytes
        )
        """The size of a report that is not rotated."""

        self.flush_every = plan.report_flush_every if flush_every is None else flush_every
        """Steps between the times the files are flushed."""

        self.formats: tuple[ReportFormat, ...] = tuple(
            copy.deepcopy(report) for report in outputs.plan.reports
        )
        """The formats, in the order they write. Each is a copy, as a format keeps what it has seen
        of its run and a plan serves several."""

        self.sinks: dict[OutputFile, CappedFileSink] = {}
        """The file of each extension."""

        self.attachment: SinkAttachment | None = None
        """What listens to the log, while there is anything to listen for."""

        self.started: datetime.datetime | None = None
        """When the run started, with the time zone of the machine."""

        self.step = 0
        """The accepted steps so far."""

        self.time = 0.0
        """The time of the last accepted step, in days."""

        self.steps_since_flush = 0
        """The accepted steps since the files were last flushed."""

        self.last_flush = clock.monotonic()
        """When the files were last flushed, by the monotonic clock."""

    def get_sink(self, extension: OutputFile) -> CappedFileSink:
        """
        Gives the file of an extension, opening it on first use.

        :param extension: The extension.
        :returns: The sink of the file.
        """
        sink = self.sinks.get(extension)
        if sink is None:
            rotate = extension in self.rotated_files
            sink = CappedFileSink(
                self.outputs.plan.files.path(extension),
                maximum_bytes=self.log_maximum_bytes if rotate else self.table_maximum_bytes,
                rotate=rotate,
                append=self.outputs.resume,
            )
            self.sinks[extension] = sink
        return sink

    def writer(self, extension: OutputFile, *, last: bool = False) -> typing.Callable[[str], None]:
        """
        Gives the function a format writes with.

        :param extension: The file to write to.
        :param last: Whether what is written is the end of the report, which the limit does not
            stop.
        :returns: A function of text that keeps a failure in the run's errors and returns.
        """
        sink = self.get_sink(extension)

        def write(text: str) -> None:
            try:
                if last:
                    sink.write_last(escape_control_characters(text))
                else:
                    # Text of a deck or an error must not act on a terminal that shows the file
                    for line in text.split("\n"):
                        sink.write_line(
                            line if line.isprintable() else escape_control_characters(line)
                        )
            except Exception as error:
                self.outputs.fail(
                    target=str(sink.path), error=error, step=self.step, time=self.time
                )

        return write

    def on_run_start(self, info: RunInfo) -> None:
        start_date = info.runspec.start_date or self.outputs.start_date
        # Found before any format writes, as the first of those that share a file opens it
        appended = {
            extension: self.outputs.resume and self.holds_text(extension)
            for extension in {report.extension for report in self.formats}
        }
        # Once for each file, whatever number of formats write to it
        self.started = datetime.datetime.now().astimezone()
        for extension, holds_text in appended.items():
            try:
                header = (
                    format_resumed_header(moment=self.started)
                    if holds_text
                    else format_header(info=info, moment=self.started)
                )
            except Exception as error:
                self.outputs.fail(target="report header", error=error, step=0, time=0.0)
                continue

            self.writer(extension)(header)

        for report in self.formats:
            if isinstance(report, ReportStepTable):
                report.read_values = self.read_region_values
            report.start(
                info=info,
                start_date=start_date,
                write=self.writer(report.extension),
                resumed_at=self.outputs.resume_point,
                appended=appended[report.extension],
            )

        levels = [report.log_level for report in self.formats if report.log_level is not None]
        if levels and info.run_id:
            self.attachment = SinkAttachment(
                sinks=LogDispatcher(self),
                level=min(levels),
                match=f"run_id={glob.escape(info.run_id)}",
            )
            self.attachment.open()

        self.flush_sinks()

    def read_region_values(self) -> dict[str, Number]:
        """
        Reads the region vectors of the summary at the last row, in the units of the files.

        :returns: Each by its key, empty if the summary records none.
        """
        outputs = self.outputs
        layout = outputs.layout
        if layout is None or outputs.unit_system is None:
            return {}

        places = [
            place
            for place, key in enumerate(layout.keys[2:])
            if key.partition(":")[0] in REGION_VECTORS
        ]
        if not places:
            return {}

        factors = factors_for(layout=layout, model_unit_system=outputs.unit_system)
        return {
            layout.keys[place + 2]: float(outputs.values[place] * factors[place + 2])
            for place in places
        }

    def holds_text(self, extension: OutputFile) -> bool:
        """
        Says whether the file of an extension is there with text in it.

        :param extension: The extension.
        :returns: Whether it is.
        """
        path = self.outputs.plan.files.path(extension)
        return path.exists() and path.stat().st_size > 0

    def flush_sinks(self) -> None:
        """
        Hands what the files hold in memory to the system. A failure is kept as an output error
        of the run, and the files are tried again at the next flush.
        """
        self.steps_since_flush = 0
        self.last_flush = clock.monotonic()
        for sink in self.sinks.values():
            try:
                sink.flush()
            except Exception as error:
                self.outputs.fail(
                    target=str(sink.path), error=error, step=self.step, time=self.time
                )

    def flush_if_due(self) -> None:
        """Flushes the files after `flush_every` steps or the plan's `flush_interval` seconds."""
        self.steps_since_flush += 1
        if (
            self.steps_since_flush >= self.flush_every
            or clock.monotonic() - self.last_flush >= self.outputs.plan.flush_interval
        ):
            self.flush_sinks()

    def give_event(self, *, event: LogEvent) -> None:
        """
        Hands a log record to the formats that listen at its level.

        :param event: The record of the run.
        """
        for report in self.formats:
            if report.log_level is not None and event.record.levelno >= report.log_level:
                try:
                    report.event(event=event, write=self.writer(report.extension))
                except Exception as error:
                    self.outputs.fail(
                        target=type(report).__name__, error=error, step=self.step, time=self.time
                    )

    def on_step_accepted(self, report: StepReport) -> None:
        self.step = report.step
        self.time = report.time
        self.run(hook="step", report=report)
        self.flush_if_due()

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.run(hook="reject", report=report)
        self.flush_if_due()

    def run(self, *, hook: str, report: StepReport | RejectionReport) -> None:
        """
        Calls one hook of every format.

        :param hook: `"step"` or `"reject"`.
        :param report: What to give it.
        """
        for item in self.formats:
            try:
                getattr(item, hook)(report=report, write=self.writer(item.extension))
            except Exception as error:
                self.outputs.fail(
                    target=type(item).__name__, error=error, step=self.step, time=self.time
                )

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        if self.attachment is not None:
            self.attachment.close()
            self.attachment = None

        for report in self.formats:
            try:
                report.finish(
                    summary=summary, error=error, write=self.writer(report.extension, last=True)
                )
            except Exception as failure:
                self.outputs.fail(
                    target=type(report).__name__, error=failure, step=self.step, time=self.time
                )

        for report in self.formats:
            try:
                report.conclude(
                    summary=summary, error=error, write=self.writer(report.extension, last=True)
                )
            except Exception as failure:
                self.outputs.fail(
                    target=type(report).__name__, error=failure, step=self.step, time=self.time
                )

        if self.started is not None:
            footer = format_footer(
                started=self.started, moment=datetime.datetime.now().astimezone()
            )
            for extension in tuple(self.sinks):
                self.writer(extension, last=True)(footer)

        for sink in self.sinks.values():
            try:
                sink.close()
            except Exception as failure:
                self.outputs.fail(
                    target=str(sink.path), error=failure, step=self.step, time=self.time
                )
