"""The observer that writes the text reports of a run, and attaches to its log for the messages."""

from __future__ import annotations

import copy
import glob
import typing

from bores.logs.attach import SinkAttachment
from bores.logs.events import LogEvent
from bores.outputs.naming import OutputFile
from bores.outputs.reports.formats import ReportFormat
from bores.outputs.reports.sinks import CappedFileSink
from bores.types import Integer

if typing.TYPE_CHECKING:
    from bores.outputs.run import RunOutputs
    from bores.simulation.case.results import RunSummary
    from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport

__all__ = ["LogDispatcher", "ReportObserver"]

ROTATED_FILES = (OutputFile.DBG, OutputFile.MSG)
"""The reports that keep the newest lines at their limit. The others stop at it."""

LOG_MAXIMUM_BYTES = 64 * 1024 * 1024
"""The size of a report that is a log."""

TABLE_MAXIMUM_BYTES = 256 * 1024 * 1024
"""The size of a report that is a table."""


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

    def __init__(self, *, outputs: RunOutputs) -> None:
        """
        :param outputs: The files of the run, which holds the plan and takes the failures.
        """
        self.outputs = outputs
        """The files of the run."""

        self.formats: tuple[ReportFormat, ...] = tuple(
            copy.deepcopy(report) for report in outputs.plan.reports
        )
        """The formats, in the order they write. Each is a copy, as a format keeps what it has seen
        of its run and a plan serves several."""

        self.sinks: dict[OutputFile, CappedFileSink] = {}
        """The file of each extension."""

        self.attachment: SinkAttachment | None = None
        """What listens to the log, while there is anything to listen for."""

        self.step = 0
        """The accepted steps so far."""

        self.time = 0.0
        """The time of the last accepted step, in days."""

    def get_sink(self, extension: OutputFile) -> CappedFileSink:
        """
        Gives the file of an extension, opening it on first use.

        :param extension: The extension.
        :returns: The sink of the file.
        """
        sink = self.sinks.get(extension)
        if sink is None:
            rotate = extension in ROTATED_FILES
            sink = CappedFileSink(
                self.outputs.plan.files.path(extension),
                maximum_bytes=LOG_MAXIMUM_BYTES if rotate else TABLE_MAXIMUM_BYTES,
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
                    sink.write_last(text)
                else:
                    for line in text.split("\n"):
                        sink.write_line(line)
            except Exception as error:
                self.outputs.fail(
                    target=str(sink.path), error=error, step=self.step, time=self.time
                )

        return write

    def on_run_start(self, info: RunInfo) -> None:
        start_date = info.runspec.start_date or self.outputs.start_date
        for report in self.formats:
            report.start(info=info, start_date=start_date, write=self.writer(report.extension))

        levels = [report.log_level for report in self.formats if report.log_level is not None]
        if levels and info.run_id:
            self.attachment = SinkAttachment(
                sinks=LogDispatcher(self),
                level=min(levels),
                match=f"run_id={glob.escape(info.run_id)}",
            )
            self.attachment.open()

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
        for sink in self.sinks.values():
            if report.step % FLUSH_EVERY == 0:
                sink.flush()

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.run(hook="reject", report=report)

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

        for sink in self.sinks.values():
            sink.close()


FLUSH_EVERY: Integer = 25
"""Steps between the times the report files are flushed to the system."""
