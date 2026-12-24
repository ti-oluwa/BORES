"""The steps of a member on disk: writing them as they come, and reading them back."""

import json
import typing
from pathlib import Path

import attrs

from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.results.files import to_plain, to_tuples
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import RejectionReport, RunInfo, StepReport, WellReport
from bores.types import Integer

__all__ = ["HistoryWriter"]


class HistoryWriter(RunObserver):
    """Writes each report of a run to a file as it comes, so a run that is killed keeps the steps
    it took. `read_history` reads it. A line that cannot be written, as on a full disk, ends the
    file and not the run: `error` says so."""

    def __init__(self, *, path: Path) -> None:
        """
        :param path: The file, made when the run starts.
        """
        self.path = path
        self.file: typing.TextIO | None = None
        self.last_step: Integer = 0
        """The last accepted step that was written."""
        self.error: Exception | None = None
        """Why the file ends before the run did, `None` if it does not."""

    def write(self, *, kind: str, report: RunInfo | StepReport | RejectionReport) -> None:
        """
        Appends one line.

        :param kind: `"info"`, `"step"` or `"rejection"`.
        :param report: What to write.
        """
        if self.file is None:
            return
        try:
            fields = attrs.asdict(report, filter=lambda attribute, _: attribute.name != "runspec")
            line = {"kind": kind, **fields}
            self.file.write(json.dumps(line, default=to_plain) + "\n")
        except (OSError, TypeError, ValueError) as error:
            self.error = error
            self.close()

    def close(self) -> None:
        """Closes the file, if it is open."""
        file, self.file = self.file, None
        if file is None:
            return
        try:
            file.close()
        except OSError as error:
            # What the disk had no room for before is tried again here
            self.error = self.error or error

    def describe_error(self) -> str | None:
        """
        :returns: What is missing from the file and why, `None` if it is whole.
        """
        if self.error is None:
            return None
        return (
            f"The history ends at step {self.last_step}, since it could not be written: "
            f"{type(self.error).__name__}: {self.error}"
        )

    def on_run_start(self, info: RunInfo) -> None:
        try:
            # Line buffered, so what was written survives the process
            self.file = open(self.path, "w", buffering=1, encoding="utf-8")
        except OSError as error:
            self.error = error
        self.write(kind="info", report=attrs.evolve(info, metrics=()))

    def on_step_accepted(self, report: StepReport) -> None:
        self.write(kind="step", report=report)
        if self.error is None:
            self.last_step = report.step

    def on_step_rejected(self, report: RejectionReport) -> None:
        self.write(kind="rejection", report=report)

    def on_run_end(self, summary: RunSummary | None, error: BaseException | None) -> None:
        self.close()


def read_history(*, path: Path, metrics: tuple[Metric, ...]) -> HistoryObserver:
    """Rebuilds the history a `HistoryWriter` wrote. A last line cut short is left out."""
    history = HistoryObserver()
    with open(path, encoding="utf-8") as file:
        for line in file:
            if not line.endswith("\n"):
                break
            fields = to_tuples(json.loads(line))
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
