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

__all__ = ["HistoryWriter"]


class HistoryWriter(RunObserver):
    """Writes each report of a run to a file as it comes, so a run that is killed keeps the steps
    it took. `read_history` reads it."""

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
            self.file.write(json.dumps(line, default=to_plain) + "\n")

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
